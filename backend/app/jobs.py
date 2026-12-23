"""Thread-safe upload & generation job orchestrator."""

from __future__ import annotations

import io
import json
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image

from .config import Settings
from .models import (
    ColorSwatch,
    CreateJobRequest,
    FidelityMetrics,
    JobRecord,
    ModelGender,
    ModelPresentation,
    RegenerateVariantRequest,
    ReviewVariantRequest,
    UploadAngleInfo,
    UploadRecord,
    VariantResult,
)
from .pipeline.generator import generate_variant
from .pipeline.prompts import PRESET_BY_ID, build_fidelity_prompt
from .pipeline.segmentation import SegmentationResult, segment_garment
from .pipeline.validation import validate_garment_fidelity
from .storage import StorageBackend


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


@dataclass
class InternalUpload:
    upload_id: str
    created_at: datetime
    expires_at: datetime
    primary_key: str
    primary_meta: dict[str, object]
    extra_keys: list[tuple[str, dict[str, object]]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class InternalVariant:
    variant_id: str
    preset_id: str
    preset_name: str
    prompt_used: str
    negative_prompt_used: str
    conditioning_strength: float
    provider_used: str
    is_live_ai: bool
    image_key: str | None = None
    diff_heatmap_key: str | None = None
    width: int = 0
    height: int = 0
    generation_ms: int = 0
    attempt: int = 1
    model_gender: ModelGender | None = None
    metrics: dict[str, object] | None = None
    review_decision: str = "pending"
    review_notes: str = ""
    warnings: list[str] = field(default_factory=list)


@dataclass
class InternalJob:
    job_id: str
    upload_id: str
    status: str
    progress_percent: int
    current_stage_message: str
    created_at: datetime
    updated_at: datetime
    expires_at: datetime
    provider_used: str
    is_live_ai: bool
    conditioning_strength: float
    model_gender: ModelGender | None
    model_presentation: ModelPresentation
    custom_prompt: str | None
    preset_ids: list[str]
    segmented_key: str | None = None
    mask_key: str | None = None
    edge_map_key: str | None = None
    dominant_colors: list[dict[str, object]] = field(default_factory=list)
    segmentation_engine: str | None = None
    segmentation_coverage: float | None = None
    background_leak_ratio: float | None = None
    detail_crop_names: list[str] = field(default_factory=list)
    condition_notes: list[str] = field(default_factory=list)
    variants: list[InternalVariant] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None


class JobManager:
    """In-memory thread-safe orchestrator with optional JSON snapshot persistence."""

    def __init__(self, settings: Settings, storage: StorageBackend) -> None:
        self.settings = settings
        self.storage = storage
        self._lock = threading.RLock()
        self.uploads: dict[str, InternalUpload] = {}
        self.jobs: dict[str, InternalJob] = {}
        self._state_path: Path | None = (
            settings.resolved_storage_dir / "state.json"
            if settings.storage_backend == "local"
            else None
        )

    def _sign(self, key: str | None) -> str | None:
        if not key or not self.storage.exists(key):
            return None
        return self.storage.sign_url(key, self.settings.signed_url_ttl_seconds)

    def register_upload(
        self,
        primary_bytes: bytes,
        primary_filename: str,
        primary_ext: str,
        primary_mime: str,
        primary_dims: tuple[int, int],
        extra_views: list[tuple[str, str, bytes, str, str, tuple[int, int]]],
    ) -> UploadRecord:
        upload_id = uuid.uuid4().hex
        now = _utcnow()
        key, expires_at = self.storage.save_bytes(
            data=primary_bytes,
            bucket_folder="uploads",
            ext=primary_ext,
            content_type=primary_mime,
            ttl_hours=self.settings.retention_hours,
            no_training=self.settings.no_training_opt_out,
        )
        warnings: list[str] = []
        if not extra_views:
            warnings.append(
                "Single front-view input provided: concealed seams, inner linings, and back "
                "closures cannot be observed from one photo. Add a back or detail shot for maximum accuracy."
            )
        min_dim = min(primary_dims)
        if min_dim < 480:
            warnings.append(
                f"Low resolution upload ({primary_dims[0]}×{primary_dims[1]}px). Photos at least "
                "800px wide preserve buttons, weave texture, and fine trims much better."
            )

        extra_keys: list[tuple[str, dict[str, object]]] = []
        for role, fname, raw, ext, mime, dims in extra_views:
            ekey, _ = self.storage.save_bytes(
                data=raw,
                bucket_folder="uploads",
                ext=ext,
                content_type=mime,
                ttl_hours=self.settings.retention_hours,
                no_training=self.settings.no_training_opt_out,
            )
            extra_keys.append(
                (
                    ekey,
                    {
                        "role": role,
                        "filename": fname,
                        "width": dims[0],
                        "height": dims[1],
                        "size_bytes": len(raw),
                    },
                )
            )

        internal = InternalUpload(
            upload_id=upload_id,
            created_at=now,
            expires_at=expires_at,
            primary_key=key,
            primary_meta={
                "role": "primary",
                "filename": primary_filename,
                "width": primary_dims[0],
                "height": primary_dims[1],
                "size_bytes": len(primary_bytes),
            },
            extra_keys=extra_keys,
            warnings=warnings,
        )
        with self._lock:
            self.uploads[upload_id] = internal
        return self.to_upload_record(internal)

    def to_upload_record(self, u: InternalUpload) -> UploadRecord:
        primary = UploadAngleInfo(
            role="primary",
            filename=str(u.primary_meta["filename"]),
            width=int(u.primary_meta["width"]),  # type: ignore[arg-type]
            height=int(u.primary_meta["height"]),  # type: ignore[arg-type]
            size_bytes=int(u.primary_meta["size_bytes"]),  # type: ignore[arg-type]
            url=self._sign(u.primary_key) or "",
        )
        extras = [
            UploadAngleInfo(
                role=str(meta["role"]),  # type: ignore[arg-type]
                filename=str(meta["filename"]),
                width=int(meta["width"]),  # type: ignore[arg-type]
                height=int(meta["height"]),  # type: ignore[arg-type]
                size_bytes=int(meta["size_bytes"]),  # type: ignore[arg-type]
                url=self._sign(key) or "",
            )
            for key, meta in u.extra_keys
        ]
        return UploadRecord(
            upload_id=u.upload_id,
            created_at=u.created_at,
            expires_at=u.expires_at,
            storage_backend=self.storage.name,
            exif_stripped=True,
            no_training_guaranteed=self.settings.no_training_opt_out,
            primary=primary,
            extra_views=extras,
            warnings=list(u.warnings),
        )

    def get_upload(self, upload_id: str) -> InternalUpload | None:
        with self._lock:
            return self.uploads.get(upload_id)

    def delete_upload(self, upload_id: str) -> bool:
        """Immediate user-initiated deletion ('Right to Delete') across upload + derived jobs."""
        with self._lock:
            upload = self.uploads.pop(upload_id, None)
            if not upload:
                return False
            self.storage.delete(upload.primary_key)
            for ekey, _ in upload.extra_keys:
                self.storage.delete(ekey)

            linked_job_ids = [jid for jid, job in self.jobs.items() if job.upload_id == upload_id]
            for jid in linked_job_ids:
                job = self.jobs.pop(jid)
                for key in (job.segmented_key, job.mask_key, job.edge_map_key):
                    if key:
                        self.storage.delete(key)
                for v in job.variants:
                    if v.image_key:
                        self.storage.delete(v.image_key)
                    if v.diff_heatmap_key:
                        self.storage.delete(v.diff_heatmap_key)
        return True

    def _resolve_gender_and_presentation(
        self,
        model_gender: ModelGender | None,
        model_presentation: ModelPresentation | None,
    ) -> tuple[ModelGender, ModelPresentation]:
        """Strictly enforce mandatory male/female selection without ever overriding it."""
        if model_gender == "male":
            return "male", "editorial_male"
        if model_gender == "female":
            return "female", "editorial_female"
        # Backward-compatible derivation if an API client sent model_presentation only.
        if model_presentation == "editorial_male":
            return "male", "editorial_male"
        if model_presentation == "editorial_female":
            return "female", "editorial_female"
        raise ValueError(
            "Mandatory model gender selection required: choose either 'male' or 'female' "
            "before starting generation."
        )

    def create_job(self, req: CreateJobRequest) -> JobRecord:
        upload = self.get_upload(req.upload_id)
        if not upload:
            raise KeyError("Upload not found or already deleted.")

        invalid = [pid for pid in req.preset_ids if pid not in PRESET_BY_ID]
        if invalid:
            raise ValueError(f"Unknown preset IDs: {', '.join(invalid)}")

        resolved_gender, resolved_presentation = self._resolve_gender_and_presentation(
            req.model_gender, req.model_presentation
        )

        # Deduplicate preserving order.
        preset_ids = list(dict.fromkeys(req.preset_ids))
        now = _utcnow()
        job_id = uuid.uuid4().hex
        is_live = (
            (self.settings.ai_provider == "gemini" and bool(self.settings.gemini_api_key))
            or (
                self.settings.ai_provider == "replicate_controlnet"
                and bool(self.settings.replicate_api_token)
                and bool(self.settings.replicate_controlnet_version)
            )
            or (
                self.settings.ai_provider == "replicate_vton"
                and bool(self.settings.replicate_api_token)
                and bool(self.settings.replicate_vton_version)
            )
        )
        job = InternalJob(
            job_id=job_id,
            upload_id=req.upload_id,
            status="queued",
            progress_percent=5,
            current_stage_message="Queued for garment segmentation and conditioning...",
            created_at=now,
            updated_at=now,
            expires_at=now + timedelta(hours=self.settings.retention_hours),
            provider_used=self.settings.ai_provider if is_live else "local_studio",
            is_live_ai=is_live,
            conditioning_strength=req.conditioning_strength,
            model_gender=resolved_gender,
            model_presentation=resolved_presentation,
            custom_prompt=req.custom_prompt,
            preset_ids=preset_ids,
            warnings=list(upload.warnings),
        )
        with self._lock:
            self.jobs[job_id] = job
        return self.to_job_record(job)

    def get_job(self, job_id: str) -> InternalJob | None:
        with self._lock:
            return self.jobs.get(job_id)

    def to_job_record(self, j: InternalJob) -> JobRecord:
        variants: list[VariantResult] = []
        for v in j.variants:
            metrics_obj = None
            if v.metrics is not None:
                m_dict = dict(v.metrics)
                m_dict["diff_heatmap_url"] = self._sign(v.diff_heatmap_key)
                metrics_obj = FidelityMetrics(**m_dict)
            variants.append(
                VariantResult(
                    variant_id=v.variant_id,
                    preset_id=v.preset_id,
                    preset_name=v.preset_name,
                    prompt_used=v.prompt_used,
                    negative_prompt_used=v.negative_prompt_used,
                    conditioning_strength=v.conditioning_strength,
                    provider_used=v.provider_used,
                    is_live_ai=v.is_live_ai,
                    image_url=self._sign(v.image_key),
                    width=v.width,
                    height=v.height,
                    generation_ms=v.generation_ms,
                    attempt=v.attempt,
                    model_gender=v.model_gender,
                    metrics=metrics_obj,
                    review_decision=v.review_decision,  # type: ignore[arg-type]
                    review_notes=v.review_notes,
                    warnings=list(v.warnings),
                )
            )
        return JobRecord(
            job_id=j.job_id,
            upload_id=j.upload_id,
            status=j.status,  # type: ignore[arg-type]
            progress_percent=j.progress_percent,
            current_stage_message=j.current_stage_message,
            created_at=j.created_at,
            updated_at=j.updated_at,
            expires_at=j.expires_at,
            provider_used=j.provider_used,
            is_live_ai=j.is_live_ai,
            conditioning_strength=j.conditioning_strength,
            model_gender=j.model_gender,
            model_presentation=j.model_presentation,
            segmented_url=self._sign(j.segmented_key),
            mask_url=self._sign(j.mask_key),
            edge_map_url=self._sign(j.edge_map_key),
            dominant_colors=[ColorSwatch(**c) for c in j.dominant_colors],
            segmentation_engine=j.segmentation_engine,
            segmentation_coverage=j.segmentation_coverage,
            background_leak_ratio=j.background_leak_ratio,
            detail_crop_names=list(j.detail_crop_names),
            condition_notes=list(j.condition_notes),
            variants=variants,
            warnings=list(j.warnings),
            error=j.error,
        )

    def _update_job(self, job: InternalJob, status: str, progress: int, message: str) -> None:
        with self._lock:
            job.status = status
            job.progress_percent = progress
            job.current_stage_message = message
            job.updated_at = _utcnow()

    def _load_segmentation(self, upload: InternalUpload) -> tuple[SegmentationResult, list[Image.Image]]:
        primary_bytes = self.storage.read_bytes(upload.primary_key)
        primary_img = Image.open(io.BytesIO(primary_bytes))
        seg = segment_garment(primary_img)
        extra_imgs: list[Image.Image] = []
        for ekey, _ in upload.extra_keys:
            try:
                eb = self.storage.read_bytes(ekey)
                extra_imgs.append(Image.open(io.BytesIO(eb)))
            except Exception:
                continue
        return seg, extra_imgs

    def run_job(self, job_id: str) -> None:
        """Execute segmentation -> conditioning -> 4-5 variant generation -> SSIM validation."""
        job = self.get_job(job_id)
        if not job:
            return
        upload = self.get_upload(job.upload_id)
        if not upload:
            self._update_job(job, "failed", 100, "Source upload missing or deleted.")
            job.error = "Source upload missing or deleted."
            return

        try:
            self._update_job(job, "segmenting", 15, "Isolating garment silhouette & extracting exact color swatches...")
            seg, extra_imgs = self._load_segmentation(upload)

            seg_key, _ = self.storage.save_bytes(
                _pil_to_png_bytes(seg.garment_rgba), "outputs", "png", "image/png",
                self.settings.retention_hours, self.settings.no_training_opt_out,
            )
            mask_key, _ = self.storage.save_bytes(
                _pil_to_png_bytes(seg.mask_image), "outputs", "png", "image/png",
                self.settings.retention_hours, self.settings.no_training_opt_out,
            )
            edge_key, _ = self.storage.save_bytes(
                _pil_to_png_bytes(seg.edge_map_image), "outputs", "png", "image/png",
                self.settings.retention_hours, self.settings.no_training_opt_out,
            )

            with self._lock:
                job.segmented_key = seg_key
                job.mask_key = mask_key
                job.edge_map_key = edge_key
                job.dominant_colors = [c.model_dump() for c in seg.dominant_colors]
                job.segmentation_engine = seg.engine
                job.segmentation_coverage = seg.coverage
                job.background_leak_ratio = seg.background_leak_ratio
                job.detail_crop_names = list(seg.detail_crops.keys())
                job.condition_notes = list(seg.condition_notes)
                for w in seg.warnings:
                    if w not in job.warnings:
                        job.warnings.append(w)
                for n in seg.condition_notes:
                    if n not in job.warnings:
                        job.warnings.append(n)

            self._update_job(job, "conditioning", 28, "Building structural edge map & fidelity-locked luxury prompts...")

            total = len(job.preset_ids)
            needs_review_any = False
            color_hexes = [c.hex for c in seg.dominant_colors]

            for idx, preset_id in enumerate(job.preset_ids):
                preset = PRESET_BY_ID[preset_id]
                progress = 30 + int(((idx) / max(total, 1)) * 55)
                self._update_job(
                    job,
                    "generating",
                    progress,
                    f"Generating variant {idx + 1} of {total}: {preset.name}...",
                )
                pos_prompt, neg_prompt = build_fidelity_prompt(
                    preset=preset,
                    model_presentation=job.model_presentation,
                    conditioning_strength=job.conditioning_strength,
                    custom_prompt=job.custom_prompt,
                    has_extra_views=bool(extra_imgs),
                    model_gender=job.model_gender,
                    dominant_color_hexes=color_hexes,
                    has_detail_crops=bool(seg.detail_crops),
                    variation_index=idx,
                )
                gen = generate_variant(
                    segmentation=seg,
                    preset=preset,
                    prompt=pos_prompt,
                    negative_prompt=neg_prompt,
                    model_presentation=job.model_presentation,
                    conditioning_strength=job.conditioning_strength,
                    settings=self.settings,
                    extra_views=extra_imgs,
                    seed=idx,
                    model_gender=job.model_gender,
                )

                val_progress = 30 + int(((idx + 0.7) / max(total, 1)) * 55)
                self._update_job(
                    job,
                    "validating",
                    val_progress,
                    f"Validating garment fidelity (SSIM & color delta) for {preset.name}...",
                )
                metrics, heatmap = validate_garment_fidelity(
                    ref_garment_rgba=seg.garment_rgba,
                    generated_image=gen.image,
                    garment_bbox_in_output=gen.garment_bbox,
                    settings=self.settings,
                    background_leak_ratio=seg.background_leak_ratio,
                    model_gender=job.model_gender,
                    is_live_ai=gen.is_live_ai,
                )
                if metrics.status in ("review", "low"):
                    needs_review_any = True

                img_key, _ = self.storage.save_bytes(
                    _pil_to_png_bytes(gen.image), "outputs", "png", "image/png",
                    self.settings.retention_hours, self.settings.no_training_opt_out,
                )
                heat_key, _ = self.storage.save_bytes(
                    _pil_to_png_bytes(heatmap), "outputs", "png", "image/png",
                    self.settings.retention_hours, self.settings.no_training_opt_out,
                )

                iv = InternalVariant(
                    variant_id=uuid.uuid4().hex[:12],
                    preset_id=preset.id,
                    preset_name=preset.name,
                    prompt_used=pos_prompt,
                    negative_prompt_used=neg_prompt,
                    conditioning_strength=job.conditioning_strength,
                    provider_used=gen.provider_used,
                    is_live_ai=gen.is_live_ai,
                    image_key=img_key,
                    diff_heatmap_key=heat_key,
                    width=gen.image.size[0],
                    height=gen.image.size[1],
                    generation_ms=gen.generation_ms,
                    attempt=1,
                    model_gender=job.model_gender,
                    metrics=metrics.model_dump(exclude={"diff_heatmap_url"}),
                    review_decision="needs_review" if metrics.status == "low" else "pending",
                    warnings=gen.warnings,
                )
                with self._lock:
                    job.variants.append(iv)
                    job.provider_used = gen.provider_used
                    job.is_live_ai = gen.is_live_ai
                    for gw in gen.warnings:
                        if gw not in job.warnings:
                            job.warnings.append(gw)
                    job.updated_at = _utcnow()

            if needs_review_any:
                self._update_job(
                    job,
                    "partial_review_needed",
                    100,
                    "Generation complete — one or more variants flagged for fidelity review.",
                )
            else:
                self._update_job(
                    job,
                    "completed",
                    100,
                    "All luxury variants generated and verified against your original garment.",
                )
        except Exception as exc:
            with self._lock:
                job.error = str(exc)
            self._update_job(job, "failed", 100, f"Pipeline error: {exc}")

    def regenerate_variant(
        self,
        job_id: str,
        variant_id: str,
        req: RegenerateVariantRequest,
    ) -> VariantResult:
        """Re-run a single variant with updated conditioning strength or prompt."""
        job = self.get_job(job_id)
        if not job:
            raise KeyError("Job not found.")
        upload = self.get_upload(job.upload_id)
        if not upload:
            raise KeyError("Source upload has been deleted or expired.")

        target: InternalVariant | None = None
        with self._lock:
            for v in job.variants:
                if v.variant_id == variant_id:
                    target = v
                    break
        if not target:
            raise KeyError("Variant not found.")

        preset = PRESET_BY_ID[target.preset_id]
        if req.model_gender is not None or req.model_presentation is not None:
            resolved_gender, presentation = self._resolve_gender_and_presentation(
                req.model_gender, req.model_presentation
            )
        else:
            resolved_gender = job.model_gender or ("male" if job.model_presentation == "editorial_male" else "female")
            presentation = job.model_presentation
        seg, extra_imgs = self._load_segmentation(upload)

        pos_prompt, neg_prompt = build_fidelity_prompt(
            preset=preset,
            model_presentation=presentation,
            conditioning_strength=req.conditioning_strength,
            custom_prompt=req.custom_prompt if req.custom_prompt is not None else job.custom_prompt,
            has_extra_views=bool(extra_imgs),
            model_gender=resolved_gender,
            dominant_color_hexes=[c.hex for c in seg.dominant_colors],
            has_detail_crops=bool(seg.detail_crops),
            variation_index=target.attempt,
        )
        new_attempt = target.attempt + 1
        gen = generate_variant(
            segmentation=seg,
            preset=preset,
            prompt=pos_prompt,
            negative_prompt=neg_prompt,
            model_presentation=presentation,
            conditioning_strength=req.conditioning_strength,
            settings=self.settings,
            extra_views=extra_imgs,
            seed=new_attempt,
            model_gender=resolved_gender,
        )
        metrics, heatmap = validate_garment_fidelity(
            ref_garment_rgba=seg.garment_rgba,
            generated_image=gen.image,
            garment_bbox_in_output=gen.garment_bbox,
            settings=self.settings,
            background_leak_ratio=seg.background_leak_ratio,
            model_gender=resolved_gender,
            is_live_ai=gen.is_live_ai,
        )
        img_key, _ = self.storage.save_bytes(
            _pil_to_png_bytes(gen.image), "outputs", "png", "image/png",
            self.settings.retention_hours, self.settings.no_training_opt_out,
        )
        heat_key, _ = self.storage.save_bytes(
            _pil_to_png_bytes(heatmap), "outputs", "png", "image/png",
            self.settings.retention_hours, self.settings.no_training_opt_out,
        )

        old_img = target.image_key
        old_heat = target.diff_heatmap_key
        with self._lock:
            target.prompt_used = pos_prompt
            target.negative_prompt_used = neg_prompt
            target.conditioning_strength = req.conditioning_strength
            target.provider_used = gen.provider_used
            target.is_live_ai = gen.is_live_ai
            target.image_key = img_key
            target.diff_heatmap_key = heat_key
            target.width = gen.image.size[0]
            target.height = gen.image.size[1]
            target.generation_ms = gen.generation_ms
            target.attempt = new_attempt
            target.model_gender = resolved_gender
            target.metrics = metrics.model_dump(exclude={"diff_heatmap_url"})
            target.warnings = gen.warnings
            target.review_decision = "needs_review" if metrics.status == "low" else "pending"
            job.updated_at = _utcnow()

        if old_img:
            self.storage.delete(old_img)
        if old_heat:
            self.storage.delete(old_heat)

        return next(v for v in self.to_job_record(job).variants if v.variant_id == variant_id)

    def review_variant(
        self,
        job_id: str,
        variant_id: str,
        req: ReviewVariantRequest,
    ) -> VariantResult:
        job = self.get_job(job_id)
        if not job:
            raise KeyError("Job not found.")
        with self._lock:
            target = next((v for v in job.variants if v.variant_id == variant_id), None)
            if not target:
                raise KeyError("Variant not found.")
            target.review_decision = req.decision
            target.review_notes = req.notes.strip()
            job.updated_at = _utcnow()
        return next(v for v in self.to_job_record(job).variants if v.variant_id == variant_id)

    def get_variant_image_bytes(self, job_id: str, variant_id: str) -> tuple[bytes, InternalVariant]:
        job = self.get_job(job_id)
        if not job:
            raise KeyError("Job not found.")
        with self._lock:
            target = next((v for v in job.variants if v.variant_id == variant_id), None)
            if not target or not target.image_key:
                raise KeyError("Variant image not available.")
            data = self.storage.read_bytes(target.image_key)
            return data, target
