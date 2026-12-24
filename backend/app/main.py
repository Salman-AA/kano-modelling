"""FastAPI application entry point for Kano Global Modelling — Model • Innovate • Transform."""

from __future__ import annotations

import importlib.util
import io
import json
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from .chat import (
    WHATSAPP_SUPPORT_URL,
    ChatError,
    check_chat_rate_limit,
    generate_chat_reply,
)
from .config import PROJECT_ROOT, Settings, get_settings, is_serverless_env
from .jobs import JobManager
from .models import (
    ChatRequest,
    ChatResponse,
    CreateJobRequest,
    ExportFormat,
    ExportSize,
    HealthResponse,
    JobRecord,
    PresetScene,
    RegenerateVariantRequest,
    ReviewVariantRequest,
    UploadRecord,
    VariantResult,
)
from .pipeline.prompts import list_presets
from .pipeline.sample_garments import SAMPLE_GARMENTS, get_sample_garment_bytes
from .storage import (
    StorageBackend,
    StorageValidationError,
    build_storage,
    validate_and_sanitize_image,
)

EXPORT_DIMENSIONS: dict[ExportSize, tuple[int, int] | None] = {
    "original": None,
    "square": (1080, 1080),
    "editorial": (1080, 1350),
    "story": (1080, 1920),
}


def _module_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except ModuleNotFoundError:
        return False


def _encode_export_image(
    raw_png_bytes: bytes,
    export_format: ExportFormat,
    export_size: ExportSize,
) -> tuple[bytes, str, str]:
    """Resize/crop safely for marketplace aspect ratios and encode requested format."""
    with Image.open(io.BytesIO(raw_png_bytes)) as img:
        rgb = img.convert("RGB")
        target = EXPORT_DIMENSIONS[export_size]
        if target is not None:
            rgb = ImageOps.fit(rgb, target, method=Image.Resampling.LANCZOS, centering=(0.5, 0.45))

        buf = io.BytesIO()
        if export_format == "jpeg":
            rgb.save(buf, format="JPEG", quality=94, optimize=True)
            return buf.getvalue(), "jpg", "image/jpeg"
        if export_format == "webp":
            rgb.save(buf, format="WEBP", quality=93, method=4)
            return buf.getvalue(), "webp", "image/webp"
        rgb.save(buf, format="PNG", optimize=True)
        return buf.getvalue(), "png", "image/png"


def create_app(
    settings_override: Settings | None = None,
    storage_override: StorageBackend | None = None,
) -> FastAPI:
    """App factory (simplifies isolated integration testing with temp storage)."""
    settings = settings_override or get_settings()
    storage = storage_override or build_storage(settings)
    manager = JobManager(settings=settings, storage=storage)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        # Automatically purge expired retained files on startup.
        storage.purge_expired()
        yield

    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description=(
            "High-fidelity AI virtual garment photography studio. Segments seller uploads, "
            "conditions luxury editorial generation on structural edge maps, validates output "
            "fidelity via SSIM/color/edge metrics, and protects uploads with expiring signed URLs."
        ),
        lifespan=lifespan,
    )

    # Expose state for direct inspection in tests.
    app.state.settings = settings
    app.state.storage = storage
    app.state.manager = manager

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @app.middleware("http")
    async def security_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
        # HTTPS enforcement when deployed behind TLS terminator or directly in production.
        if settings.enforce_https:
            proto = request.headers.get("x-forwarded-proto", request.url.scheme)
            if proto != "https" and request.url.path != "/api/health":
                https_url = request.url.replace(scheme="https")
                return RedirectResponse(url=str(https_url), status_code=307)

        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["X-Atelier-No-Training"] = "true" if settings.no_training_opt_out else "false"
        if settings.enforce_https:
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        return response

    # ------------------------------------------------------------------
    # Metadata, Presets, and Sample Garments
    # ------------------------------------------------------------------

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        is_live = (
            (settings.ai_provider == "gemini" and bool(settings.gemini_api_key))
            or (
                settings.ai_provider == "replicate_controlnet"
                and bool(settings.replicate_api_token)
                and bool(settings.replicate_controlnet_version)
            )
            or (
                settings.ai_provider == "replicate_vton"
                and bool(settings.replicate_api_token)
                and bool(settings.replicate_vton_version)
            )
        )
        return HealthResponse(
            status="ok",
            app_name=settings.app_name,
            environment=settings.app_env,
            storage_backend=storage.name,
            ai_provider=settings.ai_provider if is_live else "local_studio",
            is_live_ai=is_live,
            retention_hours=settings.retention_hours,
            max_upload_mb=settings.max_upload_mb,
            https_enforced=settings.enforce_https,
            no_training_opt_out=settings.no_training_opt_out,
            available_upgrades={
                "rembg": _module_available("rembg"),
                "skimage_ssim": _module_available("skimage"),
                "boto3_s3": _module_available("boto3"),
                "gcs": _module_available("google.cloud.storage"),
                "gemini_configured": bool(settings.gemini_api_key),
                "replicate_vton_configured": bool(settings.replicate_api_token and settings.replicate_vton_version),
            },
        )

    @app.get("/api/presets", response_model=list[PresetScene])
    def presets() -> list[PresetScene]:
        return list_presets()

    @app.get("/api/samples")
    def list_samples() -> list[dict[str, str]]:
        return [
            {
                "id": sid,
                "name": meta["name"],
                "description": meta["description"],
                "preview_url": f"/api/samples/{sid}/image",
            }
            for sid, meta in SAMPLE_GARMENTS.items()
        ]

    @app.get("/api/samples/{sample_id}/image")
    def get_sample_image(sample_id: str) -> Response:
        try:
            raw, _ = get_sample_garment_bytes(sample_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Sample garment not found.")
        return Response(content=raw, media_type="image/png")

    @app.post("/api/samples/{sample_id}/upload", response_model=UploadRecord)
    def load_sample_as_upload(sample_id: str) -> UploadRecord:
        try:
            raw, filename = get_sample_garment_bytes(sample_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Sample garment not found.")
        sanitized, ext, mime, w, h = validate_and_sanitize_image(raw, settings.max_upload_bytes)
        return manager.register_upload(
            primary_bytes=sanitized,
            primary_filename=filename,
            primary_ext=ext,
            primary_mime=mime,
            primary_dims=(w, h),
            extra_views=[],
        )

    # ------------------------------------------------------------------
    # Secure Upload & Deletion Endpoints
    # ------------------------------------------------------------------

    @app.post("/api/uploads", response_model=UploadRecord, status_code=201)
    async def upload_garment(
        file: UploadFile = File(...),
        back_view: UploadFile | None = File(default=None),
        detail_view: UploadFile | None = File(default=None),
    ) -> UploadRecord:
        try:
            primary_raw = await file.read()
            p_bytes, p_ext, p_mime, p_w, p_h = validate_and_sanitize_image(
                primary_raw, settings.max_upload_bytes
            )
            extras: list[tuple[str, str, bytes, str, str, tuple[int, int]]] = []
            for role, extra_file in (("back", back_view), ("detail", detail_view)):
                if extra_file is None or not extra_file.filename:
                    continue
                e_raw = await extra_file.read()
                if not e_raw:
                    continue
                e_bytes, e_ext, e_mime, e_w, e_h = validate_and_sanitize_image(
                    e_raw, settings.max_upload_bytes
                )
                extras.append((role, Path(extra_file.filename).name, e_bytes, e_ext, e_mime, (e_w, e_h)))
        except StorageValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        safe_name = Path(file.filename or "garment.png").name
        return manager.register_upload(
            primary_bytes=p_bytes,
            primary_filename=safe_name,
            primary_ext=p_ext,
            primary_mime=p_mime,
            primary_dims=(p_w, p_h),
            extra_views=extras,
        )

    @app.delete("/api/uploads/{upload_id}")
    def delete_upload(upload_id: str) -> JSONResponse:
        removed = manager.delete_upload(upload_id)
        if not removed:
            raise HTTPException(status_code=404, detail="Upload not found.")
        return JSONResponse({"deleted": True, "upload_id": upload_id})

    # ------------------------------------------------------------------
    # Generation Jobs, Regeneration, Human Review & Exports
    # ------------------------------------------------------------------

    @app.post("/api/jobs", response_model=JobRecord, status_code=202)
    def create_job(req: CreateJobRequest, background_tasks: BackgroundTasks) -> JobRecord:
        try:
            job_record = manager.create_job(req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if is_serverless_env():
            # Serverless runtimes (e.g. Vercel) can freeze right after returning a response,
            # so execute the pipeline synchronously before responding.
            manager.run_job(job_record.job_id)
            finished = manager.get_job(job_record.job_id)
            return manager.to_job_record(finished) if finished else job_record
        background_tasks.add_task(manager.run_job, job_record.job_id)
        return job_record

    @app.get("/api/jobs/{job_id}", response_model=JobRecord)
    def get_job(job_id: str) -> JobRecord:
        job = manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found or expired.")
        return manager.to_job_record(job)

    @app.post(
        "/api/jobs/{job_id}/variants/{variant_id}/regenerate",
        response_model=VariantResult,
    )
    def regenerate_variant(
        job_id: str,
        variant_id: str,
        req: RegenerateVariantRequest,
    ) -> VariantResult:
        try:
            return manager.regenerate_variant(job_id, variant_id, req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.patch(
        "/api/jobs/{job_id}/variants/{variant_id}/review",
        response_model=VariantResult,
    )
    def review_variant(
        job_id: str,
        variant_id: str,
        req: ReviewVariantRequest,
    ) -> VariantResult:
        try:
            return manager.review_variant(job_id, variant_id, req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get("/api/jobs/{job_id}/variants/{variant_id}/export")
    def export_variant(
        job_id: str,
        variant_id: str,
        export_format: ExportFormat = Query(default="png", alias="format"),
        export_size: ExportSize = Query(default="original", alias="size"),
    ) -> Response:
        try:
            raw_bytes, variant = manager.get_variant_image_bytes(job_id, variant_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

        encoded, ext, mime = _encode_export_image(raw_bytes, export_format, export_size)
        safe_slug = variant.preset_id.replace("/", "-")
        filename = f"atelier-{safe_slug}-{export_size}.{ext}"
        return Response(
            content=encoded,
            media_type=mime,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/jobs/{job_id}/export-bundle")
    def export_bundle(
        job_id: str,
        variant_ids: str | None = Query(default=None, description="Comma-separated variant IDs"),
        export_format: ExportFormat = Query(default="png", alias="format"),
        export_size: ExportSize = Query(default="original", alias="size"),
    ) -> StreamingResponse:
        job = manager.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        record = manager.to_job_record(job)

        selected_set = (
            {vid.strip() for vid in variant_ids.split(",") if vid.strip()}
            if variant_ids
            else {v.variant_id for v in record.variants}
        )
        chosen = [v for v in record.variants if v.variant_id in selected_set]
        if not chosen:
            raise HTTPException(status_code=400, detail="No matching variants selected for export.")

        zip_buf = io.BytesIO()
        report_entries: list[dict[str, object]] = []
        with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for v in chosen:
                try:
                    raw, _ = manager.get_variant_image_bytes(job_id, v.variant_id)
                except KeyError:
                    continue
                encoded, ext, _ = _encode_export_image(raw, export_format, export_size)
                arc_name = f"{v.preset_id}_{v.variant_id[:6]}_{export_size}.{ext}"
                zf.writestr(arc_name, encoded)
                report_entries.append(
                    {
                        "filename": arc_name,
                        "preset": v.preset_name,
                        "provider": v.provider_used,
                        "is_live_ai": v.is_live_ai,
                        "conditioning_strength": v.conditioning_strength,
                        "attempt": v.attempt,
                        "review_decision": v.review_decision,
                        "review_notes": v.review_notes,
                        "metrics": v.metrics.model_dump() if v.metrics else None,
                    }
                )
            audit_report = {
                "job_id": record.job_id,
                "exported_at_utc": record.updated_at.isoformat(),
                "no_training_guaranteed": settings.no_training_opt_out,
                "dominant_colors": [c.model_dump() for c in record.dominant_colors],
                "segmentation_engine": record.segmentation_engine,
                "warnings": record.warnings,
                "variants": report_entries,
            }
            zf.writestr("fidelity_audit_report.json", json.dumps(audit_report, indent=2))

        zip_buf.seek(0)
        return StreamingResponse(
            zip_buf,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="atelier-export-{job_id[:8]}.zip"'
            },
        )

    # ------------------------------------------------------------------
    # Private Signed File Delivery & Retention Purge
    # ------------------------------------------------------------------

    @app.get("/api/files/{token}")
    def serve_signed_file(token: str) -> Response:
        try:
            key = storage.verify_token(token)
            data = storage.read_bytes(key)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="File not found or expired.")

        ext = Path(key).suffix.lower()
        mime_map = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".json": "application/json",
        }
        return Response(
            content=data,
            media_type=mime_map.get(ext, "application/octet-stream"),
            headers={"Cache-Control": "private, max-age=300"},
        )

    @app.post("/api/admin/purge-expired")
    def purge_expired() -> JSONResponse:
        removed = storage.purge_expired()
        return JSONResponse({"purged_objects": removed})

    # ------------------------------------------------------------------
    # Kano Global Modelling FAQ AI Chatbot (Gemini via google-genai SDK)
    # ------------------------------------------------------------------

    @app.post("/api/chat", response_model=ChatResponse)
    def chat_endpoint(req: ChatRequest, request: Request) -> ChatResponse:
        cleaned = req.message.strip()
        if not cleaned:
            raise HTTPException(status_code=400, detail="Please enter a message before sending.")
        if len(cleaned) > settings.chat_max_message_chars:
            raise HTTPException(
                status_code=400,
                detail=f"Message is too long. Please keep it under {settings.chat_max_message_chars} characters.",
            )

        forwarded = request.headers.get("x-forwarded-for", "")
        client_ip = (
            forwarded.split(",")[0].strip()
            if forwarded
            else (request.client.host if request.client else "unknown")
        )
        if not check_chat_rate_limit(client_ip):
            raise HTTPException(
                status_code=429,
                detail="You are sending messages too quickly. Please wait a moment and try again.",
            )

        try:
            reply, model_used = generate_chat_reply(
                message=cleaned,
                history=req.history,
                settings=settings,
            )
        except ChatError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message)

        return ChatResponse(
            reply=reply,
            model=model_used,
            support_url=WHATSAPP_SUPPORT_URL,
        )

    # ------------------------------------------------------------------
    # Built Frontend (SPA) Serving — works locally and on Vercel
    # ------------------------------------------------------------------

    dist_candidates = [
        PROJECT_ROOT / "frontend" / "dist",
        Path.cwd() / "frontend" / "dist",
        # Guaranteed bundled fallback when Vercel deploys only `backend/`
        Path(__file__).resolve().parent / "static",
    ]
    dist_dir = next((p.resolve() for p in dist_candidates if (p / "index.html").is_file()), None)
    if dist_dir is not None:
        index_file = dist_dir / "index.html"
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/", include_in_schema=False)
        def serve_root() -> FileResponse:
            return FileResponse(index_file, media_type="text/html")

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found.")
            if not full_path:
                return FileResponse(index_file, media_type="text/html")
            candidate = (dist_dir / full_path).resolve()
            if dist_dir in candidate.parents and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(index_file, media_type="text/html")

    return app


app = create_app()
