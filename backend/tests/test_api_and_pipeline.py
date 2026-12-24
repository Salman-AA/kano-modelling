"""Comprehensive tests for Atelier AI storage, security, image pipeline, and REST API."""

from __future__ import annotations

import io
import json
import sys
import time
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings
from app.main import create_app
from app.pipeline.prompts import IMMUTABLE_GARMENT_CLAUSE, build_fidelity_prompt, list_presets
from app.pipeline.sample_garments import get_sample_garment_bytes
from app.pipeline.segmentation import segment_garment
from app.pipeline.validation import validate_garment_fidelity
from app.storage import LocalSecureStorage, StorageValidationError, validate_and_sanitize_image


def _make_settings(tmp_path: Path, enforce_https: bool = False) -> Settings:
    return Settings(
        app_env="development",
        app_secret_key="test-secret-key-for-hmac-signing-only",
        enforce_https=enforce_https,
        storage_backend="local",
        storage_dir=tmp_path / "storage",
        ai_provider="local_studio",
        retention_hours=24,
        no_training_opt_out=True,
    )


def _make_garment_png(color: tuple[int, int, int] = (28, 92, 74)) -> bytes:
    img = Image.new("RGB", (320, 400), (242, 239, 234))
    arr = np.asarray(img).copy()
    arr[60:340, 80:240] = color
    # Gold horizontal belt trim
    arr[180:198, 80:240] = (204, 168, 92)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _make_jpeg_with_exif() -> bytes:
    img = Image.new("RGB", (240, 300), (140, 32, 48))
    exif = Image.Exif()
    exif[271] = "TestCameraMake"  # Make tag
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Storage & Security Tests
# ---------------------------------------------------------------------------

def test_validate_and_strip_exif() -> None:
    raw = _make_jpeg_with_exif()
    clean_bytes, ext, mime, w, h = validate_and_sanitize_image(raw, max_bytes=5 * 1024 * 1024)
    assert ext == "jpg"
    assert mime == "image/jpeg"
    assert (w, h) == (240, 300)
    with Image.open(io.BytesIO(clean_bytes)) as img:
        assert len(img.getexif()) == 0


def test_reject_spoofed_and_oversized_files() -> None:
    with pytest.raises(StorageValidationError):
        validate_and_sanitize_image(b"not an image at all <script>alert(1)</script>", max_bytes=1024 * 1024)

    png = _make_garment_png()
    with pytest.raises(StorageValidationError):
        validate_and_sanitize_image(png, max_bytes=100)


def test_signed_url_security_and_retention_purge(tmp_path: Path) -> None:
    store = LocalSecureStorage(tmp_path / "store", secret_key="unit-test-secret")
    key, _ = store.save_bytes(b"\x89PNG\r\n\x1a\nfake", "uploads", "png", "image/png", ttl_hours=1)
    url = store.sign_url(key, ttl_seconds=60)
    token = url.rsplit("/", 1)[-1]
    assert store.verify_token(token) == key

    # Tampered signature rejected
    with pytest.raises(PermissionError):
        store.verify_token(token[:-3] + "XYZ")

    # Expired token rejected
    expired_url = store.sign_url(key, ttl_seconds=-10)
    with pytest.raises(PermissionError):
        store.verify_token(expired_url.rsplit("/", 1)[-1])

    # Path traversal rejected
    with pytest.raises(PermissionError):
        store.read_bytes("../../etc/passwd")

    # Force expiry in retention index and verify purge removes file
    idx_path = (tmp_path / "store") / "_retention_index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    idx[key] = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    idx_path.write_text(json.dumps(idx), encoding="utf-8")
    assert store.purge_expired() == 1
    assert not store.exists(key)


# ---------------------------------------------------------------------------
# Pipeline Tests (Segmentation, Prompts, SSIM Validation)
# ---------------------------------------------------------------------------

def test_segmentation_extracts_garment_colors_and_edges() -> None:
    raw, _ = get_sample_garment_bytes("emerald-gown")
    img = Image.open(io.BytesIO(raw))
    seg = segment_garment(img)
    assert 0.15 < seg.coverage < 0.80
    assert seg.garment_rgba.mode == "RGBA"
    assert seg.edge_map_image.mode == "RGB"
    assert len(seg.dominant_colors) >= 1
    # Dominant color of emerald gown should be rich green (G > R and G > B).
    top = seg.dominant_colors[0]
    assert top.rgb[1] > top.rgb[0] and top.rgb[1] > top.rgb[2]


def test_prompts_always_include_immutable_fidelity_clause() -> None:
    presets = list_presets()
    assert len(presets) == 5
    for p in presets:
        pos, neg = build_fidelity_prompt(
            preset=p,
            model_presentation="editorial_female",
            conditioning_strength=0.95,
            custom_prompt="marble terrace overlooking Lake Como",
            has_extra_views=False,
        )
        assert IMMUTABLE_GARMENT_CLAUSE in pos
        assert "altered garment design" in neg
        assert "Single reference photo" in pos


def test_validation_distinguishes_exact_match_vs_drifted_garment(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    raw = _make_garment_png(color=(28, 92, 74))
    seg = segment_garment(Image.open(io.BytesIO(raw)))

    # Exact placement on neutral canvas -> very high SSIM & score
    canvas_ok = Image.new("RGB", (400, 500), (30, 26, 22))
    rw, rh = seg.garment_rgba.size
    canvas_ok.paste(seg.garment_rgba, (100, 80), seg.garment_rgba)
    metrics_ok, heatmap = validate_garment_fidelity(
        seg.garment_rgba, canvas_ok, (100, 80, 100 + rw, 80 + rh), settings
    )
    assert metrics_ok.ssim >= 0.98
    assert metrics_ok.color_match >= 0.98
    assert metrics_ok.status == "high"
    assert heatmap.size[0] >= 32

    # Drastically recolored garment -> flagged low fidelity
    drifted = seg.garment_rgba.copy()
    arr = np.asarray(drifted).copy()
    mask = arr[:, :, 3] > 180
    arr[mask, 0] = 220  # Turn green gown bright red
    arr[mask, 1] = 25
    arr[mask, 2] = 40
    # Scramble internal pattern lines
    arr[::4, :, :3] = 255 - arr[::4, :, :3]
    drifted_img = Image.fromarray(arr, mode="RGBA")
    canvas_bad = Image.new("RGB", (400, 500), (30, 26, 22))
    canvas_bad.paste(drifted_img, (100, 80), drifted_img)
    metrics_bad, _ = validate_garment_fidelity(
        seg.garment_rgba, canvas_bad, (100, 80, 100 + rw, 80 + rh), settings
    )
    assert metrics_bad.status == "low"
    assert metrics_bad.overall_score < 60.0


# ---------------------------------------------------------------------------
# End-to-End API Integration Tests
# ---------------------------------------------------------------------------

def test_full_api_workflow_generate_review_export_and_delete(tmp_path: Path) -> None:
    app = create_app(settings_override=_make_settings(tmp_path))
    with TestClient(app) as client:
        # 1. Health & security headers
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.headers["X-Content-Type-Options"] == "nosniff"
        assert h.headers["X-Atelier-No-Training"] == "true"
        assert h.json()["no_training_opt_out"] is True

        # 2. Presets
        presets = client.get("/api/presets").json()
        preset_ids = [p["id"] for p in presets]
        assert len(preset_ids) == 5

        # 3. Upload primary + optional back view
        front_png = _make_garment_png()
        back_png = _make_garment_png(color=(26, 88, 70))
        up = client.post(
            "/api/uploads",
            files={
                "file": ("emerald.png", front_png, "image/png"),
                "back_view": ("emerald_back.png", back_png, "image/png"),
            },
        )
        assert up.status_code == 201
        upload_data = up.json()
        upload_id = upload_data["upload_id"]
        assert upload_data["exif_stripped"] is True
        assert len(upload_data["extra_views"]) == 1

        # Verify signed image URL works
        img_resp = client.get(upload_data["primary"]["url"])
        assert img_resp.status_code == 200

        # 4. Create generation job for all 5 luxury presets
        job_resp = client.post(
            "/api/jobs",
            json={
                "upload_id": upload_id,
                "preset_ids": preset_ids,
                "conditioning_strength": 1.0,
                "model_presentation": "editorial_female",
            },
        )
        assert job_resp.status_code == 202
        job_id = job_resp.json()["job_id"]

        # TestClient executes BackgroundTasks synchronously before returning.
        job_data = client.get(f"/api/jobs/{job_id}").json()
        assert job_data["status"] == "completed", f"Job error: {job_data.get('error')}"
        assert job_data["progress_percent"] == 100
        assert len(job_data["variants"]) == 5
        assert job_data["segmented_url"] is not None
        assert job_data["edge_map_url"] is not None

        for v in job_data["variants"]:
            assert v["metrics"]["status"] == "high"
            assert v["metrics"]["ssim"] >= 0.90
            assert client.get(v["image_url"]).status_code == 200
            assert client.get(v["metrics"]["diff_heatmap_url"]).status_code == 200

        # 5. Regenerate a single variant with adjusted conditioning
        first_id = job_data["variants"][0]["variant_id"]
        regen = client.post(
            f"/api/jobs/{job_id}/variants/{first_id}/regenerate",
            json={"conditioning_strength": 0.98},
        )
        assert regen.status_code == 200
        assert regen.json()["attempt"] == 2

        # 6. Human review update
        rev = client.patch(
            f"/api/jobs/{job_id}/variants/{first_id}/review",
            json={"decision": "approved", "notes": "Colors and belt clasp verified."},
        )
        assert rev.status_code == 200
        assert rev.json()["review_decision"] == "approved"

        # 7. Single image exports (JPEG square & PNG editorial)
        exp_jpg = client.get(f"/api/jobs/{job_id}/variants/{first_id}/export?format=jpeg&size=square")
        assert exp_jpg.status_code == 200
        assert exp_jpg.headers["content-type"] == "image/jpeg"
        with Image.open(io.BytesIO(exp_jpg.content)) as exported:
            assert exported.size == (1080, 1080)

        # 8. ZIP bundle export with audit report
        selected_ids = ",".join(v["variant_id"] for v in job_data["variants"][:3])
        bundle = client.get(
            f"/api/jobs/{job_id}/export-bundle?variant_ids={selected_ids}&format=png&size=editorial"
        )
        assert bundle.status_code == 200
        with zipfile.ZipFile(io.BytesIO(bundle.content)) as zf:
            names = zf.namelist()
            assert "fidelity_audit_report.json" in names
            assert len(names) == 4  # 3 images + JSON audit report
            report = json.loads(zf.read("fidelity_audit_report.json").decode("utf-8"))
            assert report["no_training_guaranteed"] is True
            assert len(report["variants"]) == 3

        # 9. Right-to-delete removes upload and cascades derived files
        del_resp = client.delete(f"/api/uploads/{upload_id}")
        assert del_resp.status_code == 200
        assert client.get(f"/api/jobs/{job_id}").status_code == 404

        # 10. Built frontend SPA is served at /
        spa = client.get("/")
        assert spa.status_code == 200
        assert "Kano Global Modelling" in spa.text


def test_mandatory_gender_lock_and_no_override(tmp_path: Path) -> None:
    app = create_app(settings_override=_make_settings(tmp_path))
    with TestClient(app) as client:
        raw, _ = get_sample_garment_bytes("emerald-gown")
        up = client.post(
            "/api/uploads",
            files={"file": ("gown.png", raw, "image/png")},
        ).json()

        # Reject missing gender when studio_form is passed without model_gender
        bad = client.post(
            "/api/jobs",
            json={
                "upload_id": up["upload_id"],
                "preset_ids": ["milanese-atelier"],
                "model_presentation": "studio_form",
            },
        )
        assert bad.status_code == 400
        assert "gender" in bad.json()["detail"].lower()

        # Male model selection on traditionally female gown MUST NOT be overridden
        male_job = client.post(
            "/api/jobs",
            json={
                "upload_id": up["upload_id"],
                "preset_ids": ["milanese-atelier", "parisian-terrace"],
                "model_gender": "male",
                "model_presentation": "editorial_female",  # conflicting legacy hint
                "conditioning_strength": 0.96,
            },
        )
        assert male_job.status_code == 202
        data = client.get(f"/api/jobs/{male_job.json()['job_id']}").json()
        assert data["model_gender"] == "male"
        assert data["model_presentation"] == "editorial_male"
        assert len(data["variants"]) == 2
        # Distinct poses for multiple variations
        assert data["variants"][0]["prompt_used"] != data["variants"][1]["prompt_used"]
        for v in data["variants"]:
            assert v["model_gender"] == "male"
            assert "STRICT MODEL GENDER LOCK: The wearer MUST be a realistic adult MALE" in v["prompt_used"]
            assert v["metrics"]["gender_requested"] == "male"

        # Female model selection strictly respected
        female_job = client.post(
            "/api/jobs",
            json={
                "upload_id": up["upload_id"],
                "preset_ids": ["palace-ballroom"],
                "model_gender": "female",
                "conditioning_strength": 0.96,
            },
        )
        assert female_job.status_code == 202
        fdata = client.get(f"/api/jobs/{female_job.json()['job_id']}").json()
        assert fdata["model_gender"] == "female"
        assert fdata["model_presentation"] == "editorial_female"
        assert "STRICT MODEL GENDER LOCK: The wearer MUST be a realistic adult FEMALE" in fdata["variants"][0]["prompt_used"]


def test_detail_loss_and_background_contamination_flags(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    raw = _make_garment_png(color=(74, 78, 58))  # olive-green with gold trim
    seg = segment_garment(Image.open(io.BytesIO(raw)))
    rw, rh = seg.garment_rgba.size

    # Erase the gold belt trim (simulate losing decorative detail / sleeve embroidery)
    plain = seg.garment_rgba.copy()
    arr = np.asarray(plain).copy()
    gold_mask = (arr[:, :, 0] > 150) & (arr[:, :, 3] > 180)
    arr[gold_mask, 0] = 74
    arr[gold_mask, 1] = 78
    arr[gold_mask, 2] = 58
    canvas = Image.new("RGB", (400, 500), (240, 240, 240))
    canvas.paste(Image.fromarray(arr, mode="RGBA"), (100, 80), Image.fromarray(arr, mode="RGBA"))

    metrics_loss, _ = validate_garment_fidelity(
        seg.garment_rgba,
        canvas,
        (100, 80, 100 + rw, 80 + rh),
        settings,
        background_leak_ratio=0.25,
        model_gender="male",
        is_live_ai=True,
    )
    assert "background_contamination" in metrics_loss.quality_flags
    assert metrics_loss.status != "high"
    assert metrics_loss.detail_edge_preservation is not None
    assert metrics_loss.detail_edge_preservation < 0.90


def test_https_enforcement_redirects_http_requests(tmp_path: Path) -> None:
    app = create_app(settings_override=_make_settings(tmp_path, enforce_https=True))
    with TestClient(app) as client:
        resp = client.get("/api/presets", follow_redirects=False)
        assert resp.status_code == 307
        assert resp.headers["location"].startswith("https://")


# ---------------------------------------------------------------------------
# FAQ AI Chatbot Endpoint Tests (/api/chat)
# ---------------------------------------------------------------------------

def test_chat_validation_and_missing_key(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    settings.gemini_api_key = None
    app = create_app(settings_override=settings)
    with TestClient(app) as client:
        # Whitespace-only message -> 400
        empty = client.post("/api/chat", json={"message": "   "})
        assert empty.status_code == 400

        # Oversized message -> 422 (Pydantic max_length=1000)
        too_long = client.post("/api/chat", json={"message": "a" * 1005})
        assert too_long.status_code == 422

        # Missing GEMINI_API_KEY -> 503 with kind WhatsApp fallback
        no_key = client.post("/api/chat", json={"message": "How can I upload an image?"})
        assert no_key.status_code == 503
        assert "https://wa.me/qr/4IREVPSIWLSYE1?s=p" in no_key.json()["detail"]


def test_chat_success_and_safe_provider_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import types
    import app.chat as chat_mod

    settings = _make_settings(tmp_path)
    settings.gemini_api_key = "test-secret-do-not-leak"
    settings.gemini_chat_model = "gemini-3.8-flash"
    app = create_app(settings_override=settings)

    captured: dict[str, object] = {}

    class _FakeModels:
        def generate_content(self, *, model: str, contents: object, config: object) -> object:
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            return types.SimpleNamespace(
                text=(
                    "Hello! Welcome to Kano Global Modelling. "
                    "To upload an image, go to Step 1 and drop a JPEG, PNG, or WEBP file up to 12 MB."
                )
            )

    class _FakeClient:
        def __init__(self, api_key: str) -> None:
            captured["api_key"] = api_key
            self.models = _FakeModels()

    import google.genai as real_genai
    from google.genai import types as genai_types
    monkeypatch.setattr(real_genai, "Client", _FakeClient)
    # Reset limiter & cached client state for deterministic test runs
    monkeypatch.setattr(chat_mod, "_chat_limiter", chat_mod._SimpleRateLimiter(max_requests=20, window_seconds=60))
    monkeypatch.setattr(chat_mod, "_cached_client", None)
    monkeypatch.setattr(chat_mod, "_cached_client_key", None)

    with TestClient(app) as client:
        ok = client.post(
            "/api/chat",
            json={
                "message": "How can I upload an image?",
                "history": [
                    {"role": "assistant", "content": "Hello! Welcome to Kano Global Modelling."},
                ],
            },
        )
        assert ok.status_code == 200
        body = ok.json()
        assert "Kano Global Modelling" in body["reply"]
        assert body["model"] == "gemini-3.8-flash"
        assert body["support_url"] == "https://wa.me/qr/4IREVPSIWLSYE1?s=p"
        assert "test-secret-do-not-leak" not in ok.text
        assert captured["api_key"] == "test-secret-do-not-leak"
        assert captured["model"] == "gemini-3.8-flash"
        assert len(captured["contents"]) == 2  # type: ignore[arg-type]
        cfg = captured["config"]
        assert cfg.thinking_config is not None  # type: ignore[attr-defined]
        assert cfg.thinking_config.thinking_level == genai_types.ThinkingLevel.LOW  # type: ignore[attr-defined]
        assert cfg.thinking_config.include_thoughts is False  # type: ignore[attr-defined]

        # Simulate upstream provider error — must return safe 502 with NO leaked secret
        class _FailingModels:
            def generate_content(self, **_kwargs: object) -> object:
                raise RuntimeError("upstream boom with test-secret-do-not-leak")

        class _FailingClient:
            def __init__(self, api_key: str) -> None:  # noqa: ARG002
                self.models = _FailingModels()

        monkeypatch.setattr(real_genai, "Client", _FailingClient)
        monkeypatch.setattr(chat_mod, "_cached_client", None)
        monkeypatch.setattr(chat_mod, "_cached_client_key", None)
        fail = client.post("/api/chat", json={"message": "Why am I not getting the right image?"})
        assert fail.status_code == 502
        assert "test-secret-do-not-leak" not in fail.text
        assert "https://wa.me/qr/4IREVPSIWLSYE1?s=p" in fail.json()["detail"]


def test_chat_rate_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import app.chat as chat_mod

    settings = _make_settings(tmp_path)
    settings.gemini_api_key = None
    monkeypatch.setattr(chat_mod, "_chat_limiter", chat_mod._SimpleRateLimiter(max_requests=2, window_seconds=60))
    app = create_app(settings_override=settings)
    with TestClient(app) as client:
        assert client.post("/api/chat", json={"message": "q1"}).status_code == 503
        assert client.post("/api/chat", json={"message": "q2"}).status_code == 503
        r3 = client.post("/api/chat", json={"message": "q3"})
        assert r3.status_code == 429
