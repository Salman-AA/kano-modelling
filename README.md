# Kano Global Modelling — Model • Innovate • Transform

A full-stack AI web application built for clothing sellers who need **luxury editorial lookbook photography** without risking design drift. Upload a garment photo (with optional back and detail angles), segment the exact garment, generate **4–5 luxury setting variants** with fidelity-locked prompts, verify every output with automated **SSIM + color-delta + edge-correlation** audits, and export marketplace-ready images or ZIP bundles.

> **Garment Fidelity First:** Every stage — border-seeded/neural segmentation, Sobel structural edge conditioning, immutable fidelity-lock prompt clauses, negative prompts, SSIM error heatmaps, human review controls, and honest single-view warnings — prioritizes preserving your exact cut, pattern, trims, and colors.

---

## Architecture

```mermaid
flowchart LR
    U[Seller Upload UI<br/>Primary + Back + Detail] -->|HTTPS / multipart| API[FastAPI Backend]
    API -->|Magic-byte check +<br/>EXIF strip| ST[(Private Storage<br/>Local / S3 / GCS<br/>TTL + Signed URLs)]
    API --> SEG[Segmentation Module<br/>rembg optional /<br/>Flood-Fill + Sobel Edges]
    SEG --> GEN[Pluggable AI Generator<br/>Local Fidelity Preview /<br/>Gemini API / SD+ControlNet]
    GEN --> VAL[Fidelity Validator<br/>Windowed SSIM + Color Delta +<br/>Edge Correlation + Heatmap]
    VAL --> REV{Score >= 85%?}
    REV -->|Yes| EXP[Gallery, Select & Export<br/>PNG / JPEG / WebP / ZIP + Audit JSON]
    REV -->|No / Review| HR[Flagged for Human Review<br/>or Regenerate Stricter]
    HR --> GEN
```

### Project Structure

```text
First_Antigravity/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI routes, security headers, HTTPS redirect, exports, SPA serving
│   │   ├── config.py                # Pydantic settings (.env)
│   │   ├── models.py                # Shared API & validation schemas
│   │   ├── storage.py               # Secure Local (HMAC signed URLs + EXIF strip + TTL), S3 & GCS adapters
│   │   ├── jobs.py                  # Async job runner, regeneration, human review, cascade deletion
│   │   └── pipeline/
│   │       ├── segmentation.py      # Garment mask, tight cutout, color swatches, Sobel edge map
│   │       ├── prompts.py           # 5 luxury presets + immutable garment fidelity clause + negative prompt
│   │       ├── generator.py         # Local Fidelity Preview, Gemini API & Replicate ControlNet adapters
│   │       ├── validation.py        # Windowed Wang-2004 SSIM (or skimage), color delta, diff heatmap
│   │       └── sample_garments.py   # 2 built-in studio samples for instant 1-click testing
│   ├── tests/
│   │   └── test_api_and_pipeline.py # Unit + end-to-end security, SSIM, API & export tests
│   ├── requirements.txt
│   └── requirements-ai-optional.txt
├── frontend/
│   └── dist/
│       ├── index.html               # Mobile-first responsive studio UI & inspection modal
│       ├── styles.css               # Luxury editorial design system (CSS Grid & Flexbox)
│       └── app.js                   # Upload, polling, compare slider, review, regen & ZIP export
├── .env.example
├── run.ps1                          # One-click Windows PowerShell launcher
└── README.md
```

---

## Quick Start (Windows PowerShell)

From inside `Desktop\First_Antigravity`:

```powershell
.\run.ps1
```

Or run manually:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```

Then open **http://127.0.0.1:8000** in your browser.  
API interactive docs are available at **http://127.0.0.1:8000/docs**.

---

## Running Tests

```powershell
.\.venv\Scripts\pytest.exe backend\tests -v
```

Tests verify:
- EXIF/GPS metadata stripping, magic-byte validation, and oversized/corrupt upload rejection
- HMAC-SHA256 signed URL verification (valid, tampered, expired) and path-traversal blocking
- Retention TTL expiration purge & cascade user deletion ("Right to Delete")
- HTTPS redirect middleware & security headers (`X-Content-Type-Options`, `X-Frame-Options`, `X-Atelier-No-Training`)
- Garment segmentation coverage, color swatches & Sobel edge map generation
- Windowed SSIM validation distinguishing exact garment matches (`>= 0.98`) from drifted/recolored garments (`low`)
- Full end-to-end FastAPI workflow: upload → generate 5 luxury variants → regenerate → human review → JPEG/PNG/WebP export → ZIP bundle with `fidelity_audit_report.json`

---

## Switching to Live AI Models & Cloud Storage

Copy `.env.example` to `.env` and configure any of the optional upgrades:

1. **Google Gemini Image Generation**
   ```env
   AI_PROVIDER=gemini
   GEMINI_API_KEY=your-key-here
   ```
   Sends the segmented garment PNG, Sobel structural edge map, optional back/detail photos, and the strict fidelity-lock prompt to the Gemini API.

2. **Stable Diffusion + ControlNet / Inpainting (Replicate)**
   ```env
   AI_PROVIDER=replicate_controlnet
   REPLICATE_API_TOKEN=your-token-here
   REPLICATE_CONTROLNET_VERSION=your-model-version-id
   ```
   Passes the garment cutout, Sobel control image, mask, negative prompt, and `controlnet_conditioning_scale`.

3. **Private Cloud Storage (AWS S3 or Google Cloud Storage)**
   Install optional dependencies from `backend/requirements-ai-optional.txt` and set:
   - `STORAGE_BACKEND=s3` + `S3_BUCKET`, `S3_REGION`, optional `S3_KMS_KEY_ID` (enforces private ACL, SSE encryption, `no-training=true` tags, and presigned URLs).
   - `STORAGE_BACKEND=gcs` + `GCS_BUCKET` (uniform private access, V4 signed URLs, metadata tags).

4. **Neural Segmentation (`rembg`) & `scikit-image` SSIM**
   Install `rembg[cpu]` and/or `scikit-image` from `backend/requirements-ai-optional.txt` — the backend detects and activates them automatically.

---

## Honest Limitations & Seller Best Practices

- **Local Fidelity Preview Mode (Default):** When no live Gemini/Replicate API key is configured, the app runs a deterministic pixel-locked studio compositor over synthesized luxury backdrops. Your exact garment pixels are preserved untouched so you can verify segmentation, edge maps, SSIM scoring, review workflows, and exports immediately with zero API cost.
- **Single-View Constraints:** A single front photo cannot reveal back seams, zippers, inner linings, or true 3D fabric drape in motion. Use the **Back View** and **Detail Close-Up** upload slots whenever possible, and shoot on a plain contrasting surface with even, neutral daylight.
- **Always Inspect Flagged Variants:** Live generative models can occasionally soften tiny embroidery or shift delicate hues. Variants scoring **70–84%** are marked *Review Suggested* and **< 70%** are flagged *Low Match* with a visual **Diff Heatmap** — do not publish flagged outputs without manual verification or regeneration.

---

## Security & Privacy Design

- **Transport Security:** Enable `ENFORCE_HTTPS=true` in production for automatic HTTP→HTTPS redirects and `Strict-Transport-Security` headers.
- **Upload Hygiene:** Magic-byte verification + full Pillow decode + automatic EXIF/GPS stripping + UUID randomized keys.
- **Private Access:** Files are never exposed as public static paths; access is gated by short-lived HMAC-SHA256 signed URLs (`SIGNED_URL_TTL_SECONDS`).
- **Limited Retention:** Objects expire automatically via `RETENTION_HOURS` (and `/api/admin/purge-expired` or cloud bucket lifecycle rules), plus immediate one-click user deletion (`DELETE /api/uploads/{id}`).
- **No Model Training:** `NO_TRAINING_OPT_OUT=true` stamps object metadata and the `X-Atelier-No-Training` response header.

---

## FAQ AI Chatbot (Kano Global Modelling Assistant)

The app includes a built-in floating FAQ chatbot widget (bottom-right) powered by the official **`google-genai` Python SDK** on the FastAPI backend (`POST /api/chat`).

- **Backend module:** `backend/app/chat.py` (reads `GEMINI_API_KEY` strictly on the server — never exposed to browser code, HTML, logs, or GitHub).
- **Default model:** `gemini-3.8-flash` (override anytime via `GEMINI_CHAT_MODEL`).
- **Scope & tone:** Warm, respectful greeting-first assistant covering uploading, Male/Female model selection, luxury settings, Fidelity Lock, saving/downloading single images or ZIP bundles, troubleshooting results, and privacy/auto-delete. For anything outside its knowledge, it kindly apologizes and directs users to WhatsApp support (`https://wa.me/qr/4IREVPSIWLSYE1?s=p`).
- **Validation & safety:** Trimmed non-empty input, 1,000-character limit, bounded conversation history (last 8 messages), per-client sliding-window rate limit (20 req/min per serverless instance), and safe error mapping (`400`, `429`, `502`, `503`, `504`).

### Local Setup

1. Install dependencies (already includes `google-genai`):
   ```powershell
   .\.venv\Scripts\pip.exe install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and add your Gemini API key:
   ```env
   GEMINI_API_KEY=your-gemini-api-key-here
   GEMINI_CHAT_MODEL=gemini-3.8-flash
   ```
3. Run `.\run.ps1`, open `http://127.0.0.1:8000`, and click **Ask FAQ**.

### Vercel Deployment Setup

1. In your Vercel project, go to **Settings → Environment Variables**.
2. Add **`GEMINI_API_KEY`** with your key from [Google AI Studio](https://aistudio.google.com/apikey) (never prefix it with `NEXT_PUBLIC_`).
3. *(Optional)* Add **`GEMINI_CHAT_MODEL`** (defaults to `gemini-3.8-flash`) and **`APP_SECRET_KEY`** (recommended for signed URL consistency across instances).
4. Redeploy from the Vercel dashboard (or push to `main` to trigger auto-deploy).
5. **Frontend sync reminder:** Vercel bundles `backend/app/static/` as the guaranteed static fallback alongside `frontend/dist/`. Whenever you edit files in `frontend/dist/`, copy them into `backend/app/static/` before pushing.
