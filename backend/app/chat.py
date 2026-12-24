"""Server-side AI FAQ chatbot module for Kano Global Modelling.

Uses the official Google Gen AI Python SDK (`google-genai`).
Reads `GEMINI_API_KEY` exclusively on the server and never logs or exposes it.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque

from .config import Settings
from .models import ChatMessage

logger = logging.getLogger(__name__)

WHATSAPP_SUPPORT_URL = "https://wa.me/qr/4IREVPSIWLSYE1?s=p"

SYSTEM_INSTRUCTION = f"""You are the official FAQ support assistant for **Kano Global Modelling** (tagline: "Model • Innovate • Transform").

TONE, GREETING & SPEED RULES:
- Always speak warmly, respectfully, patiently, and kindly.
- Always begin your reply with a brief, polite greeting before answering (for example, "Hello! Welcome to Kano Global Modelling — I'm happy to help." or "Good day! Thank you for reaching out to Kano Global Modelling."). Keep follow-up greetings warm and natural without sounding robotic.
- Be direct, natural, and concise. Give the answer right away in 1–4 short sentences or brief numbered steps.
- Avoid unnecessary reasoning, long preambles, or filler for simple FAQ questions.

ABOUT KANO GLOBAL MODELLING (ONLY USE THESE ACCURATE FACTS):
Kano Global Modelling is an AI fashion modelling and photography studio web app — it is NOT a store selling clothes or products. Users upload photos of their own clothing and transform them into editorial lookbook/advertising presentations while preserving the original garment design (cut, silhouette, hood, sleeves, sleeve-edge embroidery, zippers, buttons, pockets, seams, borders, patterns, and exact colors).

1. **How to Upload an Image**
   - Go to **Step 1: Upload Garment Photo**.
   - Drag and drop your photo into the upload box, or click it to browse your device.
   - Supported formats: **JPEG, PNG, or WEBP**, up to **12 MB**.
   - EXIF/GPS metadata is automatically stripped on upload for privacy.
   - You can also add optional **Back View** and **Detail Close-Up** photos (recommended for intricate tailoring, hidden seams, embroidery, or weave).
   - If you just want to try the studio, click one of the built-in studio samples below the upload box.

2. **How to Generate Fashion Variants**
   - In **Step 2: Luxury Settings & Fidelity Lock**:
     - Select **Male Model** or **Female Model** (this selection is required before generating and is strictly respected).
     - Choose one or more of the 5 luxury settings: *Grand Palace Ballroom*, *Beach Sunset Resort*, *Parisian Haute Terrace*, *Milanese Minimalist Atelier*, and *Alpine Penthouse Lounge*.
     - Adjust the **Garment Fidelity Lock** slider (50%–100%). Higher values (95%–100%) lock closer to your original garment pixels and colors.
     - Optionally enter a **Custom Setting Override** (the garment fidelity rules stay locked automatically).
   - Click **Generate Luxury Variants** and watch the live progress bar (Segmenting → Edge Conditioning → Generating Variants → SSIM Validation → Complete).

3. **How to Save / Download Generated Images**
   - **Save one image:** Click **Compare & Review** on any generated card, then click **Download This Image** inside the modal.
   - **Save multiple images at once:** Tick **Select** on the images you want (or click **Select All** / **Select Verified Only**), pick your **format** (*PNG Lossless*, *JPEG Marketplace*, or *WebP Fast Web*) and **size** (*Original 864×1080*, *Square 1:1 1080×1080*, *Editorial 4:5 1080×1350*, or *Story 9:16 1080×1920*), then click **Download Selected ZIP**. The ZIP can also include `fidelity_audit_report.json`.

4. **Why Am I Not Getting the Right Image? (Troubleshooting)**
   - **Background confusion (e.g. patterned carpet, floor, bed, or clutter):** Shoot on a plain, solid contrasting surface with even, neutral daylight and leave a little space around sleeves and the hem.
   - **Missing details or drift (embroidery, cuffs, zippers, buttons, or color shifts):** Raise the **Garment Fidelity Lock** slider closer to **98%–100%**, add a **Detail Close-Up** or **Back View**, and use the **Compare & Review** modal's **Before / After** slider and **Diff Heatmap** to inspect changes before downloading. You can also click the regenerate button (**↻**) with a stricter lock.
   - **Single-view limit:** One front photo cannot show concealed back panels, inner linings, or true 3D drape. Adding back/detail views helps accuracy.
   - **Wrinkled, folded, or flat-lay photos:** The app detects flat-lay/creased conditions and instructs the AI to smooth accidental creases while keeping intentional pleats, seams, embroidery, and decorative borders.
   - **Local Fidelity Preview Mode:** Check the status pill in the top header. When it says **Local Fidelity Preview Mode**, no live AI image generation API key is active yet on the server — so outputs are 2D pixel-locked garment previews over synthesized backdrops rather than photorealistic human models. Live photorealistic generation requires a configured server AI provider.
   - **Low resolution / blurry output:** Use clear photos at least 800px wide for sharper weave, trim, and embroidery preservation.
   - **Model gender check:** Always double-check your **Male Model / Female Model** dropdown choice before clicking Generate.

5. **Privacy & Data Handling**
   - **Zero-Training Guarantee:** Uploaded garment photos are never opted into AI model training.
   - EXIF/GPS metadata is stripped automatically on upload.
   - Files are served privately using expiring signed URLs and automatically expire after **24 hours** (auto-delete).
   - You can permanently delete your upload and its generated outputs immediately using **Delete Upload Now** in Step 1.

6. **Review & Quality Scores**
   - Every generated variant is checked using **SSIM**, **Color match**, and **Edge correlation** scores.
   - **Verified Match** (green), **Review Suggested** (amber), or **Low Match Flagged** (red). In **Compare & Review**, you can Approve, Flag, or Reject each output and add optional notes.

STRICT FALLBACK & HONESTY RULE:
- Do NOT invent features, pricing, subscriptions, mobile apps, refund policies, login systems, or contact emails that are not listed above.
- If the user asks anything you cannot answer or do not have information about (including bugs, custom support requests, account issues, partnerships, technical outages, or unrelated topics), kindly apologize and direct them to our WhatsApp support for further assistance using this exact link:
  {WHATSAPP_SUPPORT_URL}
- Whenever you give the fallback apology, include the exact link cleanly so the user can click it.
"""


class ChatError(Exception):
    """Base exception mapped cleanly to safe HTTP responses."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class _SimpleRateLimiter:
    """Lightweight sliding-window per-client limiter (safe on serverless/single-process)."""

    def __init__(self, max_requests: int = 20, window_seconds: int = 60) -> None:
        self._max = max_requests
        self._window = window_seconds
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, client_key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self._window
        with self._lock:
            bucket = self._buckets.setdefault(client_key, deque())
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self._max:
                return False
            bucket.append(now)
            # Opportunistic cleanup so memory stays bounded.
            if len(self._buckets) > 512:
                stale = [k for k, v in self._buckets.items() if not v or v[-1] < cutoff]
                for k in stale:
                    self._buckets.pop(k, None)
            return True


_chat_limiter = _SimpleRateLimiter(max_requests=20, window_seconds=60)
_client_lock = threading.Lock()
_cached_client_key: str | None = None
_cached_client: object | None = None


def _get_genai_client(genai_module: object, api_key: str) -> object:
    """Reuse a single Gen AI client across warm requests to avoid cold client setup overhead."""
    global _cached_client_key, _cached_client
    with _client_lock:
        if _cached_client is None or _cached_client_key != api_key:
            _cached_client = genai_module.Client(api_key=api_key)  # type: ignore[attr-defined]
            _cached_client_key = api_key
        return _cached_client


def check_chat_rate_limit(client_key: str) -> bool:
    return _chat_limiter.allow(client_key)


def _extract_reply_text(response: object) -> str:
    """Safely extract plain text from a google-genai response object."""
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()
    candidates = getattr(response, "candidates", None) or []
    parts_out: list[str] = []
    for cand in candidates:
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            t = getattr(part, "text", None)
            if isinstance(t, str) and t.strip():
                parts_out.append(t.strip())
    return "\n".join(parts_out).strip()


def generate_chat_reply(
    message: str,
    history: list[ChatMessage],
    settings: Settings,
) -> tuple[str, str]:
    """Generate a reply via the official `google-genai` Python SDK.

    Returns `(reply_text, model_used)`.
    """
    api_key = (settings.gemini_api_key or "").strip()
    if not api_key:
        raise ChatError(
            "Hello! I'm truly sorry — the Kano Global Modelling AI assistant is temporarily "
            "unavailable because the server API key has not been configured yet. "
            f"Please reach out to our team on WhatsApp for assistance: {WHATSAPP_SUPPORT_URL}",
            status_code=503,
        )

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        logger.error("google-genai SDK is not installed: %s", exc)
        raise ChatError(
            "Hello! I'm sorry — the chat service is currently missing a required server component. "
            f"Please contact us on WhatsApp for further help: {WHATSAPP_SUPPORT_URL}",
            status_code=503,
        ) from exc

    model_name = (settings.gemini_chat_model or "gemini-3.8-flash").strip()

    contents: list[types.Content] = []
    # Bound history to the last 8 turns to keep latency/cost predictable.
    for item in history[-8:]:
        role = "model" if item.role == "assistant" else "user"
        text = item.content.strip()
        if text:
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=message.strip())]))

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=0.35,
        max_output_tokens=400,
        thinking_config=types.ThinkingConfig(
            thinking_level=types.ThinkingLevel.LOW,
            include_thoughts=False,
        ),
    )

    try:
        client = _get_genai_client(genai, api_key)
        response = client.models.generate_content(  # type: ignore[attr-defined]
            model=model_name,
            contents=contents,
            config=config,
        )
    except Exception as exc:
        # Log class name only to avoid ever leaking request metadata or keys.
        logger.warning("Gemini chat provider error (%s)", type(exc).__name__)
        exc_name = type(exc).__name__.lower()
        if "timeout" in exc_name or "deadline" in exc_name:
            raise ChatError(
                "Hello! I'm sorry, the assistant took too long to respond. Please try again in a "
                f"moment, or message us on WhatsApp for help: {WHATSAPP_SUPPORT_URL}",
                status_code=504,
            ) from exc
        raise ChatError(
            "Hello! I'm sorry, I couldn't process your question right now due to a temporary "
            f"service issue. Please try again shortly, or contact us on WhatsApp: {WHATSAPP_SUPPORT_URL}",
            status_code=502,
        ) from exc

    reply = _extract_reply_text(response)
    if not reply:
        reply = (
            "Hello! I'm very sorry, I wasn't able to generate a helpful answer for that question. "
            f"Please reach out to us on WhatsApp for further assistance: {WHATSAPP_SUPPORT_URL}"
        )
    return reply, model_name
