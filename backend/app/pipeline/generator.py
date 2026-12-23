"""Pluggable garment-on-model image generation module.

Supported providers:
1. `gemini` — Calls Google Gemini image generation API (`GEMINI_API_KEY`) passing
   the segmented garment PNG, optional back/detail photos, and strict fidelity prompts.
   Honors `NO_TRAINING_OPT_OUT` (Vertex / paid Gemini API tiers do not train on inputs).
2. `replicate_controlnet` — Calls a Stable Diffusion + ControlNet / IP-Adapter /
   inpainting deployment (`REPLICATE_API_TOKEN`) conditioned on the Sobel edge map
   and garment mask with explicit negative prompts.
3. `local_studio` — Deterministic zero-API-key high-fidelity preview compositor.
   Renders rich luxury architectural backdrops for all 5 presets, places a sleek
   editorial model / couture form silhouette, and composites the **exact segmented
   garment pixels** inside the core mask without warping prints, trims, or colors.
   Clearly tagged `is_live_ai=False` in API responses and UI badges.

Fidelity trade-off note:
Single-photo inputs cannot reveal hidden back panels, inner linings, or 3D drape
physics under motion. Always encourage sellers to verify outputs and supply extra
front/back/detail angles whenever available.
"""

from __future__ import annotations

import base64
import io
import math
import time
from dataclasses import dataclass

import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ..config import Settings
from ..models import ModelPresentation, PresetScene
from .segmentation import SegmentationResult


@dataclass
class GenerationOutput:
    image: Image.Image
    garment_bbox: tuple[int, int, int, int]
    provider_used: str
    is_live_ai: bool
    generation_ms: int
    warnings: list[str]


# ---------------------------------------------------------------------------
# Luxury architectural backdrop synthesis (Local Fidelity Preview Mode)
# ---------------------------------------------------------------------------

def _linear_gradient(
    w: int,
    h: int,
    stops: list[tuple[float, tuple[int, int, int]]],
) -> np.ndarray:
    """Create a smooth vertical RGB gradient from normalized stops `[(pos, (r,g,b))]`."""
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)
    out = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(3):
        xp = [s[0] for s in stops]
        fp = [float(s[1][c]) for s in stops]
        out[:, :, c] = np.interp(ys, xp, fp)[:, None]
    return out


def _add_radial_glow(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    color: tuple[int, int, int],
    intensity: float,
) -> None:
    h, w, _ = canvas.shape
    yy, xx = np.ogrid[0:h, 0:w]
    d2 = ((xx - cx) / max(rx, 1.0)) ** 2 + ((yy - cy) / max(ry, 1.0)) ** 2
    falloff = np.exp(-d2 * 1.8) * intensity
    for c in range(3):
        canvas[:, :, c] += falloff * float(color[c])


def _draw_bokeh_lights(
    img: Image.Image,
    lights: list[tuple[float, float, float, tuple[int, int, int, int]]],
) -> Image.Image:
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    w, h = img.size
    for nx, ny, nr, rgba in lights:
        cx, cy, r = nx * w, ny * h, nr * min(w, h)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=rgba)
    layer = layer.filter(ImageFilter.GaussianBlur(radius=min(w, h) * 0.018))
    return Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")


def _render_luxury_scene(preset_id: str, w: int = 864, h: int = 1080, seed: int = 0) -> Image.Image:
    """Synthesize a crisp, atmospheric luxury backdrop matching the chosen preset."""
    rng = np.random.default_rng(42 + seed + sum(ord(c) for c in preset_id))

    if preset_id == "palace-ballroom":
        bg = _linear_gradient(
            w, h,
            [
                (0.00, (32, 24, 19)),
                (0.42, (82, 58, 36)),
                (0.70, (124, 92, 56)),
                (0.73, (56, 44, 34)),
                (1.00, (24, 18, 14)),
            ],
        )
        _add_radial_glow(bg, w * 0.50, h * 0.16, w * 0.42, h * 0.25, (235, 188, 108), 0.52)
        _add_radial_glow(bg, w * 0.22, h * 0.34, w * 0.26, h * 0.22, (208, 158, 86), 0.26)
        _add_radial_glow(bg, w * 0.78, h * 0.34, w * 0.26, h * 0.22, (208, 158, 86), 0.26)
        img = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(img, "RGBA")
        # Grand palace arches & gilded columns.
        horizon = int(h * 0.72)
        for ax in (0.14, 0.50, 0.86):
            aw = int(w * 0.24)
            cx = int(w * ax)
            draw.rounded_rectangle(
                (cx - aw // 2, int(h * 0.13), cx + aw // 2, horizon),
                radius=aw // 2,
                fill=(48, 34, 24, 130),
                outline=(205, 168, 102, 95),
                width=3,
            )
            draw.rectangle((cx - aw // 2 - 22, int(h * 0.04), cx - aw // 2 - 2, horizon), fill=(96, 74, 48, 115))
            draw.rectangle((cx + aw // 2 + 2, int(h * 0.04), cx + aw // 2 + 22, horizon), fill=(96, 74, 48, 115))
        # Subtle perspective checkered marble floor.
        for row in range(8):
            y0 = horizon + int(((row / 8.0) ** 1.45) * (h - horizon))
            y1 = horizon + int((((row + 1) / 8.0) ** 1.45) * (h - horizon))
            for col in range(-5, 6):
                t0 = 0.25 + 0.75 * (row / 8.0)
                t1 = 0.25 + 0.75 * ((row + 1) / 8.0)
                x0l = int(w * 0.5 + col * w * 0.14 * t0)
                x0r = int(w * 0.5 + (col + 1) * w * 0.14 * t0)
                x1r = int(w * 0.5 + (col + 1) * w * 0.14 * t1)
                x1l = int(w * 0.5 + col * w * 0.14 * t1)
                shade = (218, 200, 172, 65) if (row + col) % 2 == 0 else (38, 28, 22, 120)
                draw.polygon([(x0l, y0), (x0r, y0), (x1r, y1), (x1l, y1)], fill=shade)
        # Chandelier bokeh orbs.
        img = img.filter(ImageFilter.GaussianBlur(radius=3.2))
        lights = [
            (0.50, 0.13, 0.095, (255, 224, 152, 130)),
            (0.43, 0.16, 0.042, (255, 212, 132, 110)),
            (0.57, 0.16, 0.042, (255, 212, 132, 110)),
            (0.18, 0.28, 0.036, (255, 205, 120, 82)),
            (0.82, 0.28, 0.036, (255, 205, 120, 82)),
            (0.32, 0.21, 0.024, (255, 232, 178, 70)),
            (0.68, 0.21, 0.024, (255, 232, 178, 70)),
        ]
        img = _draw_bokeh_lights(img, lights)

    elif preset_id == "beach-sunset-resort":
        bg = _linear_gradient(
            w, h,
            [
                (0.00, (54, 72, 108)),
                (0.28, (148, 102, 106)),
                (0.50, (236, 158, 104)),
                (0.58, (248, 202, 138)),
                (0.59, (68, 104, 132)),
                (0.70, (48, 86, 116)),
                (0.73, (214, 198, 178)),
                (1.00, (148, 130, 110)),
            ],
        )
        _add_radial_glow(bg, w * 0.56, h * 0.52, w * 0.36, h * 0.16, (255, 218, 150), 0.55)
        img = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(img, "RGBA")
        # Infinity pool water sheen + golden reflections.
        pool_y = int(h * 0.61)
        draw.rectangle((0, pool_y, w, int(h * 0.72)), fill=(52, 108, 136, 145))
        for i in range(18):
            ry = pool_y + int((i / 18.0) * (h * 0.10))
            rw = int(w * (0.14 + 0.02 * (i % 5)))
            cx = int(w * 0.56 + math.sin(i * 1.4) * 28)
            draw.line((cx - rw // 2, ry, cx + rw // 2, ry), fill=(255, 216, 154, 110 - i * 4), width=2)
        # Limestone resort side arches framing the shot.
        draw.rectangle((0, 0, int(w * 0.11), h), fill=(224, 210, 192, 155))
        draw.rectangle((int(w * 0.89), 0, w, h), fill=(224, 210, 192, 155))
        draw.arc((int(w * 0.05), int(h * -0.05), int(w * 0.95), int(h * 0.36)), 180, 360, fill=(238, 224, 206, 115), width=26)
        img = img.filter(ImageFilter.GaussianBlur(radius=3.5))
        img = _draw_bokeh_lights(
            img,
            [
                (0.56, 0.52, 0.085, (255, 234, 186, 125)),
                (0.45, 0.65, 0.028, (255, 216, 162, 62)),
                (0.66, 0.66, 0.024, (255, 216, 162, 60)),
            ],
        )

    elif preset_id == "parisian-terrace":
        bg = _linear_gradient(
            w, h,
            [
                (0.00, (186, 194, 204)),
                (0.42, (224, 220, 212)),
                (0.68, (214, 206, 194)),
                (0.74, (192, 182, 166)),
                (1.00, (132, 122, 108)),
            ],
        )
        _add_radial_glow(bg, w * 0.72, h * 0.24, w * 0.45, h * 0.34, (255, 248, 236), 0.36)
        img = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(img, "RGBA")
        # Haussmann pale limestone facade windows in background.
        for bx in (0.10, 0.34, 0.66, 0.88):
            cx = int(w * bx)
            draw.rectangle((cx - 52, int(h * 0.14), cx + 52, int(h * 0.58)), fill=(166, 164, 158, 95), outline=(242, 238, 230, 120), width=4)
            draw.line((cx, int(h * 0.14), cx, int(h * 0.58)), fill=(232, 226, 218, 110), width=3)
        # Soft iconic spire silhouette off-center in the misty skyline.
        sx = int(w * 0.76)
        draw.polygon(
            [(sx - 34, int(h * 0.62)), (sx - 4, int(h * 0.16)), (sx + 4, int(h * 0.16)), (sx + 34, int(h * 0.62))],
            fill=(146, 146, 148, 52),
        )
        # Wrought-iron Parisian balcony balustrade.
        rail_top = int(h * 0.58)
        rail_bot = int(h * 0.74)
        draw.rectangle((0, rail_top - 8, w, rail_top + 4), fill=(36, 36, 38, 185))
        draw.rectangle((0, rail_bot, w, rail_bot + 16), fill=(214, 206, 192, 215))
        for x in range(18, w, 46):
            draw.line((x, rail_top, x, rail_bot), fill=(34, 34, 36, 145), width=4)
            draw.ellipse((x + 11, (rail_top + rail_bot) // 2 - 14, x + 35, (rail_top + rail_bot) // 2 + 14), outline=(38, 38, 40, 115), width=3)
        img = img.filter(ImageFilter.GaussianBlur(radius=2.8))

    elif preset_id == "milanese-atelier":
        bg = _linear_gradient(
            w, h,
            [
                (0.00, (236, 230, 220)),
                (0.50, (224, 216, 204)),
                (0.72, (206, 196, 182)),
                (0.74, (192, 182, 168)),
                (1.00, (164, 152, 138)),
            ],
        )
        _add_radial_glow(bg, w * 0.50, h * 0.14, w * 0.52, h * 0.42, (255, 250, 240), 0.35)
        img = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(img, "RGBA")
        # Sculptural travertine architectural arch niche framing the garment.
        draw.rounded_rectangle(
            (int(w * 0.18), int(h * 0.08), int(w * 0.82), int(h * 0.74)),
            radius=int(w * 0.32),
            fill=(206, 196, 182, 140),
        )
        draw.rounded_rectangle(
            (int(w * 0.22), int(h * 0.11), int(w * 0.78), int(h * 0.74)),
            radius=int(w * 0.28),
            fill=(242, 237, 229, 185),
        )
        # Subtle skylight diagonal shadow for gallery realism.
        draw.polygon(
            [(0, int(h * 0.74)), (w, int(h * 0.74)), (w, int(h * 0.88)), (int(w * 0.2), h)],
            fill=(152, 140, 126, 48),
        )
        draw.line((0, int(h * 0.74), w, int(h * 0.74)), fill=(162, 150, 136, 90), width=2)
        img = img.filter(ImageFilter.GaussianBlur(radius=2.0))

    else:  # alpine-penthouse
        bg = _linear_gradient(
            w, h,
            [
                (0.00, (18, 29, 44)),
                (0.36, (42, 62, 86)),
                (0.58, (96, 118, 140)),
                (0.68, (54, 48, 46)),
                (0.74, (44, 34, 28)),
                (1.00, (22, 18, 16)),
            ],
        )
        _add_radial_glow(bg, w * 0.52, h * 0.42, w * 0.44, h * 0.24, (148, 178, 210), 0.28)
        _add_radial_glow(bg, w * 0.16, h * 0.66, w * 0.24, h * 0.16, (238, 146, 72), 0.34)
        img = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(img, "RGBA")
        # Snow-covered alpine peaks outside panoramic glass.
        peaks = [
            [(0, int(h * 0.62)), (int(w * 0.18), int(h * 0.34)), (int(w * 0.38), int(h * 0.62))],
            [(int(w * 0.24), int(h * 0.64)), (int(w * 0.52), int(h * 0.26)), (int(w * 0.78), int(h * 0.64))],
            [(int(w * 0.62), int(h * 0.62)), (int(w * 0.84), int(h * 0.32)), (w, int(h * 0.62))],
        ]
        for p in peaks:
            draw.polygon(p, fill=(208, 220, 232, 88))
        # Brushed-brass window mullions.
        for mx in (0.14, 0.86):
            draw.rectangle((int(w * mx) - 6, 0, int(w * mx) + 6, int(h * 0.73)), fill=(28, 24, 22, 220))
        draw.rectangle((0, int(h * 0.72), w, int(h * 0.74)), fill=(168, 136, 92, 140))
        # Smoked oak side paneling.
        draw.rectangle((0, 0, int(w * 0.10), h), fill=(38, 28, 22, 195))
        draw.rectangle((int(w * 0.90), 0, w, h), fill=(38, 28, 22, 195))
        img = img.filter(ImageFilter.GaussianBlur(radius=2.8))
        img = _draw_bokeh_lights(
            img,
            [
                (0.16, 0.65, 0.055, (255, 168, 86, 95)),
                (0.84, 0.18, 0.035, (220, 232, 245, 55)),
            ],
        )

    # Fine photographic film grain for tactile luxury look (subtle, zero garment impact).
    arr = np.asarray(img, dtype=np.float32)
    noise = rng.normal(0.0, 2.2, size=(h, w, 1)).astype(np.float32)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _draw_editorial_figure(
    scene: Image.Image,
    garment_bbox: tuple[int, int, int, int],
    presentation: ModelPresentation,
    dark_bg: bool,
) -> Image.Image:
    """Place a refined editorial model silhouette / couture form behind the garment.

    Intentionally understated and anatomically proportioned so the seller's exact
    garment commands 100% visual focus without hallucinating competing details.
    """
    w, h = scene.size
    gx1, gy1, gx2, gy2 = garment_bbox
    gcx = (gx1 + gx2) // 2
    gw = max(80, gx2 - gx1)
    gh = max(100, gy2 - gy1)

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    if presentation == "studio_form":
        linen = (222, 214, 200, 235) if dark_bg else (210, 200, 186, 230)
        stand = (146, 120, 78, 240)
        # Neck cap & finial.
        neck_w = max(24, int(gw * 0.17))
        draw.rounded_rectangle(
            (gcx - neck_w // 2, gy1 - int(gh * 0.09), gcx + neck_w // 2, gy1 + int(gh * 0.06)),
            radius=neck_w // 3,
            fill=linen,
        )
        draw.ellipse((gcx - 10, gy1 - int(gh * 0.125), gcx + 10, gy1 - int(gh * 0.08)), fill=stand)
        # Brushed brass pedestal pole & tripod base.
        pole_top = gy2 - int(gh * 0.08)
        pole_bot = min(h - 46, gy2 + int(h * 0.16))
        draw.rectangle((gcx - 5, pole_top, gcx + 5, pole_bot), fill=stand)
        draw.ellipse((gcx - int(gw * 0.22), pole_bot - 10, gcx + int(gw * 0.22), pole_bot + 16), fill=(116, 94, 58, 225))
    else:
        # Poised editorial human figure silhouette beneath/around garment.
        skin = (198, 160, 132, 245) if presentation == "editorial_female" else (182, 146, 120, 245)
        skin_shade = (166, 128, 102, 245)
        hair = (42, 32, 28, 248)
        head_r = max(30, int(gw * 0.13))
        neck_w = max(24, int(head_r * 0.72))
        head_cy = max(head_r + 22, gy1 - int(head_r * 1.48))

        # Torso backing fill (so open necklines/armholes show natural skin tone, never floating gaps).
        shoulder_y = gy1 + int(gh * 0.04)
        draw.polygon(
            [
                (gcx - int(gw * 0.30), shoulder_y),
                (gcx + int(gw * 0.30), shoulder_y),
                (gcx + int(gw * 0.24), gy1 + int(gh * 0.44)),
                (gcx - int(gw * 0.24), gy1 + int(gh * 0.44)),
            ],
            fill=skin_shade,
        )

        # Back hair silhouette (drawn strictly behind neck & head so chin/neck stays clean)
        if presentation == "editorial_female":
            draw.ellipse(
                (gcx - int(head_r * 1.12), head_cy - int(head_r * 1.12), gcx + int(head_r * 1.12), head_cy + int(head_r * 1.25)),
                fill=hair,
            )
            # Soft shoulder-fall hair panels framing neck sides without covering the chin
            draw.rounded_rectangle(
                (gcx - int(head_r * 1.12), head_cy + int(head_r * 0.15), gcx - int(head_r * 0.56), head_cy + int(head_r * 1.55)),
                radius=int(head_r * 0.28),
                fill=hair,
            )
            draw.rounded_rectangle(
                (gcx + int(head_r * 0.56), head_cy + int(head_r * 0.15), gcx + int(head_r * 1.12), head_cy + int(head_r * 1.55)),
                radius=int(head_r * 0.28),
                fill=hair,
            )
        else:
            draw.ellipse(
                (gcx - int(head_r * 0.96), head_cy - int(head_r * 1.18), gcx + int(head_r * 0.96), head_cy + int(head_r * 0.30)),
                fill=hair,
            )
        # Neck drawn over back hair so jawline & collarbone stay crisp
        draw.rectangle(
            (gcx - neck_w // 2, head_cy + int(head_r * 0.55), gcx + neck_w // 2, gy1 + int(gh * 0.12)),
            fill=skin_shade,
        )
        # Head oval (subtle minimalist editorial look, zero uncanny facial distortion)
        draw.ellipse(
            (gcx - int(head_r * 0.78), head_cy - int(head_r * 0.96), gcx + int(head_r * 0.78), head_cy + int(head_r * 0.98)),
            fill=skin,
        )

        # Connected, softly tapered arms angled naturally away from the torso.
        # Wide dresses/gowns keep arms nestled cleanly beside the bodice (never floating outside skirt).
        arm_w = max(16, int(gw * 0.068))
        sh_x_off = int(gw * 0.25)
        arm_top_y = gy1 + int(gh * 0.065)
        elbow_y = gy1 + int(gh * 0.34)
        wrist_y = gy1 + int(gh * 0.56)
        for sign in (-1, 1):
            sh_x = gcx + sign * sh_x_off
            el_x = gcx + sign * int(gw * 0.31)
            wr_x = gcx + sign * int(gw * 0.335)
            draw.line((sh_x, arm_top_y, el_x, elbow_y), fill=skin_shade, width=arm_w)
            draw.line((el_x, elbow_y, wr_x, wrist_y), fill=skin, width=max(12, int(arm_w * 0.84)))
            draw.ellipse((el_x - arm_w // 2, elbow_y - arm_w // 2, el_x + arm_w // 2, elbow_y + arm_w // 2), fill=skin_shade)
            draw.ellipse((wr_x - int(arm_w * 0.42), wrist_y - int(arm_w * 0.42), wr_x + int(arm_w * 0.42), wrist_y + int(arm_w * 0.52)), fill=skin)

        # Tapered legs beneath hem extending cleanly toward floor horizon.
        leg_top = gy2 - int(gh * 0.06)
        leg_bot = min(h - 28, gy2 + int(h * 0.16))
        top_w = max(22, int(gw * 0.115))
        ankle_w = max(15, int(top_w * 0.64))
        gap = max(10, int(gw * 0.042))
        if leg_bot > leg_top + 12:
            for sign in (-1, 1):
                ix_top = gcx + sign * gap
                ox_top = gcx + sign * (gap + top_w)
                ix_bot = gcx + sign * (gap + 4)
                ox_bot = gcx + sign * (gap + 4 + ankle_w)
                draw.polygon([(ix_top, leg_top), (ox_top, leg_top), (ox_bot, leg_bot), (ix_bot, leg_bot)], fill=skin_shade)
                fx = (ix_bot + ox_bot) // 2
                draw.ellipse((fx - ankle_w // 2 - 4, leg_bot - 8, fx + ankle_w // 2 + 4, leg_bot + 12), fill=(36, 30, 28, 232))

    return Image.alpha_composite(scene.convert("RGBA"), overlay).convert("RGB")


def _composite_pixel_locked_garment(
    scene: Image.Image,
    garment_rgba: Image.Image,
    preset_id: str,
    presentation: ModelPresentation,
    conditioning_strength: float,
    seed: int = 0,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Composite the EXACT segmented garment onto the luxury scene + figure.

    Zero pattern/color drift inside the core mask! Only a subtle soft ambient
    ground/contact shadow behind the garment and micro-lighting halo on outer edges.
    """
    w, h = scene.size
    gw_raw, gh_raw = garment_rgba.size
    aspect = float(gw_raw) / float(max(gh_raw, 1))

    # Scale garment gracefully for editorial three-quarter framing.
    max_h = int(h * 0.60)
    max_w = int(w * 0.62)
    target_h = max_h
    target_w = int(round(target_h * aspect))
    if target_w > max_w:
        target_w = max_w
        target_h = int(round(target_w / max(aspect, 0.01)))

    garment_fit = garment_rgba.resize((target_w, target_h), Image.Resampling.LANCZOS)
    x = (w - target_w) // 2
    y = int(h * 0.22) + (max_h - target_h) // 2
    # Slight deterministic micro-shift on retries so regeneration feels responsive.
    if seed > 0:
        x = max(20, min(w - target_w - 20, x + ((seed % 3) - 1) * 6))
    bbox = (x, y, x + target_w, y + target_h)

    dark_bg = preset_id in ("palace-ballroom", "alpine-penthouse")
    canvas = _draw_editorial_figure(scene, bbox, presentation, dark_bg=dark_bg)

    # Soft floor contact shadow anchoring the model naturally in the scene.
    floor_shadow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fdraw = ImageDraw.Draw(floor_shadow)
    shadow_y = min(h - 30, bbox[3] + int(h * 0.14))
    fdraw.ellipse(
        (x + int(target_w * 0.08), shadow_y - 16, x + int(target_w * 0.92), shadow_y + 22),
        fill=(14, 10, 8, 95 if dark_bg else 65),
    )
    floor_shadow = floor_shadow.filter(ImageFilter.GaussianBlur(radius=22))
    canvas = Image.alpha_composite(canvas.convert("RGBA"), floor_shadow)

    # Garment silhouette drop shadow (behind garment only) for 3D depth separation.
    alpha_mask = garment_fit.getchannel("A")
    drop = Image.new("RGBA", (target_w + 48, target_h + 48), (0, 0, 0, 0))
    drop_alpha = alpha_mask.point(lambda a: int(a * 0.34))
    shadow_fill = Image.new("RGBA", (target_w, target_h), (12, 8, 6, 255))
    shadow_fill.putalpha(drop_alpha)
    drop.paste(shadow_fill, (28, 32), shadow_fill)
    drop = drop.filter(ImageFilter.GaussianBlur(radius=14))
    canvas.alpha_composite(drop, dest=(max(0, x - 24), max(0, y - 24)))

    # Optional subtle ambient warmth blend when conditioning_strength < 1.0.
    # At 1.0 (Ultra-Strict Lock), 0% tint is applied — 100% original garment pixels.
    tint_strength = max(0.0, (1.0 - conditioning_strength) * 0.18)
    if tint_strength > 0.005:
        tint_colors: dict[str, tuple[int, int, int]] = {
            "palace-ballroom": (244, 210, 148),
            "beach-sunset-resort": (252, 204, 162),
            "parisian-terrace": (232, 234, 238),
            "milanese-atelier": (244, 240, 234),
            "alpine-penthouse": (182, 204, 228),
        }
        tc = np.array(tint_colors.get(preset_id, (240, 240, 240)), dtype=np.float32)
        g_arr = np.asarray(garment_fit, dtype=np.float32)
        rgb = g_arr[:, :, :3]
        blended = rgb * (1.0 - tint_strength) + (rgb * (tc / 255.0)) * tint_strength
        g_arr[:, :, :3] = np.clip(blended, 0, 255)
        garment_final = Image.fromarray(g_arr.astype(np.uint8), mode="RGBA")
    else:
        garment_final = garment_fit

    # Composite exact segmented garment over figure & backdrop.
    canvas.alpha_composite(garment_final, dest=(x, y))
    return canvas.convert("RGB"), bbox


# ---------------------------------------------------------------------------
# Live AI Provider Adapters (Gemini API & Replicate SD + ControlNet)
# ---------------------------------------------------------------------------

def _pil_to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _rgba_on_white(img: Image.Image) -> Image.Image:
    """Flatten an RGBA cutout onto pure neutral white (ideal for VTON / Gemini inputs)."""
    rgba = img.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, rgba).convert("RGB")


def _infer_vton_category(garment_rgba: Image.Image, configured: str) -> str:
    """Infer virtual try-on garment category (`upper_body`, `lower_body`, `dresses`)."""
    if configured in ("upper_body", "lower_body", "dresses"):
        return configured
    w, h = garment_rgba.size
    ratio = float(h) / float(max(w, 1))
    # Full-length robes, coats, abayas, jellabas, and evening gowns are taller than wide.
    if ratio >= 1.05:
        return "dresses"
    return "upper_body"


def _try_gemini_generate(
    segmentation: SegmentationResult,
    prompt: str,
    extra_views: list[Image.Image],
    settings: Settings,
    seed: int = 0,
) -> tuple[Image.Image | None, list[str]]:
    """Call Google Gemini image generation API when `GEMINI_API_KEY` is configured.

    Sends:
    - Strict gender-locked, wrinkle-correcting, detail-preserving prompt
    - Clean segmented garment flattened on pure white (no carpet/floor leakage!)
    - Background-free Sobel structural edge map
    - High-resolution detail crops (hood/neckline, sleeve cuffs, hem border)
    - Any seller-provided back / detail photos
    """
    if not settings.gemini_api_key:
        return None, [
            "GEMINI_API_KEY is not configured; using Local Preview compositor (not a real AI model)."
        ]

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.gemini_image_model}:generateContent"
    )
    clean_garment_rgb = _rgba_on_white(segmentation.garment_rgba)
    parts: list[dict[str, object]] = [
        {"text": prompt},
        {"text": "REFERENCE 1 — Clean segmented front garment (exact product to preserve verbatim):"},
        {
            "inline_data": {
                "mime_type": "image/png",
                "data": _pil_to_b64_png(clean_garment_rgb),
            }
        },
        {"text": "REFERENCE 2 — Structural edge map (seams, zippers, hood, cuffs, borders):"},
        {
            "inline_data": {
                "mime_type": "image/png",
                "data": _pil_to_b64_png(segmentation.edge_map_image),
            }
        },
    ]

    # Attach close-up detail crops so sleeve-edge embroidery, zippers, and borders are preserved.
    crop_labels = {
        "neckline_hood": "DETAIL CROP — Hood / neckline / upper closure (preserve exact shape & zipper/buttons):",
        "left_sleeve_cuff": "DETAIL CROP — Left sleeve edge / cuff (DO NOT omit any embroidery or decorative trim):",
        "right_sleeve_cuff": "DETAIL CROP — Right sleeve edge / cuff (DO NOT omit any embroidery or decorative trim):",
        "hem_border": "DETAIL CROP — Hemline / bottom border (preserve exact finish & length):",
    }
    for key in ("neckline_hood", "left_sleeve_cuff", "right_sleeve_cuff", "hem_border"):
        crop_img = segmentation.detail_crops.get(key)
        if crop_img is not None:
            parts.append({"text": crop_labels[key]})
            parts.append(
                {
                    "inline_data": {
                        "mime_type": "image/png",
                        "data": _pil_to_b64_png(_rgba_on_white(crop_img)),
                    }
                }
            )

    for idx, extra in enumerate(extra_views[:2], start=1):
        parts.append({"text": f"ADDITIONAL SELLER ANGLE {idx}:"})
        parts.append(
            {
                "inline_data": {
                    "mime_type": "image/png",
                    "data": _pil_to_b64_png(extra.convert("RGB")),
                }
            }
        )

    gen_cfg: dict[str, object] = {"responseModalities": ["TEXT", "IMAGE"]}
    if seed > 0:
        gen_cfg["temperature"] = min(1.0, 0.4 + (seed % 4) * 0.1)

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": gen_cfg,
    }
    try:
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(
                url,
                headers={"x-goog-api-key": settings.gemini_api_key},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        for candidate in data.get("candidates", []):
            for part in candidate.get("content", {}).get("parts", []):
                inline = part.get("inlineData") or part.get("inline_data")
                if inline and inline.get("data"):
                    raw = base64.b64decode(inline["data"])
                    return Image.open(io.BytesIO(raw)).convert("RGB"), []
        return None, ["Gemini response contained no image bytes; fell back to Local Preview."]
    except Exception as exc:
        return None, [
            f"Gemini API call failed ({type(exc).__name__}: {exc}); fell back to Local Preview."
        ]


def _try_replicate_vton_generate(
    segmentation: SegmentationResult,
    prompt: str,
    model_gender: str | None,
    settings: Settings,
    seed: int = 0,
) -> tuple[Image.Image | None, list[str]]:
    """Call a dedicated cloud Virtual Try-On model (e.g. IDM-VTON / CatVTON) on Replicate.

    Requires:
    - REPLICATE_API_TOKEN
    - REPLICATE_VTON_VERSION (e.g. cuuupid/idm-vton version hash)
    - VTON_MALE_MODEL_URL / VTON_FEMALE_MODEL_URL matching the user's selected gender
    """
    if not settings.replicate_api_token or not settings.replicate_vton_version:
        return None, [
            "REPLICATE_API_TOKEN or REPLICATE_VTON_VERSION is missing; "
            "using Local Preview compositor (not a real AI model)."
        ]

    if model_gender == "male":
        human_url = settings.vton_male_model_url
    elif model_gender == "female":
        human_url = settings.vton_female_model_url
    else:
        return None, ["Explicit male/female model gender is required for Virtual Try-On."]

    if not human_url:
        return None, [
            f"VTON_{model_gender.upper()}_MODEL_URL is not configured in .env. "
            "Provide a clean full-body studio model photo URL matching the selected gender "
            "so IDM-VTON / CatVTON never overrides your gender choice."
        ]

    category = _infer_vton_category(segmentation.garment_rgba, settings.replicate_vton_category)
    clean_garment = _rgba_on_white(segmentation.garment_rgba)
    color_hint = ", ".join(c.hex for c in segmentation.dominant_colors[:3])
    garment_desc = (
        f"Exact uploaded garment (colors: {color_hint}), preserving hood, sleeves, "
        "sleeve-edge embroidery and decorative trims, zipper/buttons, pockets, seams, "
        "and proportions. Smooth accidental flat-lay wrinkles while keeping intentional "
        "pleats and decorative folds. " + prompt[:320]
    )

    payload = {
        "version": settings.replicate_vton_version,
        "input": {
            "garm_img": f"data:image/png;base64,{_pil_to_b64_png(clean_garment)}",
            "human_img": human_url,
            "garment_des": garment_desc,
            "category": category,
            "crop": False,
            "seed": 42 + seed,
            "steps": 30,
        },
    }
    headers = {
        "Authorization": f"Bearer {settings.replicate_api_token}",
        "Content-Type": "application/json",
        "Prefer": "wait=60",
    }
    try:
        with httpx.Client(timeout=150.0) as client:
            resp = client.post("https://api.replicate.com/v1/predictions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        out = data.get("output")
        out_url = out[0] if isinstance(out, list) and out else (out if isinstance(out, str) else None)
        if not out_url:
            return None, ["Replicate VTON returned no image URL; fell back to Local Preview."]
        with httpx.Client(timeout=60.0) as client:
            img_resp = client.get(out_url)
            img_resp.raise_for_status()
            return Image.open(io.BytesIO(img_resp.content)).convert("RGB"), []
    except Exception as exc:
        return None, [
            f"Replicate VTON call failed ({type(exc).__name__}); fell back to Local Preview."
        ]


def _try_replicate_controlnet_generate(
    segmentation: SegmentationResult,
    prompt: str,
    negative_prompt: str,
    conditioning_strength: float,
    settings: Settings,
) -> tuple[Image.Image | None, list[str]]:
    """Call a Replicate ControlNet/virtual try-on endpoint when configured."""
    if not settings.replicate_api_token or not settings.replicate_controlnet_version:
        return None, [
            "REPLICATE_API_TOKEN or REPLICATE_CONTROLNET_VERSION is missing; "
            "using Local Preview compositor (not a real AI model)."
        ]

    payload = {
        "version": settings.replicate_controlnet_version,
        "input": {
            "image": f"data:image/png;base64,{_pil_to_b64_png(_rgba_on_white(segmentation.garment_rgba))}",
            "control_image": f"data:image/png;base64,{_pil_to_b64_png(segmentation.edge_map_image)}",
            "mask": f"data:image/png;base64,{_pil_to_b64_png(segmentation.mask_image)}",
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "controlnet_conditioning_scale": round(conditioning_strength, 2),
        },
    }
    headers = {
        "Authorization": f"Bearer {settings.replicate_api_token}",
        "Content-Type": "application/json",
        "Prefer": "wait=60",
    }
    try:
        with httpx.Client(timeout=120.0) as client:
            resp = client.post("https://api.replicate.com/v1/predictions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        out = data.get("output")
        out_url = out[0] if isinstance(out, list) and out else (out if isinstance(out, str) else None)
        if not out_url:
            return None, ["Replicate prediction returned no image URL; fell back to Local Fidelity Preview."]
        with httpx.Client(timeout=60.0) as client:
            img_resp = client.get(out_url)
            img_resp.raise_for_status()
            return Image.open(io.BytesIO(img_resp.content)).convert("RGB"), []
    except Exception as exc:
        return None, [f"Replicate ControlNet call failed ({type(exc).__name__}); fell back to Local Fidelity Preview."]


def generate_variant(
    segmentation: SegmentationResult,
    preset: PresetScene,
    prompt: str,
    negative_prompt: str,
    model_presentation: ModelPresentation,
    conditioning_strength: float,
    settings: Settings,
    extra_views: list[Image.Image] | None = None,
    seed: int = 0,
    model_gender: str | None = None,
) -> GenerationOutput:
    """Generate a single luxury editorial variant while locking garment fidelity."""
    t0 = time.perf_counter()
    warnings: list[str] = []
    extra = extra_views or []

    if settings.ai_provider == "gemini":
        img, w_list = _try_gemini_generate(segmentation, prompt, extra, settings, seed=seed)
        warnings.extend(w_list)
        if img is not None:
            gw, gh = img.size
            # Live AI returns full generated composition; validate centered subject region.
            bbox = (int(gw * 0.20), int(gh * 0.16), int(gw * 0.80), int(gh * 0.86))
            warnings.append(
                "Live Gemini generation uses approximate garment crop bounds for SSIM scoring — "
                "please inspect the rendered output visually (especially sleeve edges & gender)."
            )
            ms = int((time.perf_counter() - t0) * 1000)
            return GenerationOutput(
                image=img,
                garment_bbox=bbox,
                provider_used="gemini",
                is_live_ai=True,
                generation_ms=ms,
                warnings=warnings,
            )

    elif settings.ai_provider == "replicate_vton":
        img, w_list = _try_replicate_vton_generate(
            segmentation, prompt, model_gender, settings, seed=seed
        )
        warnings.extend(w_list)
        if img is not None:
            gw, gh = img.size
            bbox = (int(gw * 0.20), int(gh * 0.16), int(gw * 0.80), int(gh * 0.86))
            warnings.append(
                "Live Virtual Try-On output generated — visually verify sleeve-edge embroidery, "
                "zippers/buttons, wrinkle removal, and exact garment color."
            )
            ms = int((time.perf_counter() - t0) * 1000)
            return GenerationOutput(
                image=img,
                garment_bbox=bbox,
                provider_used="replicate_vton",
                is_live_ai=True,
                generation_ms=ms,
                warnings=warnings,
            )

    elif settings.ai_provider == "replicate_controlnet":
        img, w_list = _try_replicate_controlnet_generate(
            segmentation, prompt, negative_prompt, conditioning_strength, settings
        )
        warnings.extend(w_list)
        if img is not None:
            gw, gh = img.size
            bbox = (int(gw * 0.20), int(gh * 0.16), int(gw * 0.80), int(gh * 0.86))
            ms = int((time.perf_counter() - t0) * 1000)
            return GenerationOutput(
                image=img,
                garment_bbox=bbox,
                provider_used="replicate_controlnet",
                is_live_ai=True,
                generation_ms=ms,
                warnings=warnings,
            )

    # Zero-API-key preview compositor (exact 2D pixel preservation, NOT photorealistic AI).
    warnings.append(
        "LOCAL PREVIEW MODE (no live AI API key configured): Output is a 2D pixel-locked "
        "garment composite over a synthesized backdrop — NOT a photorealistic AI human model "
        "or wrinkle-corrected 3D drape. Set AI_PROVIDER=gemini (+ GEMINI_API_KEY) or "
        "AI_PROVIDER=replicate_vton (+ REPLICATE_API_TOKEN & REPLICATE_VTON_VERSION) in .env "
        "to generate realistic male/female fashion models."
    )
    scene = _render_luxury_scene(preset.id, w=864, h=1080, seed=seed)
    composite, bbox = _composite_pixel_locked_garment(
        scene=scene,
        garment_rgba=segmentation.garment_rgba,
        preset_id=preset.id,
        presentation=model_presentation,
        conditioning_strength=conditioning_strength,
        seed=seed,
    )
    ms = int((time.perf_counter() - t0) * 1000)
    return GenerationOutput(
        image=composite,
        garment_bbox=bbox,
        provider_used="local_studio",
        is_live_ai=False,
        generation_ms=ms,
        warnings=warnings,
    )
