"""Built-in sample garment generators so users can test the full pipeline in one click."""

from __future__ import annotations

import io
import math

from PIL import Image, ImageDraw


def _render_emerald_gown() -> bytes:
    """Create a studio flat-lay illustration of an emerald silk gown with gold trim."""
    w, h = 720, 960
    img = Image.new("RGB", (w, h), (242, 239, 234))
    draw = ImageDraw.Draw(img)

    # Rich emerald A-line silhouette with deep V-neck, fitted waist, flowing skirt.
    emerald = (20, 94, 72)
    emerald_hi = (34, 122, 94)
    emerald_sh = (12, 62, 48)
    gold = (204, 168, 92)

    # Solid emerald core bodice behind panels so zero background triangle peeks through.
    draw.polygon([(256, 122), (464, 122), (474, 358), (246, 358)], fill=emerald)
    # Bodice left & right panels + clean V-neck cutout matching studio backdrop.
    draw.polygon([(275, 118), (332, 118), (360, 278), (305, 356), (248, 355), (255, 195)], fill=emerald)
    draw.polygon([(445, 118), (388, 118), (360, 278), (415, 356), (472, 355), (465, 195)], fill=emerald_hi)
    draw.polygon([(332, 118), (388, 118), (360, 278)], fill=(242, 239, 234))

    # Cap sleeves with scalloped gold trim.
    draw.polygon([(275, 118), (218, 152), (222, 224), (258, 212)], fill=emerald_sh)
    draw.polygon([(445, 118), (502, 152), (498, 224), (462, 212)], fill=emerald_hi)

    # Pleated flowing skirt.
    skirt = [
        (248, 355), (472, 355), (562, 835), (518, 868), (360, 882), (202, 868), (158, 835),
    ]
    draw.polygon(skirt, fill=emerald)

    # Realistic silk pleat depth lines.
    for i in range(-4, 5):
        tx = 360 + i * 24
        bx = 360 + i * 44
        col = emerald_hi if i % 2 == 0 else emerald_sh
        draw.polygon([(tx - 6, 392), (tx + 8, 392), (bx + 18, 868), (bx - 16, 868)], fill=col)

    # Metallic gold waistband belt + diamond clasp + embroidered hem border.
    draw.rounded_rectangle((246, 352, 474, 394), radius=6, fill=gold)
    draw.polygon([(360, 354), (382, 373), (360, 392), (338, 373)], fill=(238, 214, 146), outline=(146, 112, 52), width=2)

    # Neckline & hem gold embroidery pattern.
    draw.line([(332, 118), (360, 278), (388, 118)], fill=gold, width=6)
    for step in range(180, 540, 22):
        y_off = 838 + int(math.sin((step - 180) / 360.0 * math.pi) * 24)
        draw.polygon(
            [(step, y_off - 12), (step + 9, y_off), (step, y_off + 12), (step - 9, y_off)],
            fill=gold,
        )
    draw.line([(166, 822), (360, 862), (554, 822)], fill=gold, width=5)

    # Subtle fabric sheen highlight down center-right bodice.
    draw.ellipse((372, 165, 428, 330), fill=(48, 142, 110))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _render_tailored_blazer() -> bytes:
    """Create a studio flat-lay of a royal burgundy double-breasted tailored blazer."""
    w, h = 720, 840
    img = Image.new("RGB", (w, h), (238, 235, 228))
    draw = ImageDraw.Draw(img)

    burgundy = (118, 28, 42)
    burgundy_hi = (144, 38, 54)
    burgundy_sh = (82, 18, 30)
    brass = (212, 176, 104)
    lining = (224, 214, 198)

    # Sleeves with buttoned cuffs.
    draw.polygon([(205, 136), (112, 578), (186, 594), (242, 290)], fill=burgundy_sh)
    draw.polygon([(515, 136), (608, 578), (534, 594), (478, 290)], fill=burgundy_hi)

    # Main structured torso.
    torso = [(205, 136), (318, 102), (402, 102), (515, 136), (482, 686), (238, 686)]
    draw.polygon(torso, fill=burgundy)
    # Subtle side panel shading for tailoring seam visibility.
    draw.polygon([(205, 136), (262, 152), (268, 686), (238, 686)], fill=burgundy_sh)
    draw.polygon([(515, 136), (458, 152), (452, 686), (482, 686)], fill=burgundy_hi)

    # Inner V neckline satin peek.
    draw.polygon([(318, 102), (402, 102), (360, 342)], fill=lining)

    # Peak lapels.
    draw.polygon([(318, 102), (254, 176), (308, 224), (272, 246), (360, 368), (332, 168)], fill=burgundy_hi, outline=burgundy_sh, width=3)
    draw.polygon([(402, 102), (466, 176), (412, 224), (448, 246), (360, 368), (388, 168)], fill=burgundy_hi, outline=burgundy_sh, width=3)

    # Pinstripe tailoring texture across torso (tests high-frequency pattern fidelity!).
    for x in range(248, 474, 24):
        if 324 < x < 396:
            draw.line([(x, 355), (x, 684)], fill=(158, 62, 76), width=1)
        else:
            draw.line([(x, 165), (x, 684)], fill=(158, 62, 76), width=1)

    # Double-breasted antique brass buttons (exact count = 6 front + 6 cuff).
    for by in (402, 478, 554):
        draw.ellipse((306, by - 12, 330, by + 12), fill=brass, outline=(126, 94, 42), width=2)
        draw.ellipse((390, by - 12, 414, by + 12), fill=brass, outline=(126, 94, 42), width=2)

    for cy in (520, 544, 568):
        draw.ellipse((128, cy - 6, 140, cy + 6), fill=brass)
        draw.ellipse((580, cy - 6, 592, cy + 6), fill=brass)

    # Welted flap pockets & silk pocket square.
    draw.rectangle((256, 528, 326, 542), fill=burgundy_sh)
    draw.rectangle((394, 528, 464, 542), fill=burgundy_sh)
    draw.polygon([(416, 286), (452, 286), (442, 258), (424, 272)], fill=(246, 242, 232))

    # Cuff stitching accent.
    draw.line([(116, 566), (186, 582)], fill=brass, width=2)
    draw.line([(604, 566), (534, 582)], fill=brass, width=2)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


SAMPLE_GARMENTS: dict[str, dict[str, str]] = {
    "emerald-gown": {
        "name": "Emerald Silk Evening Gown",
        "filename": "sample_emerald_gown.png",
        "description": "Deep emerald pleated silk with metallic gold waist clasp and diamond hem embroidery.",
    },
    "burgundy-blazer": {
        "name": "Burgundy Pinstripe Blazer",
        "filename": "sample_burgundy_blazer.png",
        "description": "Double-breasted tailored burgundy blazer with fine pinstripes and 6 antique brass buttons.",
    },
}


def get_sample_garment_bytes(sample_id: str) -> tuple[bytes, str]:
    if sample_id == "emerald-gown":
        return _render_emerald_gown(), SAMPLE_GARMENTS[sample_id]["filename"]
    if sample_id == "burgundy-blazer":
        return _render_tailored_blazer(), SAMPLE_GARMENTS[sample_id]["filename"]
    raise KeyError(f"Unknown sample garment '{sample_id}'.")
