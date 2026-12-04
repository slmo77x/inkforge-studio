from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QImage


def export_canvas_image(image: QImage, output_path: Path | str, dpi: int = 300) -> Path:
    """Save the rendered high-resolution artwork with embedded print DPI metadata."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    out_img = image.copy()
    dots_per_meter = int(round(dpi / 0.0254))
    out_img.setDotsPerMeterX(dots_per_meter)
    out_img.setDotsPerMeterY(dots_per_meter)

    suffix = target.suffix.lower()
    quality = 96 if suffix in (".jpg", ".jpeg", ".webp") else -1
    ok = out_img.save(str(target), quality=quality)
    if not ok:
        raise IOError(f"Failed to export rendered artwork to {target}")
    return target
