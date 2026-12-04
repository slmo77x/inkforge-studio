from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from PySide6.QtWidgets import QApplication

from discipline.config import AppConfig, QualityMode
from discipline.generators import GenerativePipeline
from discipline.rendering import CanvasCompositor, export_canvas_image
from discipline.ui import MainWindow

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def _discover_default_source(cwd: Path) -> Optional[Path]:
    """Locate a user-provided local image in ./input or CWD without hardcoding filenames."""
    search_dirs = [cwd / "input", cwd]
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        candidates = sorted(
            p for p in directory.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTS
        )
        if candidates:
            return candidates[0]
    return None


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="discipline",
        description="Project Discipline — Real-time progressive generative ink art engine.",
    )
    parser.add_argument(
        "source",
        nargs="?",
        default=None,
        help="Path to the source image to reconstruct.",
    )
    parser.add_argument(
        "--style",
        default=None,
        help="Optional path to a style reference image for tonal accent adaptation.",
    )
    parser.add_argument(
        "--quality",
        choices=[m.value for m in QualityMode],
        default=None,
        help="Rendering quality preset (FAST, NORMAL, DETAILED, ULTRA).",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=None,
        help="Drawing speed multiplier independent of quality (0.25 to 10.0).",
    )
    parser.add_argument(
        "--title",
        default=None,
        help="Top artwork title text (defaults to DISCIPLINE).",
    )
    parser.add_argument(
        "--no-autoplay",
        action="store_true",
        help="Keep canvas blank until Start is pressed.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Render all stages offscreen without displaying the desktop window.",
    )
    parser.add_argument(
        "--export",
        default=None,
        help="Output image path when running in --headless mode.",
    )
    return parser.parse_args(argv)


def run_headless(args: argparse.Namespace, config: AppConfig, source_path: Optional[Path]) -> int:
    if source_path is None or not source_path.exists():
        print("Error: --headless mode requires a valid source image path.", file=sys.stderr)
        return 2

    quality = QualityMode.from_string(args.quality) if args.quality else config.default_quality
    title = (args.title or config.title_text).strip().upper()
    out_path = Path(args.export) if args.export else (
        Path(config.default_output_dir) / f"{source_path.stem}_{quality.value.lower()}.png"
    )

    pipeline = GenerativePipeline(config)
    program, _ = pipeline.build_program(
        source_path=source_path,
        quality=quality,
        style_path=args.style,
        title_text=title,
        on_progress=lambda pct, msg: print(f"[{int(pct * 100):3d}%] {msg}"),
    )
    compositor = CanvasCompositor()
    compositor.load_program(program)
    compositor.render_all()
    saved = export_canvas_image(compositor.composite, out_path, dpi=config.export_dpi)
    print(f"Saved {saved} ({compositor.width}x{compositor.height}, {program.total_ops:,} drawing ops)")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    config = AppConfig.load(PROJECT_ROOT / "config" / "default_config.json")

    source_path: Optional[Path] = Path(args.source) if args.source else _discover_default_source(Path.cwd())

    app = QApplication(sys.argv[:1])
    app.setApplicationName("Project Discipline")

    if args.headless:
        return run_headless(args, config, source_path)

    quality = QualityMode.from_string(args.quality) if args.quality else config.default_quality
    window = MainWindow(
        config=config,
        initial_source=source_path,
        initial_style=args.style,
        initial_quality=quality,
        initial_speed=args.speed,
        initial_title=args.title,
        auto_start=config.auto_start_on_load and not args.no_autoplay,
    )
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
