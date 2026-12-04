# Project Discipline — Generative Ink Art Engine

A Python desktop application that progressively reconstructs a source image from a blank black canvas into a high-contrast computational ink and engraving illustration with a controlled monochromatic cyan, teal, turquoise, and deep-blue palette, topped by progressively constructed `DISCIPLINE` vector typography.

## Overview

Rather than applying an image filter or revealing a pre-rendered frame, the engine analyzes the source image across multiple scales and compiles it into an ordered sequence of vector strokes, Bezier curves, variable-width ink ribbons, contour-following engraving hatch lines, cross-hatching, stippling clusters, carved shadow masses, directional tonal brush strokes, and vector glyph paths. A multi-layer Qt compositor executes those instructions live in real time inside a responsive PySide6 desktop interface.

## Rendering Stages

Every drawing runs sequentially across eight stages:

1. **STAGE 1 — COMPOSITION AND CONSTRUCTION**: Proportions, golden-ratio axes, header framing reserves, facial landmarks, and structural tonal contours.
2. **STAGE 2 — PRIMARY INK OUTLINES**: Expressive, pressure-modulated variable-width black ink outlines extracted from Flow-Based Difference of Gaussians (FDoG) and strong structural gradients.
3. **STAGE 3 — INTRICATE LINE ART**: Region-specialized internal linework including fine facial details, curved hair curl streamlines, ornate armor filigree, sweeping fabric contours, multi-angle engraving cross-hatching, and importance-sampled stippling.
4. **STAGE 4 — BLACK SHADOW CONSTRUCTION**: Carved jet-black ink shadow masses preserving highlight islands via odd-even contours, blended into midtones with tangent-aligned shadow fringe strokes.
5. **STAGE 5 — COLOR LAYERING**: Multi-scale, edge-respecting curved brush ribbons mapped strictly to the monochromatic deep-blue, dark-teal, turquoise, and luminous cyan tonal ramp beneath the ink layers.
6. **STAGE 6 — FINAL DETAILING**: Specular highlight ridges, luminous curl rims, celestial filaments, armor brocade accents, and top-layer focal ink refinement.
7. **STAGE 7 — DISCIPLINE LETTERING**: Progressive vector construction of the uppercase `DISCIPLINE` title at the top of the canvas with metallic cyan-to-teal gradient engraving, chiseled bevel accents, and balanced negative space above the illustration.
8. **STAGE 8 — FINAL ARTWORK**: Peak catchlights, atmospheric edge vignette integration, and plate border polish.

## Quality Modes

Rendering quality and drawing speed are decoupled: quality controls canvas resolution, orientation-field refinement, contour precision, cross-hatching density, stipple count, and brush passes, while the speed slider scales wall-clock pacing across stages independently.

| Mode | Canvas Long Edge | Analysis Long Edge | Purpose |
| :--- | :---: | :---: | :--- |
| `FAST` | 1080 px | 600 px | Rapid preview and iteration |
| `NORMAL` | 1440 px | 780 px | Balanced detail and responsiveness |
| `DETAILED` | 1840 px | 960 px | High-detail poster rendering |
| `ULTRA` | 2300 px | 1200 px | Maximum line precision, texture density, and fidelity |

## Requirements

- Python 3.10 or newer
- Dependencies listed in `requirements.txt`: `numpy`, `scipy`, `opencv-python-headless`, `scikit-image`, `Pillow`, `PySide6`, `pytest`
- On Linux desktop environments running Qt 6 over X11, ensure XCB system libraries are installed (`libxcb-cursor0`, `libxcb-icccm4`, `libxcb-keysyms1`, `libxcb-shape0`).

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

### Launch Desktop Application

```bash
python main.py
```

Pass a source image (and optional style reference, quality preset, or speed) directly from the command line:

```bash
python main.py path/to/source.jpg --quality DETAILED --speed 1.0
python main.py path/to/source.jpg --style path/to/style.jpg --quality ULTRA
```

You can also drag and drop any PNG, JPEG, WEBP, BMP, or TIFF image directly onto the black canvas or choose one via **Select Source Image...**.

### Headless High-Resolution Export

```bash
python main.py path/to/source.jpg --headless --quality ULTRA --export output/discipline_ultra.png
```

### Desktop Controls and Shortcuts

- **Start / Pause / Resume**: Toolbar buttons or `Space`
- **Restart**: Resets canvas to pure black and redraws from Stage 1 (`R`)
- **Speed Slider**: `0.25x` to `10.0x` quality-independent playback pace
- **Quality Selector**: Switch live between `FAST`, `NORMAL`, `DETAILED`, and `ULTRA`
- **Zoom & Pan**: Mouse wheel zoom, click-and-drag pan, double-click or `0` to fit, `1` for 1:1 pixels, `+`/`-` zoom steps
- **Fullscreen**: `F11` (exit with `Esc`)
- **Open / Export**: `Ctrl+O` to load an image, `Ctrl+S` to export full-resolution 300 DPI artwork

## Project Structure

```text
.
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
├── config/
│   └── default_config.json
├── src/
│   └── discipline/
│       ├── config.py
│       ├── models.py
│       ├── palette.py
│       ├── analysis/
│       │   ├── image_analyzer.py
│       │   ├── orientation_field.py
│       │   ├── region_segmenter.py
│       │   └── style_analyzer.py
│       ├── generators/
│       │   ├── construction.py
│       │   ├── outlines.py
│       │   ├── line_art.py
│       │   ├── hatching.py
│       │   ├── stippling.py
│       │   ├── shadows.py
│       │   ├── color_layers.py
│       │   ├── detailing.py
│       │   ├── typography.py
│       │   ├── geometry.py
│       │   └── pipeline.py
│       ├── rendering/
│       │   ├── stroke_renderer.py
│       │   ├── canvas_compositor.py
│       │   └── exporter.py
│       └── ui/
│           ├── canvas_widget.py
│           ├── main_window.py
│           ├── theme.py
│           └── worker.py
├── tests/
│   ├── conftest.py
│   ├── test_analysis.py
│   ├── test_generators.py
│   ├── test_palette.py
│   ├── test_renderer_and_export.py
│   ├── test_typography.py
│   └── test_ui_controls.py
└── output/
```

## Running Tests

```bash
pytest -v
```
