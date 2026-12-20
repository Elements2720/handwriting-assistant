# Handwriting Assistant

A Python rendering engine that turns math equations, circuit schematics, and waveforms into **realistic scanned handwritten notebook pages** using **your own real extracted ballpoint pen glyphs, connected words, drawn shapes, and hand-tremor profiles** — no AI image generation.

> **Privacy-first:** This public repository ships **only the clean rendering engine and blank capture template generator**. Bring your own handwriting by printing and filling the 5-page A4 template below.

---

## Features

- **5-page printable capture template** (`generate_capture_template.py`): Generates an A4 template PDF (527 labeled cells with fiducial corner bullseyes and 3-bit page IDs) to capture letters, digits, Greek/math symbols, tall delimiters (`√`, `∫`, brackets), lines, boxes, circuit symbols, connected words, and a freehand writing-calibration sample.
- **Automated idempotent extractor** (`extract_template.py`): Rectifies phone photos via perspective warp, snaps grid rows, calibrates per-page ink darkness, builds `glyphs/`, `shapes/`, `shapes/tremor_profile.json`, `ligatures/`, and `calibration_profile.json`, and saves visual QA overlays to `capture_template/qa/`.
- **Anti-repeat real ink compositing** (`math_renderer.py`): Multiply-blended RGBA glyphs, `deque` anti-repeat variant picking, case-exact `LigatureBank` connected words, and `ShapeBank` real lines/boxes/components with safe aspect and stroke-width guards.
- **Raw freehand ("sketch") waveforms & real sketch pasting** (`diagrams.py`):
  - Tilted x-axes and reference lines warped from your real drawn lines (`tilt_px`).
  - Asymmetric, roughly aligned stacked waveforms (`_SketchWave.fork()`), rounded hand-sketched arches, slanted return strokes, uneven square pulses, sagging RC discharge curves, and hand-flicked dashed guides.
  - **`paste_hand_sketch()`**: photograph any hand-drawn graph on white paper and Multiply-blend its ink straight onto your page.
- **Smooth `4×` supersampled strokes + real hand tremor**: Continuous single-pass polylines modulated by Gaussian-smoothed contiguous segments of your own extracted wrist tremor (zero beading or kinks).
- **Composable Math AST & compact PDF export**: Fractions, roots, integrals, subscripts/superscripts, auto-scaled parentheses/brackets, underlines, restrained final-answer boxes, and `1350 × 1800` @ 180 DPI PDF export (`export_pdfs.py`).

---

## Repository Structure

```text
handwriting-assistant/
├── assets/capture_v1/               # Drop your 5 filled A4 template photos here
├── capture_template/
│   └── template_manifest.json       # Exact cell metadata for the 5-page template (527 cells)
├── glyphs/                          # Populated by extract_template.py
├── shapes/                          # Populated by extract_template.py (+ tremor_profile.json)
├── ligatures/                       # Populated by extract_template.py
├── math_renderer.py                 # Stroke engine, LigatureBank, ShapeBank, GlyphBank, Math AST, NotebookPage
├── diagrams.py                      # Circuit schematics, freehand waveforms & paste_hand_sketch()
├── green_paper.py                   # Optional custom scanned-notebook paper generator
├── generate_capture_template.py     # Printable 5-page A4 capture template generator
├── extract_template.py              # Automated 5-page template extractor (--fresh, --input-dir)
├── export_pdfs.py                   # Per-sheet / combined / custom-range PDF exporter
├── example_sheet.py                 # Minimal 1-page starter script (plain ruled paper)
├── test_page_ac1.py                 # Standalone demo on plain ruled paper
├── requirements.txt                 # Python dependencies
├── AGENTS.md                        # Complete architecture & workflow guide for AI coding agents
└── README.md
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Capture Your Handwriting

```bash
python3 generate_capture_template.py
```

1. Print `capture_template/handwriting_capture_template.pdf` (5 A4 pages).
2. Fill the cells with a blue ballpoint pen.
3. Photograph each page flat with all 4 corner bullseyes clearly visible.
4. Put the 5 photos (`.jpg`/`.jpeg`/`.png`, any order) inside `assets/capture_v1/`.

### 3. Extract Glyphs, Shapes, Ligatures & Tremor

```bash
python3 extract_template.py --fresh --input-dir assets/capture_v1
```

Inspect the QA overlays and atlases inside `capture_template/qa/` (`qa_grid_overlay_p1..5.jpg`, `qa_glyphs_new.png`, `qa_shapes.png`, `qa_ligatures.png`).

### 4. Render & Export Your First Sheet

```bash
python3 example_sheet.py
python3 export_pdfs.py
```

Output page is written to `output_pages/page_01.jpg` and the PDF to `output_pdfs/Student Name - Sheet 1.pdf`.

To customize PDF names and page ranges, create a `student_config.json` in the repo root:

```json
{
  "default_student": "Your Name",
  "sheets": [
    ["Your Name - Sheet 1.pdf", 1, 5],
    ["Your Name - Sheet 2.pdf", 6, 10]
  ]
}
```

### Optional: Export Flags

```bash
python3 export_pdfs.py --combined
python3 export_pdfs.py --pages 1 2 --out "preview.pdf"
```

---

## Pasting a Photographed Hand-Drawn Graph

Prefer drawing a graph literally by hand on white paper? Snap a photo and blend only its ink onto any notebook page:

```python
from diagrams import paste_hand_sketch

paste_hand_sketch(page, "my_graph_photo.jpg", x=160, y=420, target_w=1150, ink_mode="auto")
```

Set `ink_mode="blue"` or `"red"` to match your ballpoint pen color, or `"auto"` to keep the original ink colors.

---

## Custom Notebook Paper

By default, `NotebookPage` uses clean procedural ruled paper (`paper_style="plain"`). To use your own scanned notebook template, place scans at `assets/notebook_header_src.jpg` and `assets/notebook_footer_src.jpg`, adjust the perspective crop corners in `green_paper.py`, and pass `paper_style="green"`.

---

## For AI Coding Assistants

Point your AI coding assistant directly to [`AGENTS.md`](AGENTS.md) — it documents the full setup sequence, Math AST API, `LigatureBank`/`ShapeBank` guards, optional `extract_overrides.json` / `student_config.json` schemas, and visual-quality invariants.
