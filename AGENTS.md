# AGENTS.md

Operating guide for AI coding agents working on **Handwriting Assistant**.

## 1. Purpose & Design Philosophy

This repository renders **realistic scanned handwritten math & engineering assignment sheets** from a user's **own real extracted handwriting** — no AI image generation.

- **Do NOT replace the rendering pipeline with AI image generation.** Generative models look overly uniform and artificial.
- Every character is composited from **real extracted ballpoint ink glyphs** (`glyphs/` + `glyphs/manifest.json`) using **Multiply blending**, `deque` anti-repeat variant picking, and subtle organic scale/rotation/shear/baseline jitter.
- Common math words, units, and labels are composited from **real connected word ligatures** (`ligatures/` + `ligatures/manifest.json`).
- Horizontal lines, tilted graph axes, dividers, answer boxes, fraction bars, `√` vinculum bars, and eligible circuit components are composited from **real extracted ink shapes** (`shapes/` + `shapes/manifest.json`), falling back to **4× supersampled continuous anti-aliased strokes** modulated by **smoothed real hand-tremor profiles** (`shapes/tremor_profile.json`) and measured natural writing metrics (`calibration_profile.json`).
- Graphs/waveforms are intentionally **raw hand-sketched ("freehand")** rather than mathematically clean plots, and photographed paper sketches can be blended directly via `paste_hand_sketch()`.

> [!NOTE]
> This public repository intentionally ships **without any pre-extracted handwriting data or personal notebook scans**. Before rendering pages, guide the user through the 5-page capture template workflow in Section 2.

## 2. First-Time Setup Workflow (Capture Your Handwriting)

1. **Install dependencies**: `pip install -r requirements.txt`.
2. **Generate the printable 5-page A4 capture template**:
   ```bash
   python3 generate_capture_template.py
   ```
   Outputs `capture_template/handwriting_capture_template.pdf` (527 cells with corner bullseyes, TL orientation dot, and 3-bit page IDs).
3. **Fill & photograph**: Have the user print all 5 pages, fill them in blue ballpoint pen, photograph each page flat (all 4 corner bullseyes visible), and save the 5 photos (`.jpg`/`.jpeg`/`.png`, any order) into `assets/capture_v1/` (or pass `--input-dir DIR`).
4. **Extract assets**:
   ```bash
   python3 extract_template.py --fresh --input-dir assets/capture_v1
   ```
   Generates `glyphs/`, `shapes/`, `shapes/tremor_profile.json`, `ligatures/`, `calibration_profile.json`, and QA overlays/atlases in `capture_template/qa/` (gitignored).
5. **Mandatory extraction QA**: Inspect `capture_template/qa/qa_grid_overlay_p1..5.jpg`, `qa_glyphs_new.png`, `qa_shapes.png`, and `qa_ligatures.png`. If any cell is smudged, crossed out, misspelled, or unusable, create an optional `extract_overrides.json` (see `load_overrides()` in `extract_template.py`) and re-run `python3 extract_template.py`.
6. **Configure student identity & paper**:
   - Create `student_config.json` (optional) to configure `default_student` and `sheets` for `export_pdfs.py`, or edit `export_pdfs.py` defaults.
   - Use `paper_style="plain"` (the default) OR provide your own notebook scans at `assets/notebook_header_src.jpg` and `assets/notebook_footer_src.jpg` and adjust crop corners in `green_paper.py`.
7. **Build, export & visually QA**: Run `python3 example_sheet.py && python3 export_pdfs.py` (or your custom sheet script), then inspect rendered pages and 1:1 close-up crops.

## 3. Repository Map

| Path | Role |
| --- | --- |
| `math_renderer.py` | Core rendering engine: `draw_smooth_polyline` (with smoothed `_TREMOR_PROFILE`), `draw_hand_stroke`, `draw_hand_box`, `recolor_ink_rgba`, `LigatureBank`, `ShapeBank` (with `tilt_px`), `GlyphBank`, Math AST, `NotebookPage` (defaults to `paper_style="plain"`), `apply_scan_finish`, `make_ruled_paper`. |
| `diagrams.py` | Hybrid real/procedural circuit schematics (`draw_hw_rectifier`, `draw_fw_bridge`, `draw_ac_source`, `draw_dc_source`, `draw_diode_h/v`, `draw_resistor_h/v`, `draw_inductor_h/v`), freehand waveform plotters (`_SketchWave`, `_draw_loose_zero`, `_sketch_arrow_tip`, `_sketch_square_wave`, `plot_hw_r_waveforms`, `plot_hw_rl_waveforms`, `plot_hw_rldc_waveform`, `plot_freewheel_waveforms`, `plot_rc_filter_waveform`), and `paste_hand_sketch()`. |
| `green_paper.py` | Optional notebook template builder (`1500×2000`, 22 ruled lines) using linear white-paper gain scaling (`_white_balance_band`). Requires user-supplied `assets/notebook_header_src.jpg` and `assets/notebook_footer_src.jpg`. |
| `generate_capture_template.py` | Generates the printable 5-page A4 capture template PDF and `capture_template/template_manifest.json`. |
| `extract_template.py` | Idempotent extractor for the 5 template photos (`--fresh`, `--input-dir DIR`). Reads optional `extract_overrides.json` when present. |
| `export_pdfs.py` | Resizes `output_pages/page_*.jpg` to `1350×1800` (`7.5 × 10.0 in @ 180 DPI`, JPEG quality `72`) and writes PDFs to `output_pdfs/`. Reads optional `student_config.json`. Supports `--combined` and `--pages START END --out NAME`. |
| `example_sheet.py` | Minimal 1-page starter script demonstrating equations, a circuit, and waveforms on plain ruled paper. |
| `test_page_ac1.py` | Standalone plain ruled paper demo (`output_pages/test_real_handwriting_p1.jpg`). |
| `capture_template/template_manifest.json` | Exact coordinates and metadata for all 527 capture cells. |
| `assets/capture_v1/` | Drop your 5 filled A4 template photos here (empty `.gitkeep` by default). |
| `glyphs/`, `shapes/`, `ligatures/` | Populated by `extract_template.py` (empty `.gitkeep` by default). |

## 4. Math AST API & Banks

Every node implements `measure(bank, base_h, rng)` and `render(canvas, bank, x, baseline_y, cache, rng)`:

- `Text(text, color="blue", scale=1.0, letter_gap=2.2, word_gap=18.0)` — `"blue"` or `"red"`; checks `LigatureBank` before per-char glyphs.
- `Row(items, gap=0.0)` — horizontal concatenation.
- `Frac(num, den, scale=0.80, color="blue", bar_pad=7.0)` — fraction with `ShapeBank.render_h_line` bar (fallback `draw_smooth_polyline`).
- `Sqrt(inner, color="blue")` — real `tall_√` (`force_aspect_x=1.0` + dynamic elbow cut) + `ShapeBank.render_h_line` vinculum.
- `Sub(base, sub)`, `Sup(base, sup)`, `SubSup(base, sub, sup)`.
- `Paren(inner, left="(", right=")", color="blue", pad=4.0)` — auto-scaled brackets/braces/parens (`tall_*` aspect clamped to `[0.85, 1.10]`).
- `Int(lower, upper, body, color="blue", scale=0.62)` — auto-scaled integral (`tall_∫` uses `force_aspect_x=1.0`) with limits.
- `Box(inner, color="blue", pad_x=13.0, pad_y=8.0, width=1.75)` — `ShapeBank.render_box` (dual guard, fallback `draw_hand_box`).
- `Underline(inner, color="red", offset=7.0, width=2.05)`.
- `Space(px)` — horizontal spacing scaled relative to `base_h / 42.0`.

Key helpers in `math_renderer.py`:
- `recolor_ink_rgba(rgba, color="blue", rng=None)` — shared across `GlyphBank`, `LigatureBank`, `ShapeBank`, and `paste_hand_sketch`.
- `GlyphBank` — auto-loads `glyphs/`, `ligatures/`, `shapes/`, and `calibration_profile.json`; anti-repeat `deque(maxlen=max(1, min(4, len(variants) - 1)))`.
- `LigatureBank` — exact-case `match_token` matching with ASCII alphanumeric word boundaries (`p=0.72`), plus `get_named(key, target_h, color, rng)` for standalone assets (`ar_name`, `ar_code`).
- `ShapeBank`:
  - `render_h_line(..., tilt_px=0.0)`: `sy` clamped to `[0.25, 1.10]`, crop/stretch up to `1.75×`, optional vertical shear (`tilt_px`).
  - `render_box(...)`: dual guard `0.78 <= sx/sy <= 1.30` and `1.15 <= max(sx, sy) * sw <= 2.50`.
  - `render_component(...)`: respects manifest `"usable"` flag.
- `_TREMOR_PROFILE` — loaded from `shapes/tremor_profile.json`, sampled via optional flip + contiguous sub-slice + 1D Gaussian smoothing (never circular `np.roll`).

### Optional `extract_overrides.json` Schema
If a user needs per-capture overrides after inspecting `capture_template/qa/`, place `extract_overrides.json` at the repo root (keys are all optional):
```json
{
  "preserve_v1": false,
  "skip_cells": [[1, 45]],
  "unusable_shapes": ["circ_dc"],
  "lig_match_token": {"sin": "Sin", "exp": null},
  "remap_circ_res_v_to_h": false,
  "rotate_horiz_to_vert_components": false,
  "remap_ar_sec_to_ar_name": false,
  "cell_overshoot_overrides": {"3:160": {"ov_r": 4}},
  "keep_largest_cc_cells": [[3, 64]],
  "crop_left_frac_by_key": {"4:circ_gnd": 0.62},
  "strip_bottom_px_cells": {"5:48": 26}
}
```

### Optional `student_config.json` Schema
```json
{
  "default_student": "Your Name",
  "sheets": [
    ["Your Name - Sheet 1.pdf", 1, 5],
    ["Your Name - Sheet 2.pdf", 6, 10]
  ]
}
```

## 5. Visual Quality & Engineering Invariants (Do Not Regress)

1. **Continuous `4×` supersampled strokes + smoothed tremor (`draw_smooth_polyline`)**: Never split strokes into short `cv2.line` segments with random integer widths, and never use circular `np.roll` on tremor arrays.
2. **Freehand waveforms (`diagrams.py`)**: Prefer `ShapeBank.render_h_line(..., tilt_px=...)` for horizontal axes & flat reference lines; use `_SketchWave.fork()` for roughly aligned stacked waveforms, rounded peaks (`powers ∈ [0.86, 1.10]`), independent `lobe_pts()`, `_draw_loose_zero()`, slanted return strokes at `β`, uneven square pulses, sagging RC discharge, and staggered hand-flicked dashed guides.
3. **Real sketch pasting (`paste_hand_sketch`)**: Call `paste_hand_sketch(page, photo_path, x, y, target_w=..., target_h=..., ink_mode="auto"|"blue"|"red")` to extract ink from photographed paper sketches and Multiply-blend directly onto the page.
4. **Selective circuit symbols**: `draw_ac_source` composites `circ_ac`; `draw_resistor_h/v` and `draw_inductor_h/v` composite lead-trimmed real symbols only when span `L >= 45.0 px`.
5. **Answer box restraint**: Only box final answers (`#`) and essential formula headers (`width=1.75`).
6. **White-paper balance**: If using `green_paper.py` with custom scanned notebook photos, keep `_white_balance_band` linear gain scaling (never `cv2.MORPH_CLOSE` division on colored banners).
7. **Relative paths only & mandatory visual QA**: Anchor all paths to `os.path.dirname(os.path.abspath(__file__))` and inspect rendered pages plus 1:1 close-up crops after any layout/stroke/extraction change.
8. **Missing-glyph check**: Before rendering new text/equations, check every character against `glyphs/manifest.json` plus built-in aliases (`*→×`, `–→-`, `≃→≈`, `“”→"`, `′→'`, `—`) so nothing silently renders blank.

## 6. Verification Commands

```bash
pip install -r requirements.txt
python3 generate_capture_template.py
python3 extract_template.py --fresh --input-dir assets/capture_v1
python3 example_sheet.py
python3 export_pdfs.py
python3 test_page_ac1.py

# Check for unsupported characters in a sheet script
python3 -c '
import json, re
m = set(json.load(open("glyphs/manifest.json", encoding="utf-8")).keys())
allowed = m | set(" *′–/≈≃μ“”\"—∞|%&")
src = open("example_sheet.py", encoding="utf-8").read()
missing = sorted({ch for s in re.findall(r"Text\(\"([^\"]*)\"", src) for ch in s if ch not in allowed})
print("Missing glyphs:", missing)
'
```
