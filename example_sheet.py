"""Minimal starter sheet demonstrating Handwriting Assistant on plain ruled paper.

Run after extracting your own handwriting into glyphs/, shapes/, and ligatures/:
    python3 example_sheet.py
    python3 export_pdfs.py
"""

import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from math_renderer import (
    GlyphBank, NotebookPage,
    Text, Row, Frac, Sqrt, Sub, Sup, Paren, Box, Underline, Space,
)
from diagrams import draw_hw_rectifier, plot_hw_r_waveforms  # , paste_hand_sketch


def build_example():
    bank = GlyphBank()
    page = NotebookPage(
        bank, width=1500, height=2000, line_step=70, top_margin_y=304,
        seed=1001, paper_style="plain",
    )

    # Replace with your own student header info
    page.draw(Text("Student Name", color="blue", word_gap=16.0), x=64, y=132, base_h=24.0, wobble_y=False)
    page.draw(Text("Code: 00000000", color="blue", word_gap=14.0), x=64, y=172, base_h=24.0, wobble_y=False)
    page.draw(Text("Section 1", color="blue", word_gap=14.0), x=1200, y=156, base_h=25.0, wobble_y=False)

    # Title + sample circuit schematic
    page.draw(Underline(Text("Sheet (1) : Example Page", color="red"), color="red", offset=7, width=2.3),
              x=72, y=306, base_h=37.0, max_right=1045)
    draw_hw_rectifier(page, 1110, 272, load="R", scr=False)

    # Sample equations
    page.draw(Text("Example (1) :-", color="red"), x=72, y=386, base_h=36.0, max_right=1080)
    page.draw(Row([
        Text("Given :- "),
        Sub(Text("V"), Text("rms")), Text(" = 120 V ,  R = 100 "), Text("Ω"),
    ]), x=108, y=456, base_h=33.0, max_right=1080)

    page.draw(Row([
        Sub(Text("V"), Text("m")), Text(" = 120"), Sqrt(Text("2")), Text(" = 169.7 V"),
    ]), x=108, y=540, base_h=34.0)

    page.draw(Row([
        Sub(Text("V"), Text("o")), Text(" = "),
        Frac(Sub(Text("V"), Text("m")), Text("π")),
        Text(" = "),
        Frac(Text("169.7"), Text("π")),
        Text(" = "),
        Box(Text("54.0 V"), color="blue"),
        Space(18),
        Text("#"),
    ]), x=108, y=640, base_h=34.0)

    # Sample freehand ("sketch") waveforms
    plot_hw_r_waveforms(page, 760)

    # Optional: blend a real photographed hand-drawn graph on white paper instead:
    # paste_hand_sketch(page, "my_sketch.jpg", x=160, y=780, target_w=1120, ink_mode="auto")

    out_dir = os.path.join(BASE_DIR, "output_pages")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "page_01.jpg")
    page.save(out_path, quality=91)
    print(f"Saved example page: {out_path}")


if __name__ == "__main__":
    build_example()
