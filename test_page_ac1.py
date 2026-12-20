import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from math_renderer import (
    GlyphBank, NotebookPage, draw_hand_stroke,
    Text, Row, Frac, Sqrt, Sub, Paren, Box, Underline, Space
)

OUT_IMG = os.path.join(BASE_DIR, "output_pages", "test_real_handwriting_p1.jpg")

def build_test_page():
    bank = GlyphBank()
    page = NotebookPage(bank, width=1654, height=2339, line_step=64, top_margin_y=128, seed=2026, paper_style="plain")
    print(f"Canvas: {page.width}x{page.height}, {len(page.line_ys)} ruled lines")

    L = 96
    # Title cleanly inside header space right above the top double rule
    page.draw(Underline(Text("AC Voltage Controller", color="red", scale=1.18), color="red", offset=8, width=2.6),
              x=455, y=106, base_h=40.0)

    # Example (1)
    page.draw(Text("Example (1) :-", color="red", scale=1.08), x=L, line_idx=1, base_h=38.0)

    page.draw(Row([
        Text("Given :- ", color="blue"),
        Sub(Text("P"), Text("m")), Text(" = 6 kW ,  N = 12 cycle ,  T = 20 cycle ,  f = 50 Hz"),
    ]), x=L + 22, line_idx=2, base_h=34.0)

    page.draw(Row([
        Text("Find : Heater Power (P) ,  Flicker frequency ("),
        Sub(Text("f"), Text("fl")),
        Text(")"),
    ]), x=L + 22, line_idx=3, base_h=34.0)

    # Step [1] Find "P"
    page.draw(Row([
        Box(Text("1", color="red"), color="red", pad_x=10, pad_y=4, width=2.2),
        Space(16),
        Text('Find "P" :-', color="red"),
    ]), x=L + 12, line_idx=4, base_h=36.0)

    page.draw(Box(Row([
        Text("P = "),
        Sub(Text("P"), Text("m")),
        Space(8),
        Paren(Frac(Text("N"), Text("T"), scale=0.84)),
    ]), color="blue", pad_x=18, pad_y=9), x=L + 160, y=page.line_y(6) - 4, base_h=36.0)

    page.draw(Row([
        Text("= 6 × "),
        Paren(Frac(Text("12"), Text("20"), scale=0.84)),
        Text(" = "),
        Box(Text("3.6 kW"), color="blue", pad_x=12, pad_y=6),
        Space(22),
        Text("#"),
    ]), x=L + 160, y=page.line_y(8) - 2, base_h=36.0)

    # Step [2] Find "f_fl"
    page.draw(Row([
        Box(Text("2", color="red"), color="red", pad_x=10, pad_y=4, width=2.2),
        Space(16),
        Text('Find "', color="red"),
        Sub(Text("f", color="red"), Text("fl", color="red")),
        Text('" :-', color="red"),
    ]), x=L + 12, line_idx=9, base_h=36.0)

    page.draw(Box(Row([
        Sub(Text("f"), Text("fl")),
        Text(" = "),
        Frac(Text("f"), Text("T"), scale=0.84),
    ]), color="blue", pad_x=18, pad_y=9), x=L + 160, y=page.line_y(11) - 4, base_h=36.0)

    page.draw(Row([
        Text("= "),
        Frac(Text("50"), Text("20"), scale=0.84),
        Text(" = "),
        Box(Text("2.5 Hz"), color="blue", pad_x=12, pad_y=6),
        Space(22),
        Text("#"),
    ]), x=L + 160, y=page.line_y(13) - 2, base_h=36.0)

    # Casual freehand divider line
    div_y = page.line_y(14) - 18
    draw_hand_stroke(page.canvas, (105, div_y), (1510, div_y + page.rng.uniform(-4.0, 4.0)),
                     color="blue", width=2.1, rng=page.rng, wobble=2.6, alpha_scale=0.72)

    # Example (2)
    page.draw(Text("Example (2) :-", color="red", scale=1.08), x=L, line_idx=15, base_h=38.0)

    page.draw(Text("Given :-  α = 60° ,  100° ,  130°"), x=L + 22, line_idx=16, base_h=35.0)

    page.draw(Row([
        Text("Find : "),
        Frac(Text("P"), Sub(Text("P"), Text("m")), scale=0.84),
        Text("  ,   Input Power Factor (λ)"),
    ]), x=L + 22, y=page.line_y(17) + 12, base_h=35.0)

    # Main formula box
    page.draw(Box(Row([
        Frac(Text("P"), Sub(Text("P"), Text("m")), scale=0.84),
        Text(" = "),
        Frac(Text("1"), Text("π"), scale=0.84),
        Space(8),
        Paren(Row([
            Paren(Text("π - α")),
            Text(" + "),
            Frac(Text("1"), Text("2"), scale=0.84),
            Text(" sin(2α)"),
        ]), left="[", right="]"),
        Space(40),
        Text("and"),
        Space(40),
        Text("λ = "),
        Sqrt(Frac(Text("P"), Sub(Text("P"), Text("m")), scale=0.78)),
    ]), color="blue", pad_x=18, pad_y=11), x=L + 28, y=page.line_y(19) + 16, base_h=33.0)

    # Three angles in Example (2) with clean, roomy vertical spacing between blocks
    base_y_ex2 = page.line_y(21) + 10
    block_step = 285  # roomy separation so boxed answer never touches next red heading!
    cases = [
        ("1", "60",  "1.047", "0.805", "0.897"),
        ("2", "100", "1.745", "0.39",  "0.62"),
        ("3", "130", "2.27",  "0.121", "0.347"),
    ]
    for i, (idx_str, deg, rad, ratio, pf) in enumerate(cases):
        by0 = base_y_ex2 + i * block_step
        page.draw(Row([
            Text(f"{idx_str})  At  ", color="red"),
            Sub(Text("α", color="red"), Text(idx_str, color="red")),
            Text(f" = {deg}° :-", color="red"),
        ]), x=L + 16, y=by0, base_h=35.0)

        page.draw(Row([
            Sub(Text("α"), Text(idx_str)),
            Text(f" = {deg} × "),
            Paren(Frac(Text("π"), Text("180"), scale=0.84)),
            Text(f" = {rad} rad"),
        ]), x=L + 85, y=by0 + 70, base_h=33.0)

        page.draw(Row([
            Frac(Text("P"), Sub(Text("P"), Text("m")), scale=0.84),
            Text(" = "),
            Frac(Text("1"), Text("π"), scale=0.84),
            Space(6),
            Paren(Row([
                Paren(Text(f"π - {rad}")),
                Text(" + "),
                Frac(Text("1"), Text("2"), scale=0.84),
                Text(f" sin(2 × {rad})"),
            ]), left="[", right="]"),
            Text(f" = {ratio}"),
        ]), x=L + 85, y=by0 + 150, base_h=32.0)

        page.draw(Row([
            Text("∴  λ = "),
            Sqrt(Text(ratio)),
            Text(" = "),
            Box(Text(pf), color="blue", pad_x=12, pad_y=6),
            Space(22),
            Text("#"),
        ]), x=L + 125, y=by0 + 216, base_h=34.0)

    os.makedirs(os.path.dirname(OUT_IMG), exist_ok=True)
    page.save(OUT_IMG, quality=92)
    print("Saved polished test page:", OUT_IMG)

if __name__ == "__main__":
    build_test_page()
