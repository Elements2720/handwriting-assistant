"""Generate a printable 5-page A4 handwriting & shape capture template PDF
with fiducial corner markers and an exact machine-readable template_manifest.json.

Canvas spec:
  - Exact A4: 210 x 297 mm @ 254 DPI (10 px = 1 mm -> 2100 x 2970 px).
  - Corner registration marks centered at (100, 100), (2000, 100), (100, 2870), (2000, 2870).
  - Pale warm peach/coral borders (#E8B8AA) so blue Bic ink separates effortlessly in BOTH
    color scans (B > R vs R > B) and B&W prints (dark ink vs faint gray border).
  - All labels sit strictly OUTSIDE/ABOVE each box so cell interiors stay 100% pure ink.
"""

import json
import os
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "capture_template")
PDF_OUT = os.path.join(OUT_DIR, "handwriting_capture_template.pdf")
MANIFEST_OUT = os.path.join(OUT_DIR, "template_manifest.json")

# 10 px = 1 mm -> exact A4 at 254 DPI
PX_PER_MM = 10
PAGE_W_MM, PAGE_H_MM = 210, 297
PAGE_W, PAGE_H = PAGE_W_MM * PX_PER_MM, PAGE_H_MM * PX_PER_MM
DPI = 254.0

SAFE_X0_MM = 12.0
SAFE_X1_MM = 198.0
SAFE_W_MM = SAFE_X1_MM - SAFE_X0_MM  # 186.0 mm
SAFE_Y0_MM = 21.0
SAFE_Y1_MM = 278.0

# Fiducial registration marker centers (mm)
FIDUCIAL_MM = [
    (10.0, 10.0),    # top-left (gets orientation dot)
    (200.0, 10.0),   # top-right
    (200.0, 287.0),  # bottom-right
    (10.0, 287.0),   # bottom-left
]

# Colors (RGB)
COL_BG = (255, 255, 255)
COL_BORDER = (228, 174, 158)       # pale warm coral (easy to strip against blue ink & B&W)
COL_GUIDE = (238, 224, 218)        # ultra-faint baseline dashed guide
COL_LABEL = (72, 74, 84)           # crisp dark gray label outside box
COL_SECTION = (32, 86, 62)         # subtle forest-green section header matching notebook brand
COL_TITLE = (28, 32, 42)
COL_SUB = (105, 110, 120)
COL_BLACK = (16, 16, 18)

FONT_REG_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def mm(val):
    return int(round(val * PX_PER_MM))


def fnt(size_pt, bold=False):
    path = FONT_BOLD_PATH if bold else FONT_REG_PATH
    return ImageFont.truetype(path, int(round(size_pt * DPI / 72.0)))


def draw_dashed_h(draw, x0, x1, y, color, width=1, dash=12, gap=10):
    x = x0
    while x < x1:
        xe = min(x1, x + dash)
        draw.line([(x, y), (xe, y)], fill=color, width=width)
        x += dash + gap


class SheetBuilder:
    def __init__(self, page_num, total_pages, title, subtitle):
        self.page_num = page_num
        self.total_pages = total_pages
        self.img = Image.new("RGB", (PAGE_W, PAGE_H), COL_BG)
        self.draw = ImageDraw.Draw(self.img)
        self.cells = []
        self.y = SAFE_Y0_MM

        self._draw_fiducials()
        self._draw_page_header(title, subtitle)

    def _draw_fiducials(self):
        half = mm(3.6)
        inner = mm(1.7)
        dot = mm(0.8)
        for idx, (fx_mm, fy_mm) in enumerate(FIDUCIAL_MM):
            cx, cy = mm(fx_mm), mm(fy_mm)
            self.draw.rectangle([cx - half, cy - half, cx + half, cy + half], fill=COL_BLACK)
            self.draw.rectangle([cx - inner, cy - inner, cx + inner, cy + inner], fill=COL_BG)
            self.draw.rectangle([cx - dot, cy - dot, cx + dot, cy + dot], fill=COL_BLACK)
            # Asymmetric orientation marker next to top-left fiducial
            if idx == 0:
                self.draw.rectangle([cx + half + mm(1.6), cy - mm(1.4), cx + half + mm(4.4), cy + mm(1.4)], fill=COL_BLACK)

        # Tiny 3-bit page ID bars between top-center and top-right fiducial (1-indexed page_num)
        bits = [(self.page_num >> 2) & 1, (self.page_num >> 1) & 1, self.page_num & 1]
        bx = mm(178.0)
        by = mm(8.4)
        for b in bits:
            col = COL_BLACK if b else (225, 225, 230)
            self.draw.rectangle([bx, by, bx + mm(3.0), by + mm(3.2)], fill=col, outline=COL_BLACK, width=1)
            bx += mm(4.5)

    def _draw_page_header(self, title, subtitle):
        ft = fnt(10.2, bold=True)
        fs = fnt(7.4, bold=False)
        tx = mm(21.0)
        self.draw.text((tx, mm(7.0)), f"Page {self.page_num}/{self.total_pages}  —  {title}", font=ft, fill=COL_TITLE)
        self.draw.text((tx, mm(12.6)), subtitle, font=fs, fill=COL_SUB)
        # Subtle divider rule below header
        self.draw.line([(mm(SAFE_X0_MM), mm(17.8)), (mm(SAFE_X1_MM), mm(17.8))], fill=(210, 214, 218), width=2)

    def section(self, title, note=None, top_pad=1.6):
        self.y += top_pad
        ft = fnt(8.6, bold=True)
        self.draw.text((mm(SAFE_X0_MM), mm(self.y)), title, font=ft, fill=COL_SECTION)
        if note:
            bbox = self.draw.textbbox((0, 0), title, font=ft)
            tw_mm = (bbox[2] - bbox[0]) / PX_PER_MM
            fn = fnt(6.8, bold=False)
            self.draw.text((mm(SAFE_X0_MM + tw_mm + 3.0), mm(self.y + 0.5)), note, font=fn, fill=COL_SUB)
        self.y += 5.2

    def grid_row(self, items, box_h_mm, gap_x_mm=1.4, row_gap_mm=1.8, label_h_mm=3.7,
                 baseline_ratio=0.70, category="glyph", font_pt=7.4, col_widths_mm=None,
                 center_label=True, baseline_ratios=None, label_overrides=None):
        n = len(items)
        if col_widths_mm is None:
            w = (SAFE_W_MM - gap_x_mm * (n - 1)) / n
            widths = [w] * n
        else:
            widths = list(col_widths_mm)

        fl = fnt(font_pt, bold=False)
        x_mm = SAFE_X0_MM
        y_lbl_mm = self.y
        y_box0_mm = y_lbl_mm + label_h_mm
        y_box1_mm = y_box0_mm + box_h_mm

        for i, item in enumerate(items):
            if isinstance(item, dict):
                label_key = item["key"]
                display = item.get("display", label_key)
                item_cat = item.get("category", category)
                item_br = item.get("baseline_ratio", baseline_ratio)
                item_brs = item.get("baseline_ratios", baseline_ratios)
                hint = item.get("hint", None)
            else:
                label_key = item
                display = label_overrides[item] if (label_overrides and item in label_overrides) else item
                item_cat = category
                item_br = baseline_ratio
                item_brs = baseline_ratios
                hint = None

            bw_mm = widths[i]
            x0, y0, x1, y1 = mm(x_mm), mm(y_box0_mm), mm(x_mm + bw_mm), mm(y_box1_mm)

            # Label strictly ABOVE box
            bbox = self.draw.textbbox((0, 0), display, font=fl)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            lx = (x0 + x1 - tw) * 0.5 if center_label else (x0 + 3)
            ly = mm(y_lbl_mm) + (mm(label_h_mm) - th) * 0.5 - bbox[1]
            self.draw.text((lx, ly), display, font=fl, fill=COL_LABEL)

            # Pure white cell with pale coral border
            self.draw.rectangle([x0, y0, x1, y1], fill=COL_BG, outline=COL_BORDER, width=2)

            # Optional ultra-faint baseline guide(s)
            by_list = []
            if item_brs is not None:
                for br in item_brs:
                    by = y0 + int(round((y1 - y0) * br))
                    draw_dashed_h(self.draw, x0 + 6, x1 - 6, by, COL_GUIDE, width=2, dash=10, gap=9)
                    by_list.append(round(y_box0_mm + box_h_mm * br, 2))
            elif item_br is not None:
                by = y0 + int(round((y1 - y0) * item_br))
                draw_dashed_h(self.draw, x0 + 5, x1 - 5, by, COL_GUIDE, width=1, dash=9, gap=8)
                by_list.append(round(y_box0_mm + box_h_mm * item_br, 2))

            # Optional tiny faded corner hint strictly for circuit boxes
            if hint:
                fh = fnt(5.8, bold=False)
                self.draw.text((x0 + 8, y0 + 6), hint, font=fh, fill=(196, 188, 184))

            self.cells.append({
                "key": label_key,
                "display": display,
                "category": item_cat,
                "box_mm": [round(x_mm, 2), round(y_box0_mm, 2), round(x_mm + bw_mm, 2), round(y_box1_mm, 2)],
                "box_px": [x0, y0, x1, y1],
                "baseline_mm": by_list,
            })

            x_mm += bw_mm + gap_x_mm

        self.y = y_box1_mm + row_gap_mm

    def finish(self):
        # Bottom footer note (strictly outside safe content bottom)
        ff = fnt(6.5, bold=False)
        note = "Tips: Blue Bic ballpoint pen  •  Even lighting, no phone shadow  •  Shoot flat from directly above  •  Keep all 4 black corner marks visible"
        bb = self.draw.textbbox((0, 0), note, font=ff)
        nx = (PAGE_W - (bb[2] - bb[0])) * 0.5
        self.draw.text((nx, mm(285.3)), note, font=ff, fill=COL_SUB)

        if self.y > SAFE_Y1_MM + 1.0:
            raise RuntimeError(f"Page {self.page_num} overflowed safe_y1 ({self.y:.1f} > {SAFE_Y1_MM})")
        print(f"Page {self.page_num}: used y={self.y:.1f} / {SAFE_Y1_MM:.1f} mm ({len(self.cells)} cells)")
        return {
            "page": self.page_num,
            "size_px": [PAGE_W, PAGE_H],
            "size_mm": [PAGE_W_MM, PAGE_H_MM],
            "fiducials_mm": FIDUCIAL_MM,
            "cells": self.cells,
        }


def build_template():
    os.makedirs(OUT_DIR, exist_ok=True)
    pages_img = []
    pages_meta = []
    sub = "Use your normal blue Bic pen  •  Write inside each box (on the faint line)  •  Print at 100% A4, single-sided"

    # ==================== PAGE 1: Digits x5 + Lowercase a-z x3 + Extra ====================
    p1 = SheetBuilder(1, 5, "Digits (x5) & Lowercase a-z (Sets 1-3)", sub)
    p1.section("1) Digits 0-9  (5 rows = 5 new variants each)", "Keep them natural & slightly varied")
    for _ in range(5):
        p1.grid_row(list("0123456789"), box_h_mm=12.6, gap_x_mm=1.8, row_gap_mm=1.9,
                    category="digit", font_pt=7.8)

    p1.section("2) Lowercase a-z  (3 full sets)", "Let descenders (g, j, p, q, y) dip below the faint line", top_pad=3.0)
    alpha_lo_1 = list("abcdefghijklm")
    alpha_lo_2 = list("nopqrstuvwxyz")
    for _ in range(3):
        p1.grid_row(alpha_lo_1, box_h_mm=12.8, gap_x_mm=1.3, row_gap_mm=1.7, category="lower", font_pt=7.8)
        p1.grid_row(alpha_lo_2, box_h_mm=12.8, gap_x_mm=1.3, row_gap_mm=1.9, category="lower", font_pt=7.8)

    p1.section("3) Extra Low-Count & Frequent Letters", "h, j, q, r currently only have 2 variants", top_pad=2.5)
    p1.grid_row(list("hhhjjjqqqrrre"), box_h_mm=12.8, gap_x_mm=1.3, row_gap_mm=1.5, category="lower", font_pt=7.8)
    pages_img.append(p1.img)
    pages_meta.append(p1.finish())

    # ==================== PAGE 2: Lowercase Set 4 + Uppercase x3 + Extra + Tall Brackets ====================
    p2 = SheetBuilder(2, 5, "Lowercase (Set 4), Uppercase A-Z (x3) & Tall Brackets", sub)
    p2.section("1) Lowercase a-z  (Set 4)", "Write quickly at normal notebook speed")
    p2.grid_row(alpha_lo_1, box_h_mm=13.0, gap_x_mm=1.3, row_gap_mm=1.8, category="lower", font_pt=7.8)
    p2.grid_row(alpha_lo_2, box_h_mm=13.0, gap_x_mm=1.3, row_gap_mm=2.0, category="lower", font_pt=7.8)

    p2.section("2) Uppercase A-Z  (3 full sets)", "All 26 capitals, 3 varied copies", top_pad=3.2)
    alpha_hi_1 = list("ABCDEFGHIJKLM")
    alpha_hi_2 = list("NOPQRSTUVWXYZ")
    for _ in range(3):
        p2.grid_row(alpha_hi_1, box_h_mm=13.6, gap_x_mm=1.3, row_gap_mm=1.8, category="upper", font_pt=7.8)
        p2.grid_row(alpha_hi_2, box_h_mm=13.6, gap_x_mm=1.3, row_gap_mm=2.0, category="upper", font_pt=7.8)

    p2.section("3) Extra Uppercase  (T & U currently only have 1 variant!)", top_pad=3.0)
    p2.grid_row(list("TTTTUUUUVIRPS"), box_h_mm=13.6, gap_x_mm=1.3, row_gap_mm=2.2, category="upper", font_pt=7.8)

    p2.section("4) Tall Brackets & Delimiters  (for big fractions & integrals)", "Draw tall, slim strokes filling the box height", top_pad=3.2)
    tall_items = [
        {"key": "tall_(", "display": "(  tall"},
        {"key": "tall_)", "display": ")  tall"},
        {"key": "tall_[", "display": "[  tall"},
        {"key": "tall_]", "display": "]  tall"},
        {"key": "tall_{", "display": "{  tall"},
        {"key": "tall_}", "display": "}  tall"},
        {"key": "tall_(", "display": "(  tall"},
        {"key": "tall_)", "display": ")  tall"},
        {"key": "tall_[", "display": "[  tall"},
        {"key": "tall_]", "display": "]  tall"},
        {"key": "tall_{", "display": "{  tall"},
        {"key": "tall_}", "display": "}  tall"},
    ]
    p2.grid_row(tall_items, box_h_mm=24.0, gap_x_mm=1.5, row_gap_mm=1.5,
                baseline_ratio=None, category="tall_delim", font_pt=6.7)
    pages_img.append(p2.img)
    pages_meta.append(p2.finish())

    # ==================== PAGE 3: Math, Punctuation, Greek & Big √ / ∫ ====================
    p3 = SheetBuilder(3, 5, "Math, Punctuation, Greek & Calculus Symbols", sub)
    p3.section("1) Math Operators  (3 sets — replaces procedural ≈, %, ÷, ±, etc.)")
    ops = ["+", "-", "=", "×", "÷", "±", "≈", "≠", "<", ">", "≤", "≥", "%"]
    for _ in range(3):
        p3.grid_row(ops, box_h_mm=10.6, gap_x_mm=1.3, row_gap_mm=1.3, label_h_mm=3.5, category="symbol", font_pt=8.0)

    p3.section("2) Brackets, Slashes & Misc  (3 sets — replaces procedural /, |, &, \")", top_pad=2.0)
    misc = ["(", ")", "[", "]", "{", "}", "/", "|", "&", '"', "'", "#", "°"]
    for _ in range(3):
        p3.grid_row(misc, box_h_mm=10.6, gap_x_mm=1.3, row_gap_mm=1.3, label_h_mm=3.5, category="symbol", font_pt=7.8)

    p3.section("3) Punctuation, Arrows & Frequent Ops  (2 sets)", top_pad=2.0)
    punct = [";", ":", ",", ".", "?", "!", "→", "⇒", "↔", "∴", "∵", "=", "+"]
    punct2 = [";", ":", ",", ".", "?", "!", "→", "⇒", "↔", "∴", "∵", "-", "×"]
    p3.grid_row(punct, box_h_mm=10.6, gap_x_mm=1.3, row_gap_mm=1.3, label_h_mm=3.5, category="symbol", font_pt=8.0)
    p3.grid_row(punct2, box_h_mm=10.6, gap_x_mm=1.3, row_gap_mm=1.3, label_h_mm=3.5, category="symbol", font_pt=8.0)

    p3.section("4) Greek Letters & Infinity  (3 sets + extra rare symbols)", top_pad=2.0)
    greek = ["π", "α", "β", "ω", "θ", "Ω", "λ", "τ", "Δ", "μ", "φ", "Φ", "∞"]
    for _ in range(3):
        p3.grid_row(greek, box_h_mm=10.6, gap_x_mm=1.3, row_gap_mm=1.3, label_h_mm=3.5, category="greek", font_pt=8.0)
    greek2 = ["σ", "σ", "ρ", "ρ", "η", "η", "ε", "ε", "ψ", "∠", "⊥", "∥", "∑"]
    p3.grid_row(greek2, box_h_mm=10.6, gap_x_mm=1.3, row_gap_mm=1.3, label_h_mm=3.5, category="greek", font_pt=8.0)

    p3.section("5) Small & Tall Roots / Integrals / Partial", "Draw big √ hooks & tall ∫ symbols cleanly", top_pad=2.2)
    big_syms = [
        {"key": "√", "display": "√ sm"},
        {"key": "√", "display": "√ sm"},
        {"key": "tall_√", "display": "√ big"},
        {"key": "tall_√", "display": "√ big"},
        {"key": "tall_√", "display": "√ big"},
        {"key": "∫", "display": "∫ sm"},
        {"key": "∫", "display": "∫ sm"},
        {"key": "tall_∫", "display": "∫ big"},
        {"key": "tall_∫", "display": "∫ big"},
        {"key": "tall_∫", "display": "∫ big"},
        {"key": "∂", "display": "∂"},
        {"key": "∂", "display": "∂"},
        {"key": "∑", "display": "∑ big"},
    ]
    p3.grid_row(big_syms, box_h_mm=18.5, gap_x_mm=1.3, row_gap_mm=1.2, label_h_mm=3.6,
                baseline_ratio=None, category="tall_symbol", font_pt=6.8)
    pages_img.append(p3.img)
    pages_meta.append(p3.finish())

    # ==================== PAGE 4: Real Drawn Shapes, Lines, Boxes, Circles & Circuits ====================
    p4_sub = "Draw each shape once naturally with NO ruler  •  Leave clean margin from the pale box border"
    p4 = SheetBuilder(4, 5, "Real Shapes: Lines, Boxes, Circles & Circuits", p4_sub)

    p4.section("1) Short Horizontal Lines  (fraction bars — draw left to right)", top_pad=1.0)
    p4.grid_row([{"key": "line_h_short", "display": "short line"}] * 5,
                box_h_mm=9.2, gap_x_mm=2.0, row_gap_mm=1.5, label_h_mm=3.4, baseline_ratio=None, category="shape_line")

    p4.section("2) Medium Horizontal Lines  (medium fractions / underlines — 2 rows)", top_pad=1.2)
    for _ in range(2):
        p4.grid_row([{"key": "line_h_med", "display": "medium line  (~60-75 mm)"}] * 2,
                    box_h_mm=8.5, gap_x_mm=4.0, row_gap_mm=1.3, label_h_mm=3.3, baseline_ratio=None, category="shape_line")

    p4.section("3) Long Horizontal Lines  (dividers / long √ bar / tremor profile)", top_pad=1.2)
    for _ in range(2):
        p4.grid_row([{"key": "line_h_long", "display": "long line  (~160-175 mm, draw in one natural sweep)"}],
                    box_h_mm=8.5, gap_x_mm=0.0, row_gap_mm=1.3, label_h_mm=3.3, baseline_ratio=None, category="shape_line")

    p4.section("4) Vertical Lines, Circles & Arrows  (no ruler!)", top_pad=1.5)
    mixed_items = [
        {"key": "line_v_short", "display": "│ sm"},
        {"key": "line_v_short", "display": "│ sm"},
        {"key": "line_v_med", "display": "│ med"},
        {"key": "line_v_med", "display": "│ med"},
        {"key": "circle_sm", "display": "○ sm"},
        {"key": "circle_sm", "display": "○ sm"},
        {"key": "circle_med", "display": "◯ med"},
        {"key": "circle_med", "display": "◯ med"},
        {"key": "arrow_r", "display": "→ med"},
        {"key": "arrow_u", "display": "↑ med"},
    ]
    mixed_widths = [12.0, 12.0, 14.0, 14.0, 15.0, 15.0, 25.0, 25.0, 24.0, 16.0]
    # Exact sum + 9*2.0 gap = 168 + 18 = 186.0 mm!
    p4.grid_row(mixed_items, box_h_mm=21.0, gap_x_mm=2.0, row_gap_mm=1.5, label_h_mm=3.5,
                baseline_ratio=None, category="shape", col_widths_mm=mixed_widths, font_pt=6.8)

    p4.section("5) Answer Boxes — Small & Medium  (draw a freehand rectangle inside each frame)", top_pad=1.5)
    sm_med_boxes = [
        {"key": "box_sm", "display": "small box"},
        {"key": "box_sm", "display": "small box"},
        {"key": "box_sm", "display": "small box"},
        {"key": "box_med", "display": "medium box  (e.g. 3.26 A)"},
        {"key": "box_med", "display": "medium box  (e.g. Irms = 4 A)"},
    ]
    p4.grid_row(sm_med_boxes, box_h_mm=18.0, gap_x_mm=2.5, row_gap_mm=1.5, label_h_mm=3.5,
                baseline_ratio=None, category="shape_box",
                col_widths_mm=[24.0, 24.0, 24.0, 52.0, 52.0], font_pt=6.8)

    p4.section("6) Answer Boxes — Wide  (for full equations / formulas)", top_pad=1.3)
    p4.grid_row([
        {"key": "box_wide", "display": "wide box  (for formulas)"},
        {"key": "box_wide", "display": "wide box  (for formulas)"},
    ], box_h_mm=18.5, gap_x_mm=4.0, row_gap_mm=1.5, label_h_mm=3.5, baseline_ratio=None, category="shape_box", font_pt=7.0)

    p4.section("7) Circuit Schematic Components  (draw centered, clean & medium-sized)", top_pad=1.5)
    circ1 = [
        {"key": "circ_ac", "display": "AC (~ in circle)"},
        {"key": "circ_dc", "display": "DC (+ / - circle)"},
        {"key": "circ_diode_h", "display": "Diode (→| horiz.)"},
        {"key": "circ_scr_h", "display": "SCR (horiz. + gate)"},
        {"key": "circ_res_h", "display": "Resistor (zigzag H)"},
    ]
    circ2 = [
        {"key": "circ_ind_h", "display": "Inductor (coils H)"},
        {"key": "circ_cap", "display": "Capacitor (||)"},
        {"key": "circ_gnd", "display": "Ground (3 bars)"},
        {"key": "circ_diode_v", "display": "Diode (vert. ↑)"},
        {"key": "circ_res_v", "display": "Resistor (zigzag V)"},
    ]
    p4.grid_row(circ1, box_h_mm=23.5, gap_x_mm=2.0, row_gap_mm=1.6, label_h_mm=3.5, baseline_ratio=None, category="circuit", font_pt=6.4)
    p4.grid_row(circ2, box_h_mm=23.5, gap_x_mm=2.0, row_gap_mm=1.2, label_h_mm=3.5, baseline_ratio=None, category="circuit", font_pt=6.4)
    pages_img.append(p4.img)
    pages_meta.append(p4.finish())

    # ==================== PAGE 5: Common Words/Ligatures, Optional Arabic & Natural Sample ====================
    p5_sub = "Write each word naturally connected (just like in your notebook)  •  Helps avoid letter-by-letter look"
    p5 = SheetBuilder(5, 5, "Ligatures, Arabic Header & Writing Sample", p5_sub)

    p5.section("1) Short Math & Engineering Words  (2 natural copies each)")
    lig_rows = [
        ["sin", "sin", "cos", "cos", "tan", "tan"],
        ["log", "log", "ln", "ln", "exp", "exp"],
        ["rad", "rad", "deg", "deg", "rms", "rms"],
        ["avg", "avg", "max", "max", "min", "min"],
        ["dc", "dc", "AC", "AC", "Hz", "Hz"],
    ]
    for row_words in lig_rows:
        p5.grid_row(row_words, box_h_mm=11.8, gap_x_mm=1.8, row_gap_mm=1.5,
                    label_h_mm=3.5, baseline_ratio=0.72, category="ligature", font_pt=7.5)

    p5.section("2) Sheet Headings & Common Labels  (2 natural copies each)", top_pad=2.0)
    head_rows = [
        ["Example", "Example", "Given", "Given"],
        ["Find", "Find", "Note", "Note"],
        ["Cont.", "Cont.", "Solution", "Solution"],
        ["At", "For", "Answer", "dωt"],
    ]
    for row_words in head_rows:
        p5.grid_row(row_words, box_h_mm=12.0, gap_x_mm=2.2, row_gap_mm=1.5,
                    label_h_mm=3.5, baseline_ratio=0.72, category="ligature", font_pt=7.5)

    p5.section("3) Optional Arabic Header  (skip if you only want English headers)", top_pad=2.0)
    ar_items = [
        {"key": "ar_name", "display": "Full Name in Arabic (optional)"},
        {"key": "ar_sec", "display": "Section in Arabic (optional)"},
        {"key": "ar_code", "display": "Student Code label (optional)"},
    ]
    p5.grid_row(ar_items, box_h_mm=15.0, gap_x_mm=3.0, row_gap_mm=2.0,
                label_h_mm=3.6, baseline_ratio=0.70, category="arabic_header", font_pt=7.0)

    p5.section("4) Natural Handwriting Calibration Sample  (write normally across both lines)", top_pad=2.0)
    p5.grid_row([
        {
            "key": "calibration_sample",
            "display": "Copy a short sentence + one equation (e.g.  Irms = 1/2π ∫ sin(ωt - 0.36) dωt = 3.26 A  # )",
            "baseline_ratios": [0.36, 0.78],
        }
    ], box_h_mm=34.0, gap_x_mm=0.0, row_gap_mm=1.2, label_h_mm=4.0,
        category="calibration", font_pt=6.9, center_label=False)

    pages_img.append(p5.img)
    pages_meta.append(p5.finish())

    # Save individual preview PNGs + single printable A4 PDF
    for idx, im in enumerate(pages_img, 1):
        im.save(os.path.join(OUT_DIR, f"template_p{idx}.png"), optimize=True)

    pages_img[0].save(
        PDF_OUT,
        "PDF",
        resolution=DPI,
        save_all=True,
        append_images=pages_img[1:],
        quality=88,
        optimize=True,
    )

    total_cells = sum(len(pm["cells"]) for pm in pages_meta)
    manifest = {
        "template_version": "1.0",
        "page_size_mm": [PAGE_W_MM, PAGE_H_MM],
        "page_size_px": [PAGE_W, PAGE_H],
        "dpi": DPI,
        "border_rgb": list(COL_BORDER),
        "guide_rgb": list(COL_GUIDE),
        "total_pages": len(pages_meta),
        "total_cells": total_cells,
        "pages": pages_meta,
    }
    with open(MANIFEST_OUT, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    sz_kb = os.path.getsize(PDF_OUT) / 1024.0
    print(f"\nDONE! Saved {PDF_OUT} ({sz_kb:.1f} KB, {sz_kb/1024:.2f} MB) | {len(pages_meta)} pages | {total_cells} total cells")


if __name__ == "__main__":
    build_template()
