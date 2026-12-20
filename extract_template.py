"""Automated idempotent extractor for the 5-page A4 handwriting capture template.

Reads:
  - assets/capture_v1/*.jpg (5 photographed template pages, any order)
  - capture_template/template_manifest.json

Writes:
  - glyphs/tpl_*.png + merged glyphs/manifest.json (preserves all v1 glyphs!)
  - shapes/*.png + shapes/manifest.json + shapes/tremor_profile.json
  - ligatures/*.png + ligatures/manifest.json
  - calibration_profile.json
  - capture_template/qa/ visual QA overlays and atlases (gitignored)
"""

import argparse
import glob
import itertools
import json
import math
import os
import shutil
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CAPTURE_DIR = os.path.join(BASE_DIR, "assets", "capture_v1")
TEMPLATE_MANIFEST = os.path.join(BASE_DIR, "capture_template", "template_manifest.json")
GLYPH_DIR = os.path.join(BASE_DIR, "glyphs")
SHAPE_DIR = os.path.join(BASE_DIR, "shapes")
LIG_DIR = os.path.join(BASE_DIR, "ligatures")
CAL_OUT = os.path.join(BASE_DIR, "calibration_profile.json")
QA_DIR = os.path.join(BASE_DIR, "capture_template", "qa")

TARGET_V1_MEDIAN_DARK = 0.587  # measured median ink darkness of existing 187 v1 glyphs

SAFE_NAMES = {
    "+": "plus", "-": "minus", "=": "eq", "×": "mul", "÷": "div", "±": "pm",
    "≈": "approx", "≠": "neq", "<": "lt", ">": "gt", "≤": "le", "≥": "ge",
    "%": "pct", "(": "lparen", ")": "rparen", "[": "lbrack", "]": "rbrack",
    "{": "lbrace", "}": "rbrace", "/": "slash", "|": "pipe", "&": "amp",
    '"': "dquote", "'": "squote", ";": "semi", ":": "colon", ",": "comma",
    ".": "dot", "?": "qmark", "!": "excl", "#": "hash", "°": "deg",
    "→": "arrow", "⇒": "dblarrow", "↔": "biarrow", "∴": "therefore", "∵": "because",
    "π": "pi", "α": "alpha", "β": "beta", "ω": "omega", "θ": "theta",
    "Ω": "Omega", "λ": "lambda", "τ": "tau", "Δ": "Delta", "μ": "mu",
    "φ": "phi", "Φ": "Phi", "∞": "inf", "σ": "sigma", "ρ": "rho",
    "η": "eta", "ε": "eps", "ψ": "psi", "∠": "angle", "⊥": "perp",
    "∥": "parallel", "∑": "sum", "∂": "partial", "√": "sqrt", "∫": "int",
    "tall_(": "tall_lparen", "tall_)": "tall_rparen",
    "tall_[": "tall_lbrack", "tall_]": "tall_rbrack",
    "tall_{": "tall_lbrace", "tall_}": "tall_rbrace",
    "tall_√": "tall_sqrt", "tall_∫": "tall_int",
}

LIG_SAFE_NAMES = {
    "sin": "sin", "cos": "cos", "tan": "tan", "log": "log", "ln": "ln", "exp": "exp",
    "rad": "rad", "deg": "deg", "rms": "rms", "avg": "avg", "max": "max", "min": "min",
    "dc": "dc", "AC": "AC", "Hz": "Hz",
    "Example": "Example", "Given": "Given", "Find": "Find", "Note": "Note",
    "Cont.": "Cont_dot", "Solution": "Solution", "At": "At", "For": "For",
    "Answer": "Answer", "dωt": "dwt",
    "ar_name": "ar_name", "ar_sec": "ar_sec", "ar_code": "ar_code",
}

OVERRIDES_PATH = os.path.join(BASE_DIR, "extract_overrides.json")


def load_overrides(path=OVERRIDES_PATH, fresh=False):
    """Load optional per-capture extraction overrides; returns clean defaults when absent or --fresh."""
    defaults = {
        "preserve_v1": False,
        "skip_cells": set(),
        "unusable_shapes": set(),
        "lig_match_token": {},
        "remap_circ_res_v_to_h": False,
        "rotate_horiz_to_vert_components": False,
        "remap_ar_sec_to_ar_name": False,
        "cell_overshoot_overrides": {},
        "keep_largest_cc_cells": set(),
        "crop_left_frac_by_key": {},
        "strip_bottom_px_cells": {},
        "loaded_from": None,
    }
    if fresh or not os.path.isfile(path):
        return defaults
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {
        "preserve_v1": bool(raw.get("preserve_v1", False)),
        "skip_cells": {tuple(item) for item in raw.get("skip_cells", [])},
        "unusable_shapes": set(raw.get("unusable_shapes", [])),
        "lig_match_token": dict(raw.get("lig_match_token", {})),
        "remap_circ_res_v_to_h": bool(raw.get("remap_circ_res_v_to_h", False)),
        "rotate_horiz_to_vert_components": bool(raw.get("rotate_horiz_to_vert_components", False)),
        "remap_ar_sec_to_ar_name": bool(raw.get("remap_ar_sec_to_ar_name", False)),
        "cell_overshoot_overrides": dict(raw.get("cell_overshoot_overrides", {})),
        "keep_largest_cc_cells": {tuple(item) for item in raw.get("keep_largest_cc_cells", [])},
        "crop_left_frac_by_key": dict(raw.get("crop_left_frac_by_key", {})),
        "strip_bottom_px_cells": dict(raw.get("strip_bottom_px_cells", {})),
        "loaded_from": path,
    }


def safe_key(ch):
    if ch in SAFE_NAMES:
        return SAFE_NAMES[ch]
    if ch.isupper():
        return f"U_{ch}"
    if ch.islower():
        return f"L_{ch}"
    if ch.isdigit():
        return f"D_{ch}"
    return "U_" + "_".join(f"{ord(c):x}" for c in ch)


def find_bullseyes(img):
    """Detect printed square bullseye fiducials (outer square -> white hole -> inner dot)."""
    H, W = img.shape[:2]
    scale = (W * H) / (1126.0 * 2000.0)
    min_area = max(60.0, 320.0 * scale)
    max_area = 2100.0 * scale

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thr = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 12
    )
    contours, hierarchy = cv2.findContours(thr, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    hier = hierarchy[0]
    cands = []
    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        ar = w / max(1.0, h)
        if not (0.72 <= ar <= 1.38):
            continue
        child = hier[i][2]
        has_bullseye = False
        while child != -1:
            gchild = hier[child][2]
            if gchild != -1 and cv2.contourArea(contours[gchild]) >= max(4.0, 6.0 * scale):
                has_bullseye = True
                break
            child = hier[child][0]
        if has_bullseye:
            M = cv2.moments(cnt)
            if M["m00"] > 0:
                cands.append((M["m10"] / M["m00"], M["m01"] / M["m00"], area))
    # Deduplicate nearby detections
    cands.sort(key=lambda c: -c[2])
    dedup = []
    for c in cands:
        if all(math.hypot(c[0] - d[0], c[1] - d[1]) > 22.0 * math.sqrt(scale) for d in dedup):
            dedup.append(c)
    return dedup


def order_quad(pts):
    """Order 4 points as (TL, TR, BR, BL)."""
    pts = np.asarray(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def rectify_and_identify(img, page_w=2100, page_h=2970):
    """Select the foreground A4 fiducial quad, warp to 2100x2970, and decode 3-bit page ID."""
    cands = find_bullseyes(img)
    if len(cands) < 4:
        raise RuntimeError(f"Expected >= 4 fiducials, found {len(cands)}: {cands}")

    dst = np.array([
        [100.0, 100.0],
        [2000.0, 100.0],
        [2000.0, 2870.0],
        [100.0, 2870.0],
    ], dtype=np.float32)
    target_ar = 277.0 / 190.0  # 1.4579

    best = None
    for comb in itertools.combinations(cands, 4):
        quad = order_quad([(c[0], c[1]) for c in comb])
        w_top = np.linalg.norm(quad[1] - quad[0])
        w_bot = np.linalg.norm(quad[2] - quad[3])
        h_l = np.linalg.norm(quad[3] - quad[0])
        h_r = np.linalg.norm(quad[2] - quad[1])
        if min(w_top, w_bot, h_l, h_r) < 100:
            continue
        ar_err = abs(((h_l + h_r) / (w_top + w_bot)) - target_ar)
        if ar_err > 0.25:
            continue
        # Test warp in all 4 rotations to find orientation square beside TL
        M = cv2.getPerspectiveTransform(quad, dst)
        warped = cv2.warpPerspective(img, M, (page_w, page_h), flags=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        # Orientation dot sits at TL + [36+16..36+44, -14..+14] -> x=152..180, y=86..114
        orient_mean = float(gray[88:112, 154:178].mean())
        # Header divider line at y=178 (x=150..1950)
        hdr_dark = float((gray[174:182, 150:1950] < 215).mean())
        # Also verify bottom border line of page is inside image area
        quad_area = cv2.contourArea(quad)
        # Lower orient_mean (darker black square) + higher hdr_dark + larger quad area wins
        score = (255.0 - orient_mean) * 1.5 + hdr_dark * 80.0 - ar_err * 300.0 + quad_area * 1e-5
        if best is None or score > best[0]:
            best = (score, warped, quad, orient_mean, hdr_dark)

    if best is None:
        raise RuntimeError(f"Could not find valid A4 fiducial quad among {len(cands)} candidates.")

    score, warped, quad, orient_mean, hdr_dark = best
    # Rotate 180 if somehow shot upside-down (orient dot missing at TL)
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    if gray[88:112, 154:178].mean() > 160:
        # Check bottom-right corner rotated 180
        rot = cv2.rotate(warped, cv2.ROTATE_180)
        if cv2.cvtColor(rot, cv2.COLOR_BGR2GRAY)[88:112, 154:178].mean() < 150:
            warped = rot
            gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

    # Decode 3-bit page ID bars at x=[1780..1810, 1825..1855, 1870..1900], y=84..116
    bits = []
    bit_means = []
    for x0 in (1780, 1825, 1870):
        patch = gray[88:112, x0 + 5:x0 + 25]
        m = float(patch.mean())
        bit_means.append(round(m, 1))
        bits.append(1 if m < 150.0 else 0)
    page_id = (bits[0] << 2) | (bits[1] << 1) | bits[2]
    return warped, page_id, bit_means, quad, orient_mean, hdr_dark


def normalize_sheet(warped):
    """Return (norm_bgr_float, dark, blueness, gray_line_mask)."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    bg = cv2.morphologyEx(warped, cv2.MORPH_CLOSE, kernel)
    bg = cv2.GaussianBlur(bg, (21, 21), 0)
    norm = np.clip(warped.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0), 0.0, 1.0)
    b, g, r = norm[:, :, 0], norm[:, :, 1], norm[:, :, 2]
    dark = 1.0 - np.min(norm, axis=2)
    blueness = b - r  # positive for blue ballpoint ink, ~0 for B&W gray printed borders
    gray_line = ((dark > 0.045) & (dark < 0.28) & (np.abs(blueness) < 0.025)).astype(np.float32)
    return norm, dark, blueness, gray_line


def snap_cells_to_grid(cells, gray_line, page_w=2100, page_h=2970):
    """Snap nominal cell box_px to actual printed neutral-gray borders (fixes 10-15 px curl/lens drift).

    Uses JOINT (y0, y1) snapping per row so ly0 can never jump up onto a cell label above the box.
    """
    # Group cells by nominal (y0, y1) row
    rows = {}
    for idx, c in enumerate(cells):
        key = (c["box_px"][1], c["box_px"][3])
        rows.setdefault(key, []).append(idx)

    snapped = [None] * len(cells)
    row_dys = []
    for (nom_y0, nom_y1), idxs in rows.items():
        rx0 = max(0, min(cells[i]["box_px"][0] for i in idxs))
        rx1 = min(page_w, max(cells[i]["box_px"][2] for i in idxs))
        # Joint vertical shift per row maximizing sum of printed top+bottom border response
        best_dy, best_s = 0, -1.0
        for dy in range(-18, 19):
            ya = nom_y0 + dy
            yb = nom_y1 + dy
            if ya < 1 or yb >= page_h - 1:
                continue
            s_top = float(gray_line[ya - 1:ya + 2, rx0:rx1].mean())
            s_bot = float(gray_line[yb - 1:yb + 2, rx0:rx1].mean())
            s = s_top + s_bot
            if s > best_s:
                best_s = s
                best_dy = dy
        row_dys.append(best_dy)
        # Fine-tune top/bottom slightly within +-5 px jointly across row
        ly0_r, ly1_r = nom_y0 + best_dy, nom_y1 + best_dy
        best_t, best_st = 0, -1.0
        for d in range(-4, 5):
            y = ly0_r + d
            if 1 <= y < page_h - 1:
                sc = float(gray_line[y - 1:y + 2, rx0:rx1].mean())
                if sc > best_st:
                    best_st, best_t = sc, d
        best_b, best_sb = 0, -1.0
        for d in range(-4, 5):
            y = ly1_r + d
            if 1 <= y < page_h - 1:
                sc = float(gray_line[y - 1:y + 2, rx0:rx1].mean())
                if sc > best_sb:
                    best_sb, best_b = sc, d
        # Only apply fine delta if strong printed edge found
        if best_st > 0.15:
            ly0_r += best_t
        if best_sb > 0.15:
            ly1_r += best_b

        # Now snap each cell's left/right borders locally within +-18 px
        for i in idxs:
            c = cells[i]
            nx0, ny0, nx1, ny1 = c["box_px"]
            # Local cell y fine-check (±2 px joint shift; row snap already locked y0/y1 away from labels)
            local_dy, local_sy = 0, -1.0
            for d in range(-2, 3):
                ya, yb = ly0_r + d, ly1_r + d
                if 1 <= ya and yb < page_h - 1:
                    sc = float(gray_line[ya - 1:ya + 2, max(0, nx0 + 8):min(page_w, nx1 - 8)].mean() +
                               gray_line[yb - 1:yb + 2, max(0, nx0 + 8):min(page_w, nx1 - 8)].mean())
                    if sc > local_sy:
                        local_sy, local_dy = sc, d
            cy0 = ly0_r + (local_dy if local_sy > 0.30 else 0)
            cy1 = ly1_r + (local_dy if local_sy > 0.30 else 0)

            ya_v, yb_v = max(0, cy0 + 4), min(page_h, cy1 - 4)
            cx0 = nx0
            best_x0, best_sx0 = 0, -1.0
            for d in range(-18, 19):
                x = nx0 + d
                if 1 <= x < page_w - 1:
                    sc = float(gray_line[ya_v:yb_v, x - 1:x + 2].mean())
                    if sc > best_sx0:
                        best_sx0, best_x0 = sc, d
            if best_sx0 > 0.18:
                cx0 = nx0 + best_x0

            cx1 = nx1
            best_x1, best_sx1 = 0, -1.0
            for d in range(-18, 19):
                x = nx1 + d
                if 1 <= x < page_w - 1:
                    sc = float(gray_line[ya_v:yb_v, x - 1:x + 2].mean())
                    if sc > best_sx1:
                        best_sx1, best_x1 = sc, d
            if best_sx1 > 0.18:
                cx1 = nx1 + best_x1

            # Shift baseline(s) proportionally inside the snapped box
            if c.get("baseline_mm"):
                frac = (c["baseline_mm"][0] * 10.0 - ny0) / max(1.0, (ny1 - ny0))
                bl_y = cy0 + frac * (cy1 - cy0)
            else:
                bl_y = cy0 + 0.72 * (cy1 - cy0)

            snapped[i] = {
                "box": [int(cx0), int(cy0), int(cx1), int(cy1)],
                "baseline_y": float(bl_y),
                "dy": int(cy0 - ny0),
                "dx0": int(cx0 - nx0),
                "dx1": int(cx1 - nx1),
            }
    return snapped, row_dys


def extract_cell_ink_mask(dark, blueness, snapped_box, ov_l=5, ov_r=5, ov_t=2, ov_b=12, allow_dark_dot=False):
    """Hysteresis blue-ink extraction inside a locally snapped cell box.

    Seeds definite blue ink strictly inside the interior (inset 3 px from snapped border),
    grows into connected darker pixels (preserves thin JPEG 4:2:0 blue strokes while blocking
    neutral-gray B&W printed borders), and allows strong blue overshoot only if anchored inside.
    """
    H, W = dark.shape
    x0, y0, x1, y1 = snapped_box
    rx0 = max(0, x0 - ov_l)
    ry0 = max(0, y0 - ov_t)
    rx1 = min(W, x1 + ov_r)
    ry1 = min(H, y1 + ov_b)

    d_roi = dark[ry0:ry1, rx0:rx1]
    b_roi = blueness[ry0:ry1, rx0:rx1]
    rh, rw = d_roi.shape

    # Coordinates of snapped box inside ROI
    ix0, iy0 = x0 - rx0, y0 - ry0
    ix1, iy1 = x1 - rx0, y1 - ry0

    interior = np.zeros((rh, rw), dtype=bool)
    interior[max(0, iy0 + 3):min(rh, iy1 - 3), max(0, ix0 + 3):min(rw, ix1 - 3)] = True

    # Border band +-3 px around snapped printed box edges
    border_band = np.zeros((rh, rw), dtype=bool)
    for bx in (ix0, ix1):
        border_band[:, max(0, bx - 3):min(rw, bx + 4)] = True
    for by in (iy0, iy1):
        border_band[max(0, by - 3):min(rh, by + 4), :] = True

    overshoot = np.zeros((rh, rw), dtype=bool)
    overshoot[:max(0, iy0 - 3), :] = True
    overshoot[min(rh, iy1 + 4):, :] = True
    overshoot[:, :max(0, ix0 - 3)] = True
    overshoot[:, min(rw, ix1 + 4):] = True

    # Definite blue seeds inside interior; dark-dot seed ONLY for tiny punctuation cells
    # (prevents printed black word labels from ever being picked up when a row shifts slightly).
    if allow_dark_dot:
        deep_int = np.zeros((rh, rw), dtype=bool)
        deep_int[max(0, iy0 + 10):min(rh, iy1 - 10), max(0, ix0 + 10):min(rw, ix1 - 10)] = True
        seed_int = (interior & (b_roi > 0.028) & (d_roi > 0.18)) | (deep_int & (d_roi > 0.45))
        cand_int = interior & (d_roi > 0.12) & ((b_roi > 0.005) | (deep_int & (d_roi > 0.40)))
    else:
        seed_int = interior & (b_roi > 0.028) & (d_roi > 0.18)
        cand_int = interior & (d_roi > 0.12) & (b_roi > 0.005)

    strong_blue = (b_roi > 0.032) & (d_roi > 0.22)
    cand = cand_int | ((border_band | overshoot) & strong_blue)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    keep = np.zeros((rh, rw), dtype=np.uint8)
    if num > 1:
        # Vectorized seed lookup per component
        seed_labels = np.unique(labels[seed_int])
        seed_labels = seed_labels[seed_labels > 0]
        if len(seed_labels) > 0:
            lut = np.zeros(num, dtype=np.uint8)
            for lid in seed_labels:
                area = stats[lid, cv2.CC_STAT_AREA]
                if area < 5:
                    continue
                lut[lid] = 1
            keep = lut[labels]

    # Return mask and ROI origin
    return keep, (rx0, ry0, rx1, ry1)


def measure_stroke_width(bin_mask):
    """Estimate pen stroke width (px) via Euclidean distance transform median (calibrated to line widths)."""
    if bin_mask.sum() < 12:
        return 0.0
    dist = cv2.distanceTransform((bin_mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    vals = dist[bin_mask > 0]
    # 55th percentile of interior DT * 2 matches actual drawn line width cleanly
    return float(2.0 * np.percentile(vals, 55))


def build_rgba_crop(norm_bgr, dark, mask_roi, roi_coords, gain, tight_pad=2):
    """Convert extracted mask ROI into a tightly cropped RGBA numpy array matched to v1 ink."""
    ys, xs = np.where(mask_roi > 0)
    if len(xs) == 0:
        return None, None
    rx0, ry0, rx1, ry1 = roi_coords
    x0, x1 = max(0, int(xs.min()) - tight_pad), min(mask_roi.shape[1], int(xs.max()) + 1 + tight_pad)
    y0, y1 = max(0, int(ys.min()) - tight_pad), min(mask_roi.shape[0], int(ys.max()) + 1 + tight_pad)

    sub_bgr = norm_bgr[ry0 + y0:ry0 + y1, rx0 + x0:rx0 + x1]
    sub_dark = dark[ry0 + y0:ry0 + y1, rx0 + x0:rx0 + x1]
    sub_m = mask_roi[y0:y1, x0:x1].astype(np.float32)

    # Soft anti-aliased edge dilation matching v1's soft ballpoint feathering
    soft_m = cv2.GaussianBlur(np.clip(sub_m, 0.0, 1.0), (3, 3), 0.55)
    alpha = np.clip((sub_dark - 0.095) / (0.36 - 0.095), 0.0, 1.0) ** 0.88
    alpha = np.clip(alpha * np.maximum(sub_m, soft_m), 0.0, 1.0)

    rgb = sub_bgr[:, :, ::-1] * 255.0
    rgb_cal = np.clip(255.0 - (255.0 - rgb) * gain, 0.0, 255.0)
    rgba = np.dstack([rgb_cal, alpha * 255.0]).astype(np.uint8)
    # Global warped bounding box of the crop
    gbox = (rx0 + x0, ry0 + y0, rx0 + x1, ry0 + y1)
    return rgba, gbox


def trim_horizontal_leads(rgba):
    """Trim long straight horizontal wire leads from resistor/inductor bodies, keeping 4px stubs."""
    alpha = rgba[:, :, 3] > 35
    h, w = alpha.shape
    if w < 30 or h < 8:
        return rgba, [0, 0, w, h], 0.5
    col_span = np.zeros(w, dtype=np.float32)
    col_mid = np.zeros(w, dtype=np.float32)
    for x in range(w):
        ys = np.where(alpha[:, x])[0]
        if len(ys) > 0:
            col_span[x] = float(ys.max() - ys.min() + 1)
            col_mid[x] = float(0.5 * (ys.min() + ys.max()))
    nonzero = col_span[col_span > 0]
    if len(nonzero) == 0:
        return rgba, [0, 0, w, h], 0.5
    lead_h = float(np.percentile(nonzero, 22))
    body_cols = np.where(col_span > max(lead_h * 1.9, 10.0))[0]
    if len(body_cols) < 10:
        return rgba, [0, 0, w, h], float(np.median(col_mid[col_span > 0]) / h)
    bx0 = max(0, int(body_cols.min()) - 4)
    bx1 = min(w, int(body_cols.max()) + 5)
    cropped = rgba[:, bx0:bx1]
    ys_all = np.where(cropped[:, :, 3] > 35)[0]
    by0 = max(0, int(ys_all.min()) - 2)
    by1 = min(h, int(ys_all.max()) + 3)
    cropped = cropped[by0:by1, :]
    # Terminal y center measured on left/right stubs (relative to cropped height)
    stub_ys = []
    for x in list(range(min(6, cropped.shape[1]))) + list(range(max(0, cropped.shape[1] - 6), cropped.shape[1])):
        ys = np.where(cropped[:, x, 3] > 35)[0]
        if len(ys) > 0:
            stub_ys.append(float(ys.mean()))
    term_y_frac = float(np.median(stub_ys) / cropped.shape[0]) if stub_ys else 0.5
    return cropped, [bx0, by0, bx1, by1], round(term_y_frac, 4)


def measure_inner_box_frac(rgba):
    """Measure the inner clear rectangle inside a hand-drawn box as normalized [ix0, iy0, ix1, iy1]."""
    alpha = rgba[:, :, 3] > 50
    h, w = alpha.shape
    # Find dominant horizontal border bands near top & bottom, and vertical near left & right
    row_d = alpha.mean(axis=1)
    col_d = alpha.mean(axis=0)
    top_band = np.where(row_d[:max(4, int(h * 0.30))] > 0.35)[0]
    bot_band = np.where(row_d[int(h * 0.70):] > 0.35)[0] + int(h * 0.70)
    l_band = np.where(col_d[:max(4, int(w * 0.25))] > 0.35)[0]
    r_band = np.where(col_d[int(w * 0.75):] > 0.35)[0] + int(w * 0.75)

    iy0 = (int(top_band.max()) + 2) if len(top_band) else int(h * 0.08)
    iy1 = (int(bot_band.min()) - 2) if len(bot_band) else int(h * 0.92)
    ix0 = (int(l_band.max()) + 2) if len(l_band) else int(w * 0.05)
    ix1 = (int(r_band.min()) - 2) if len(r_band) else int(w * 0.95)
    return [round(ix0 / w, 4), round(iy0 / h, 4), round(ix1 / w, 4), round(iy1 / h, 4)]


def extract_tremor_samples(rgba_list, n_samples=128):
    """Extract detrended centerline dy(u) and normalized pressure dp(u) from drawn straight lines."""
    dys = []
    dps = []
    for rgba in rgba_list:
        alpha = rgba[:, :, 3].astype(np.float32) / 255.0
        h, w = alpha.shape
        if w < 120:
            continue
        xs_valid, ys_c, ps = [], [], []
        for x in range(w):
            col = alpha[:, x]
            s = float(col.sum())
            if s > 0.4:
                yc = float((np.arange(h) * col).sum() / s)
                xs_valid.append(x)
                ys_c.append(yc)
                ps.append(s)
        if len(xs_valid) < 80:
            continue
        xv = np.array(xs_valid, dtype=np.float64)
        yv = np.array(ys_c, dtype=np.float64)
        pv = np.array(ps, dtype=np.float64)
        # Detrend linear slope so only genuine wrist tremor/bow remains
        coef = np.polyfit(xv, yv, 1)
        det = yv - np.polyval(coef, xv)
        # Smooth out 1-px quantization while preserving wrist sway
        det_s = cv2.GaussianBlur(det.reshape(1, -1).astype(np.float32), (1, 15), 2.5).ravel()
        # Normalize pressure around 1.0 (clamped 0.85..1.12)
        p_med = max(1e-3, float(np.median(pv)))
        dp = np.clip(pv / p_med, 0.85, 1.12)
        dp_s = cv2.GaussianBlur(dp.reshape(1, -1).astype(np.float32), (1, 15), 2.5).ravel()

        u_src = np.linspace(0.0, 1.0, len(det_s))
        u_dst = np.linspace(0.0, 1.0, n_samples)
        dys.append([round(float(v), 3) for v in np.interp(u_dst, u_src, det_s)])
        dps.append([round(float(v), 4) for v in np.interp(u_dst, u_src, dp_s)])
    return {"n_samples": n_samples, "dy_px": dys, "dp_mul": dps}


def analyze_calibration_sample(mask_roi, dark, roi_coords):
    """Dynamically segment calibration_sample into its 3 actual written lines via row projection."""
    rx0, ry0, _, _ = roi_coords
    row_proj = mask_roi.sum(axis=1)
    # Find contiguous line bands separating the 3 calibration lines cleanly across valleys
    active = row_proj > 72
    bands = []
    in_b = False
    start = 0
    for y, val in enumerate(active):
        if val and not in_b:
            start, in_b = y, True
        elif not val and in_b:
            if y - start >= 24:
                bands.append((start, y))
            in_b = False
    if in_b and len(active) - start >= 24:
        bands.append((start, len(active)))

    # Merge only tiny splits (< 8 px) inside a single line
    merged = []
    for a, b in bands:
        if merged and (a - merged[-1][1]) < 8:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))

    slopes = []
    line_heights = []
    char_gaps = []
    word_gaps = []
    for y0, y1 in merged:
        sub = mask_roi[y0:y1, :]
        line_heights.append(int(y1 - y0))
        # Fit slope of vertical centroids across horizontal chunks
        xs_c, ys_c = [], []
        col_sum = sub.sum(axis=0)
        for x in range(sub.shape[1]):
            if col_sum[x] > 0:
                ys = np.where(sub[:, x] > 0)[0]
                xs_c.append(x)
                ys_c.append(float(ys.mean()))
        if len(xs_c) > 60:
            slope, _ = np.polyfit(xs_c, ys_c, 1)
            slopes.append(round(float(slope * 1000.0), 3))  # px per 1000 px

        # Measure horizontal whitespace runs between ink columns
        has_ink = col_sum > 0
        runs = []
        in_gap = False
        gs = 0
        first_ink = int(np.argmax(has_ink)) if np.any(has_ink) else 0
        last_ink = len(has_ink) - 1 - int(np.argmax(has_ink[::-1])) if np.any(has_ink) else 0
        for x in range(first_ink, last_ink + 1):
            if not has_ink[x] and not in_gap:
                gs, in_gap = x, True
            elif has_ink[x] and in_gap:
                runs.append(x - gs)
                in_gap = False
        for g in runs:
            if g >= 18:
                word_gaps.append(g)
            elif g >= 2:
                char_gaps.append(g)

    sw = measure_stroke_width(mask_roi)
    med_h = float(np.median(line_heights)) if line_heights else 60.0
    return {
        "detected_lines": len(merged),
        "line_bands_y": [[int(a), int(b)] for a, b in merged],
        "median_stroke_width_254dpi": round(sw, 2),
        "line_slopes_px_per_1000": slopes,
        "median_line_height_px": round(med_h, 1),
        "avg_word_gap_ratio": round(float(np.median(word_gaps) / med_h), 3) if word_gaps else 0.42,
        "avg_char_gap_ratio": round(float(np.median(char_gaps) / med_h), 3) if char_gaps else 0.08,
        "target_v1_median_dark": TARGET_V1_MEDIAN_DARK,
    }


def make_checker(h, w, c1=(248, 248, 248), c2=(228, 228, 228), tile=10):
    yy, xx = np.indices((h, w))
    chk = ((yy // tile) + (xx // tile)) % 2 == 0
    bg = np.empty((h, w, 3), dtype=np.uint8)
    bg[chk] = c1
    bg[~chk] = c2
    return bg


def composite_on_bg(bg, rgba, x, y):
    H, W = bg.shape[:2]
    gh, gw = rgba.shape[:2]
    x1, y1 = min(W, x + gw), min(H, y + gh)
    if x1 <= x or y1 <= y:
        return
    patch = bg[y:y1, x:x1].astype(np.float32)
    g = rgba[:y1 - y, :x1 - x].astype(np.float32)
    a = g[:, :, 3:4] / 255.0
    # Multiply on white-ish checker for true ink appearance
    out = patch * (1.0 - a) + (patch / 255.0 * g[:, :, :3] / 255.0 * 255.0) * a
    bg[y:y1, x:x1] = np.clip(out, 0, 255).astype(np.uint8)


def save_glyph_atlas(entries, out_path):
    """Render compact QA atlas of extracted glyphs grouped by key."""
    cell_w, cell_h = 84, 88
    by_key = {}
    for ch, rgba, meta in entries:
        by_key.setdefault(ch, []).append((rgba, meta))
    keys = sorted(by_key.keys())
    max_v = max((len(v) for v in by_key.values()), default=1)
    cols = min(14, max_v + 1)
    rows_needed = 0
    layout = []
    for k in keys:
        vs = by_key[k]
        r_count = math.ceil(len(vs) / (cols - 1))
        layout.append((k, vs, rows_needed, r_count))
        rows_needed += r_count
    canvas = np.full((max(100, rows_needed * cell_h + 24), cols * cell_w + 20, 3), 252, dtype=np.uint8)
    for k, vs, r0, _ in layout:
        for idx, (rgba, meta) in enumerate(vs):
            rr = r0 + idx // (cols - 1)
            cc = 1 + idx % (cols - 1)
            cx0, cy0 = 10 + cc * cell_w, 12 + rr * cell_h
            # Key label on col 0
            if idx % (cols - 1) == 0:
                lbl = safe_key(k) if len(k) > 1 or ord(k) > 127 else k
                cv2.putText(canvas, lbl[:10], (10, cy0 + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 80, 50), 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (cx0 + 2, cy0 + 2), (cx0 + cell_w - 2, cy0 + cell_h - 2), (225, 225, 230), 1)
            # Fit inside 72x72
            gh, gw = rgba.shape[:2]
            sc = min(68.0 / max(1, gw), 64.0 / max(1, gh), 1.35)
            nw, nh = max(2, int(gw * sc)), max(2, int(gh * sc))
            rs = cv2.resize(rgba, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
            ox = cx0 + (cell_w - nw) // 2
            oy = cy0 + (cell_h - nh) // 2 - 4
            composite_on_bg(canvas, rs, ox, oy)
            # Red baseline guide
            bl_y = int(round(oy + meta["baseline_offset"] * sc))
            if cy0 + 2 <= bl_y < cy0 + cell_h - 14:
                cv2.line(canvas, (cx0 + 5, bl_y), (cx0 + cell_w - 5, bl_y), (180, 180, 240), 1)
            # Index + stroke width tag
            cv2.putText(canvas, f"#{meta['cell']} {meta['stroke_width']:.1f}", (cx0 + 4, cy0 + cell_h - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.30, (110, 110, 120), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, canvas)


def save_shapes_atlas(shapes_list, out_path):
    """Render QA atlas of extracted shapes with inner cavity box & usability flag."""
    cols = 4
    cw, ch = 420, 190
    rows = math.ceil(len(shapes_list) / cols)
    canvas = np.full((rows * ch + 20, cols * cw + 20, 3), 252, dtype=np.uint8)
    for i, (key, rgba, meta) in enumerate(shapes_list):
        r, c = i // cols, i % cols
        x0, y0 = 10 + c * cw, 10 + r * ch
        col_b = (120, 200, 120) if meta.get("usable", True) else (120, 120, 220)
        cv2.rectangle(canvas, (x0 + 3, y0 + 3), (x0 + cw - 3, y0 + ch - 3), col_b, 2)
        gh, gw = rgba.shape[:2]
        sc = min((cw - 36) / max(1, gw), (ch - 52) / max(1, gh), 1.6)
        nw, nh = max(2, int(gw * sc)), max(2, int(gh * sc))
        rs = cv2.resize(rgba, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
        ox = x0 + (cw - nw) // 2
        oy = y0 + 28 + (ch - 54 - nh) // 2
        composite_on_bg(canvas, rs, ox, oy)
        if "inner_box_frac" in meta:
            ix0, iy0, ix1, iy1 = meta["inner_box_frac"]
            cv2.rectangle(canvas, (int(ox + ix0 * nw), int(oy + iy0 * nh)),
                          (int(ox + ix1 * nw), int(oy + iy1 * nh)), (0, 165, 255), 1)
        tag = f"{key} ({gw}x{gh}) sw={meta['stroke_width']:.1f}" + ("" if meta.get("usable", True) else " [SKIP]")
        cv2.putText(canvas, tag, (x0 + 10, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 30, 40), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, canvas)


def save_ligatures_atlas(ligs_list, out_path):
    """Render QA atlas of extracted ligatures with red baseline & match_token."""
    cols = 4
    cw, ch = 360, 125
    rows = math.ceil(len(ligs_list) / cols)
    canvas = np.full((rows * ch + 20, cols * cw + 20, 3), 252, dtype=np.uint8)
    for i, (key, rgba, meta) in enumerate(ligs_list):
        r, c = i // cols, i % cols
        x0, y0 = 10 + c * cw, 10 + r * ch
        cv2.rectangle(canvas, (x0 + 3, y0 + 3), (x0 + cw - 3, y0 + ch - 3), (210, 210, 220), 1)
        gh, gw = rgba.shape[:2]
        sc = min((cw - 30) / max(1, gw), (ch - 48) / max(1, gh), 1.35)
        nw, nh = max(2, int(gw * sc)), max(2, int(gh * sc))
        rs = cv2.resize(rgba, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
        ox = x0 + (cw - nw) // 2
        oy = y0 + 28 + (ch - 46 - nh) // 2
        composite_on_bg(canvas, rs, ox, oy)
        bl_y = int(round(oy + meta["baseline_offset"] * sc))
        cv2.line(canvas, (x0 + 10, bl_y), (x0 + cw - 10, bl_y), (140, 140, 240), 1)
        mt = meta.get("match_token")
        tag = f"{key} #{meta['cell']} -> {mt!r} bh={meta['body_h']:.0f}"
        cv2.putText(canvas, tag, (x0 + 8, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.43,
                    (25, 95, 50) if mt else (110, 110, 120), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, canvas)


def main():
    parser = argparse.ArgumentParser(
        description="Extract glyphs, shapes, tremor profiles, ligatures & calibration from the 5-page capture template."
    )
    parser.add_argument(
        "--fresh", action="store_true",
        help="Start clean for a new user: wipe all existing glyphs and ignore extract_overrides.json."
    )
    parser.add_argument(
        "--input-dir", default=CAPTURE_DIR,
        help="Directory containing the 5 photographed template pages (.jpg/.jpeg/.png). Defaults to assets/capture_v1."
    )
    args = parser.parse_args()
    ov = load_overrides(OVERRIDES_PATH, fresh=args.fresh)
    preserve_v1 = ov["preserve_v1"]
    skip_cells = ov["skip_cells"]
    unusable_shapes = ov["unusable_shapes"]
    lig_match_map = ov["lig_match_token"]
    remap_circ_res_v = ov["remap_circ_res_v_to_h"]
    rotate_h_to_v = ov["rotate_horiz_to_vert_components"]
    remap_ar_sec = ov["remap_ar_sec_to_ar_name"]
    overshoot_overrides = ov["cell_overshoot_overrides"]
    keep_largest_cc = ov["keep_largest_cc_cells"]
    crop_left_frac = ov["crop_left_frac_by_key"]
    strip_bottom_px = ov["strip_bottom_px_cells"]
    input_dir = os.path.abspath(args.input_dir)

    os.makedirs(GLYPH_DIR, exist_ok=True)
    os.makedirs(SHAPE_DIR, exist_ok=True)
    os.makedirs(LIG_DIR, exist_ok=True)
    os.makedirs(QA_DIR, exist_ok=True)

    tm = json.load(open(TEMPLATE_MANIFEST, encoding="utf-8"))
    pages_by_num = {p["page"]: p for p in tm["pages"]}

    # Clean previous extracted shape/ligature outputs (idempotent!)
    for d in (SHAPE_DIR, LIG_DIR):
        for fn in os.listdir(d):
            fp = os.path.join(d, fn)
            if os.path.isfile(fp) and not fn.startswith("."):
                os.remove(fp)

    glyph_manifest_path = os.path.join(GLYPH_DIR, "manifest.json")
    merged_glyphs = {}
    v1_count = 0
    if args.fresh or not preserve_v1:
        for fn in os.listdir(GLYPH_DIR):
            if fn.endswith(".png") or fn == "manifest.json":
                fp = os.path.join(GLYPH_DIR, fn)
                if os.path.isfile(fp):
                    os.remove(fp)
        mode_lbl = "fresh (--fresh)" if args.fresh else "clean (no extract_overrides.json)"
        print(f"Extraction mode: {mode_lbl} — cleared previous glyphs.")
    else:
        orig_manifest = json.load(open(glyph_manifest_path, encoding="utf-8")) if os.path.isfile(glyph_manifest_path) else {}
        for ch, metas in orig_manifest.items():
            kept = []
            for m in metas:
                if m.get("source") == "template_v1":
                    old_p = os.path.join(GLYPH_DIR, m["file"])
                    if os.path.exists(old_p):
                        os.remove(old_p)
                    continue
                m = dict(m)
                m.setdefault("source", "v1")
                kept.append(m)
                v1_count += 1
            if kept:
                merged_glyphs[ch] = kept
        for fn in os.listdir(GLYPH_DIR):
            if fn.startswith("tpl_") and fn.endswith(".png"):
                os.remove(os.path.join(GLYPH_DIR, fn))
        print(f"Extraction mode: overrides ({os.path.basename(ov['loaded_from'])}) — preserved {v1_count} v1 glyphs across {len(merged_glyphs)} keys.")

    # Step 1: Identify & rectify all 5 photos (.jpg/.jpeg/.png, case-insensitive)
    valid_exts = {".jpg", ".jpeg", ".png"}
    photos = sorted(
        os.path.join(input_dir, fn)
        for fn in os.listdir(input_dir)
        if os.path.splitext(fn)[1].lower() in valid_exts and os.path.isfile(os.path.join(input_dir, fn))
    )
    rectified = {}
    for path in photos:
        img = cv2.imread(path)
        if img is None:
            raise RuntimeError(f"Could not read image: {path}")
        warped, pid, bmeans, quad, omean, hdark = rectify_and_identify(img)
        print(f"  {os.path.basename(path)} -> Page {pid} (bits={bmeans}, orient={omean:.1f}, hdr={hdark:.2f})")
        if pid not in pages_by_num:
            raise RuntimeError(f"Decoded invalid page ID {pid} from {path}")
        rectified[pid] = warped

    if sorted(rectified.keys()) != [1, 2, 3, 4, 5]:
        raise RuntimeError(f"Expected pages 1..5 in {input_dir}, got {sorted(rectified.keys())}")

    new_glyph_qa = []
    shapes_manifest = {}
    shapes_qa = []
    ligs_manifest = {}
    ligs_qa = []
    long_line_rgbas = []
    cal_profile = {}
    tpl_glyph_idx = {}
    shape_idx = {}
    lig_idx = {}
    horiz_trimmed_for_rot = []

    for pid in range(1, 6):
        warped = rectified[pid]
        norm_bgr, dark, blueness, gray_line = normalize_sheet(warped)
        cells = pages_by_num[pid]["cells"]
        snapped, row_dys = snap_cells_to_grid(cells, gray_line)
        print(f"\nPage {pid}: snapped {len(cells)} cells | row dy range=[{min(row_dys)}, {max(row_dys)}] px")

        # Save grid overlay QA
        ov_img = warped.copy()
        for ci, sn in enumerate(snapped):
            x0, y0, x1, y1 = sn["box"]
            col = (0, 0, 255) if (pid, ci) in skip_cells else (0, 180, 0)
            cv2.rectangle(ov_img, (x0, y0), (x1, y1), col, 2)
            by = int(round(sn["baseline_y"]))
            cv2.line(ov_img, (x0 + 4, by), (x1 - 4, by), (255, 160, 0), 1)
        cv2.imwrite(os.path.join(QA_DIR, f"qa_grid_overlay_p{pid}.jpg"), ov_img, [cv2.IMWRITE_JPEG_QUALITY, 86])

        # First pass: extract raw masks & measure page median ink darkness for calibration
        extracted = []
        page_lums = []
        for ci, c in enumerate(cells):
            if (pid, ci) in skip_cells:
                continue
            key = c["key"]
            cat = c["category"]
            sn = snapped[ci]
            # Overshoot rules
            ov_l, ov_r, ov_t, ov_b = 5, 5, 2, 12
            if pid == 5:
                ov_t = 0
            elif cat in ("shape_line", "shape_box"):
                ov_l, ov_r, ov_t, ov_b = 0, 0, 0, 0
            cell_key = f"{pid}:{ci}"
            if cell_key in overshoot_overrides:
                oo = overshoot_overrides[cell_key]
                ov_l = oo.get("ov_l", ov_l)
                ov_r = oo.get("ov_r", ov_r)
                ov_t = oo.get("ov_t", ov_t)
                ov_b = oo.get("ov_b", ov_b)

            allow_dot = (cat == "symbol" and key in (".", "'", ":", ";", ",", "!", "?", "°"))
            mask_roi, roi_coords = extract_cell_ink_mask(
                dark, blueness, sn["box"], ov_l, ov_r, ov_t, ov_b, allow_dark_dot=allow_dot
            )

            # Optional per-capture cleanup rules from extract_overrides.json
            if (pid, ci) in keep_largest_cc:
                num, lbls, st, _ = cv2.connectedComponentsWithStats(mask_roi, 8)
                if num > 2:
                    best_l = max(range(1, num), key=lambda l: st[l, cv2.CC_STAT_AREA])
                    mask_roi = (lbls == best_l).astype(np.uint8)
            pk = f"{pid}:{key}"
            if pk in crop_left_frac:
                rx0, _, _, _ = roi_coords
                mid_x = int(sn["box"][0] + (sn["box"][2] - sn["box"][0]) * float(crop_left_frac[pk])) - rx0
                mask_roi[:, :max(0, mid_x)] = 0
            if cell_key in strip_bottom_px:
                n_px = int(strip_bottom_px[cell_key])
                mask_roi[max(0, mask_roi.shape[0] - n_px):, :] = 0

            ink_px = int(mask_roi.sum())
            if ink_px < 40 and cat in ("circuit", "shape", "shape_box", "shape_line"):
                print(f"  [auto-skip empty] P{pid}[{ci}] {key} (ink_px={ink_px})")
                continue
            if ink_px < 10:
                print(f"  [auto-skip empty] P{pid}[{ci}] {key} (ink_px={ink_px})")
                continue

            rx0, ry0, rx1, ry1 = roi_coords
            sub_bgr = norm_bgr[ry0:ry1, rx0:rx1]
            sub_lum = 0.114 * sub_bgr[:, :, 0] + 0.587 * sub_bgr[:, :, 1] + 0.299 * sub_bgr[:, :, 2]
            sel = mask_roi > 0
            if sel.any():
                page_lums.append(sub_lum[sel])
            extracted.append((ci, c, sn, mask_roi, roi_coords))

        if page_lums:
            all_lum = np.concatenate(page_lums)
            d_med = float(np.median(1.0 - all_lum))
        else:
            d_med = TARGET_V1_MEDIAN_DARK
        gain = float(np.clip(TARGET_V1_MEDIAN_DARK / max(d_med, 0.25), 0.72, 1.15))
        print(f"  Page {pid} ink calibration: raw median_dark={d_med:.3f} -> gain={gain:.3f} (target={TARGET_V1_MEDIAN_DARK})")

        # Second pass: write calibrated RGBA crops
        for ci, c, sn, mask_roi, roi_coords in extracted:
            key = c["key"]
            cat = c["category"]
            rgba, gbox = build_rgba_crop(norm_bgr, dark, mask_roi, roi_coords, gain, tight_pad=2)
            if rgba is None:
                continue
            gh, gw = rgba.shape[:2]
            sw = measure_stroke_width(rgba[:, :, 3] > 50)
            bl_off = float(sn["baseline_y"] - gbox[1])

            if pid in (1, 2, 3):
                sk = safe_key(key)
                idx = tpl_glyph_idx.get(key, 0)
                tpl_glyph_idx[key] = idx + 1
                fname = f"tpl_{sk}_{idx}.png"
                cv2.imwrite(os.path.join(GLYPH_DIR, fname), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
                box_h = max(1.0, float(sn["box"][3] - sn["box"][1]))
                meta = {
                    "file": fname,
                    "w": int(gw),
                    "h": int(gh),
                    "baseline_offset": round(bl_off, 2),
                    "baseline_ratio": round(bl_off / max(1.0, gh), 3),
                    "stroke_width": round(sw, 2),
                    "box_h": round(box_h, 1),
                    "source": "template_v1",
                    "page": pid,
                    "cell": ci,
                }
                merged_glyphs.setdefault(key, []).append(meta)
                new_glyph_qa.append((key, rgba, meta))

            elif pid == 4:
                skey = "circ_res_h" if (remap_circ_res_v and key == "circ_res_v") else key
                usable = skey not in unusable_shapes
                meta_extra = {}

                if skey in ("circ_res_h", "circ_ind_h"):
                    rgba_trim, b_box, term_y = trim_horizontal_leads(rgba)
                    sw_t = measure_stroke_width(rgba_trim[:, :, 3] > 50)
                    idx = shape_idx.get(skey, 0)
                    shape_idx[skey] = idx + 1
                    fname = f"{skey}_{idx}.png"
                    cv2.imwrite(os.path.join(SHAPE_DIR, fname), cv2.cvtColor(rgba_trim, cv2.COLOR_RGBA2BGRA))
                    meta = {
                        "file": fname, "w": int(rgba_trim.shape[1]), "h": int(rgba_trim.shape[0]),
                        "stroke_width": round(sw_t, 2), "usable": True,
                        "terminal_y_frac": term_y, "orig_body_box": b_box, "cell": ci,
                    }
                    shapes_manifest.setdefault(skey, []).append(meta)
                    shapes_qa.append((skey, rgba_trim, meta))
                    horiz_trimmed_for_rot.append((skey, rgba_trim, sw_t, term_y, fname, ci))
                    continue

                if cat == "shape_box":
                    meta_extra["inner_box_frac"] = measure_inner_box_frac(rgba)
                if skey in ("line_h_long", "line_h_med"):
                    long_line_rgbas.append(rgba)

                idx = shape_idx.get(skey, 0)
                shape_idx[skey] = idx + 1
                fname = f"{skey}_{idx}.png"
                cv2.imwrite(os.path.join(SHAPE_DIR, fname), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
                meta = {
                    "file": fname, "w": int(gw), "h": int(gh),
                    "stroke_width": round(sw, 2), "usable": usable, "cell": ci,
                    **meta_extra,
                }
                shapes_manifest.setdefault(skey, []).append(meta)
                shapes_qa.append((skey, rgba, meta))

            elif pid == 5:
                if cat == "calibration":
                    cal_profile = analyze_calibration_sample(mask_roi, dark, roi_coords)
                    cal_profile["page5_gain"] = round(gain, 3)
                    cal_profile["raw_median_dark"] = round(d_med, 3)
                    continue
                lkey = "ar_name" if (remap_ar_sec and key == "ar_sec") else key
                safe_l = LIG_SAFE_NAMES.get(lkey, lkey)
                idx = lig_idx.get(lkey, 0)
                lig_idx[lkey] = idx + 1
                fname = f"{safe_l}_{idx}.png"
                cv2.imwrite(os.path.join(LIG_DIR, fname), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
                if lkey in lig_match_map:
                    match_tok = lig_match_map[lkey]
                else:
                    match_tok = None if lkey in ("ar_name", "ar_sec", "ar_code") else lkey
                meta = {
                    "file": fname,
                    "w": int(gw),
                    "h": int(gh),
                    "baseline_offset": round(bl_off, 2),
                    "body_h": round(max(18.0, bl_off), 2),
                    "stroke_width": round(sw, 2),
                    "match_token": match_tok,
                    "cell": ci,
                }
                ligs_manifest.setdefault(lkey, []).append(meta)
                ligs_qa.append((lkey, rgba, meta))

    # Generate 90 deg CCW rotated vertical counterparts when requested or when vertical cells were left blank
    for skey, rgba_trim, sw_t, term_y, fname, ci in horiz_trimmed_for_rot:
        vkey = "circ_res_v" if skey == "circ_res_h" else "circ_ind_v"
        if rotate_h_to_v or vkey not in shapes_manifest:
            rgba_v = cv2.rotate(rgba_trim, cv2.ROTATE_90_COUNTERCLOCKWISE)
            vidx = shape_idx.get(vkey, 0)
            shape_idx[vkey] = vidx + 1
            vname = f"{vkey}_{vidx}.png"
            cv2.imwrite(os.path.join(SHAPE_DIR, vname), cv2.cvtColor(rgba_v, cv2.COLOR_RGBA2BGRA))
            vmeta = {
                "file": vname, "w": int(rgba_v.shape[1]), "h": int(rgba_v.shape[0]),
                "stroke_width": round(sw_t, 2), "usable": True,
                "terminal_x_frac": term_y, "rotated_from": fname, "cell": ci,
            }
            shapes_manifest.setdefault(vkey, []).append(vmeta)
            shapes_qa.append((vkey, rgba_v, vmeta))

    # Write manifests & tremor/calibration profiles
    with open(glyph_manifest_path, "w", encoding="utf-8") as f:
        json.dump(merged_glyphs, f, ensure_ascii=False, indent=2)
    with open(os.path.join(SHAPE_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(shapes_manifest, f, ensure_ascii=False, indent=2)
    tremor = extract_tremor_samples(long_line_rgbas, n_samples=128)
    with open(os.path.join(SHAPE_DIR, "tremor_profile.json"), "w", encoding="utf-8") as f:
        json.dump(tremor, f, ensure_ascii=False, indent=2)
    with open(os.path.join(LIG_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(ligs_manifest, f, ensure_ascii=False, indent=2)
    with open(CAL_OUT, "w", encoding="utf-8") as f:
        json.dump(cal_profile, f, ensure_ascii=False, indent=2)

    # Save QA visual atlases
    save_glyph_atlas(new_glyph_qa, os.path.join(QA_DIR, "qa_glyphs_new.png"))
    save_shapes_atlas(shapes_qa, os.path.join(QA_DIR, "qa_shapes.png"))
    save_ligatures_atlas(ligs_qa, os.path.join(QA_DIR, "qa_ligatures.png"))

    total_g = sum(len(v) for v in merged_glyphs.values())
    total_s = sum(len(v) for v in shapes_manifest.values())
    total_l = sum(len(v) for v in ligs_manifest.values())
    print("\n================ EXTRACTION SUMMARY ================")
    print(f"Overrides: {ov['loaded_from'] or 'none (clean defaults)'}")
    print(f"Glyphs   : {len(merged_glyphs)} unique keys | {total_g} total variants ({v1_count} v1 + {len(new_glyph_qa)} template_v1)")
    print(f"Shapes   : {len(shapes_manifest)} unique keys | {total_s} total variants | tremor profiles={len(tremor['dy_px'])}")
    print(f"Ligatures: {len(ligs_manifest)} unique keys | {total_l} total variants")
    print(f"Calib    : {cal_profile}")
    print(f"QA dir   : {QA_DIR}")


if __name__ == "__main__":
    main()
