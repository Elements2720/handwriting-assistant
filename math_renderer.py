from collections import deque
import json
import math
import os
import random
import re
import cv2
import numpy as np

ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
GLYPH_DIR = os.path.join(ENGINE_DIR, "glyphs")
SHAPE_DIR = os.path.join(ENGINE_DIR, "shapes")
LIG_DIR = os.path.join(ENGINE_DIR, "ligatures")
CAL_PATH = os.path.join(ENGINE_DIR, "calibration_profile.json")
TREMOR_PATH = os.path.join(SHAPE_DIR, "tremor_profile.json")

_TREMOR_PROFILE = None
if os.path.isfile(TREMOR_PATH):
    try:
        with open(TREMOR_PATH, "r", encoding="utf-8") as _f:
            _TREMOR_PROFILE = json.load(_f)
    except Exception:
        _TREMOR_PROFILE = None

# Ink palette (RGB float 0..255) matching user's real pens in ref_math.jpg / ref_fractions.jpg
RED_INK_RGB = np.array([174.0, 46.0, 62.0], dtype=np.float32)

# Character category definitions for authentic sizing & baseline alignment
X_HEIGHT = set("acemnorsuvwxz")
ASCENDERS = set("bdfhklt")
DESCENDERS_STD = set("gpqy")
TALL_DOT = set("ij")
UPPER = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
DIGITS = set("0123456789")

# Desired height multiplier relative to base_h (cap/digit height)
SYM_TARGET_H = {
    "+": 0.72,
    "-": 0.16,
    "=": 0.34,
    "×": 0.62,
    "÷": 0.68,
    "±": 0.76,
    "≈": 0.44,
    "≠": 0.68,
    "<": 0.64,
    ">": 0.64,
    "≤": 0.74,
    "≥": 0.74,
    "%": 0.88,
    "(": 1.18,
    ")": 1.18,
    "[": 1.18,
    "]": 1.18,
    "{": 1.24,
    "}": 1.24,
    "/": 1.06,
    "|": 1.14,
    "&": 0.94,
    '"': 0.28,
    "'": 0.28,
    ";": 0.62,
    ".": 0.18,
    ",": 0.36,
    ":": 0.56,
    "?": 0.96,
    "!": 0.96,
    "°": 0.34,
    "π": 0.70,
    "α": 0.64,
    "β": 0.98,
    "ω": 0.62,
    "θ": 0.88,
    "Ω": 0.52,
    "λ": 0.95,
    "τ": 0.70,
    "Δ": 0.88,
    "μ": 0.84,
    "φ": 0.92,
    "Φ": 0.92,
    "∞": 0.44,
    "σ": 0.62,
    "ρ": 0.88,
    "η": 0.88,
    "ε": 0.62,
    "ψ": 0.94,
    "∠": 0.76,
    "⊥": 0.78,
    "∥": 0.98,
    "∑": 1.22,
    "∂": 0.92,
    "√": 1.18,
    "∫": 1.48,
    "#": 0.96,
    "∴": 0.44,
    "∵": 0.44,
    "→": 0.46,
    "⇒": 0.52,
    "↔": 0.48,
}

# Desired bottom-above-baseline offset (in units of base_h, positive = lifted UP above baseline)
SYM_BASE_LIFT = {
    "+": 0.06,
    "-": 0.36,
    "=": 0.25,
    "×": 0.12,
    "÷": 0.08,
    "±": 0.04,
    "≈": 0.20,
    "≠": 0.08,
    "<": 0.10,
    ">": 0.10,
    "≤": 0.06,
    "≥": 0.06,
    "%": 0.02,
    "(": -0.14,
    ")": -0.14,
    "[": -0.14,
    "]": -0.14,
    "{": -0.16,
    "}": -0.16,
    "/": -0.10,
    "|": -0.12,
    "&": -0.02,
    '"': 0.70,
    "'": 0.70,
    ";": -0.18,
    ".": -0.02,
    ",": -0.22,
    ":": 0.04,
    "?": -0.02,
    "!": -0.02,
    "°": 0.62,
    "π": -0.02,
    "α": -0.02,
    "β": -0.14,
    "ω": 0.00,
    "θ": 0.00,
    "Ω": 0.00,
    "λ": -0.06,
    "τ": -0.04,
    "Δ": 0.00,
    "μ": -0.26,
    "φ": -0.20,
    "Φ": -0.04,
    "∞": 0.14,
    "σ": 0.00,
    "ρ": -0.24,
    "η": -0.24,
    "ε": 0.00,
    "ψ": -0.20,
    "∠": 0.00,
    "⊥": 0.00,
    "∥": -0.06,
    "∑": -0.14,
    "∂": -0.02,
    "√": -0.14,
    "∫": -0.34,
    "#": -0.02,
    "∴": 0.06,
    "∵": 0.06,
    "→": 0.20,
    "⇒": 0.18,
    "↔": 0.18,
}

# Special extra letter-specific height ratio adjustments so user's natural glyphs match harmoniously
CHAR_SCALE_OVERRIDE = {
    "a": 0.62, "c": 0.60, "e": 0.58, "m": 0.58, "n": 0.58, "o": 0.56,
    "r": 0.60, "s": 0.58, "u": 0.56, "v": 0.62, "w": 0.60, "x": 0.66, "z": 0.60,
    "b": 1.00, "d": 1.02, "f": 0.98, "h": 1.00, "k": 1.00, "l": 1.00, "t": 0.88,
    "g": 0.98, "p": 0.96, "q": 0.98, "y": 0.98,
    "i": 0.88, "j": 1.15,
}

CHAR_BASELINE_SHIFT = {
    "g": -0.34, "p": -0.34, "q": -0.34, "y": -0.30, "j": -0.28, "f": -0.14,
}

def make_ruled_paper(width=1654, height=2339, line_step=76, top_margin_y=154, seed=42):
    rng = np.random.default_rng(seed)
    # Warm natural off-white Egyptian notebook paper
    base = np.zeros((height, width, 3), dtype=np.float32)
    base[:, :, 0] = 247.0
    base[:, :, 1] = 246.0
    base[:, :, 2] = 242.0

    # Gentle low-frequency lighting/paper tone field
    gh, gw = 12, 9
    low = rng.normal(0.0, 2.2, (gh, gw)).astype(np.float32)
    low_up = cv2.resize(low, (width, height), interpolation=cv2.INTER_CUBIC)
    base += low_up[:, :, None]

    # Very subtle fine paper grain
    grain = rng.normal(0.0, 1.35, (height, width)).astype(np.float32)
    base += grain[:, :, None]
    base = np.clip(base, 225, 255)

    # Compute horizontal ruled line y-coordinates
    line_ys = []
    y = top_margin_y
    while y < height - 90:
        line_ys.append(int(y))
        y += line_step

    # Draw faint gray-blue notebook lines (slightly bolder double header rule at index 0)
    line_color = np.array([178.0, 184.0, 194.0], dtype=np.float32)
    for idx, ly in enumerate(line_ys):
        if idx == 0:
            cv2.line(base, (0, ly - 5), (width, ly - 5), (128.0, 134.0, 146.0), 2, cv2.LINE_AA)
            cv2.line(base, (0, ly + 1), (width, ly + 1), (156.0, 162.0, 172.0), 1, cv2.LINE_AA)
        else:
            alpha = 0.72 + float(rng.uniform(-0.04, 0.04))
            y_jit = int(rng.choice([0, 0, 0, 1]))
            ry = min(height - 1, ly + y_jit)
            base[ry:ry+2, :, :] = base[ry:ry+2, :, :] * (1.0 - alpha * 0.55) + line_color * (alpha * 0.55)

    return np.clip(base, 0, 255).astype(np.float32), line_ys


def multiply_blend_rgba(canvas_rgb, glyph_rgba, x, y, ink_opacity=1.0):
    """Composite RGBA glyph onto float32 RGB paper canvas using Multiply blending."""
    H, W = canvas_rgb.shape[:2]
    gh, gw = glyph_rgba.shape[:2]
    x0, y0 = int(round(x)), int(round(y))
    x1, y1 = x0 + gw, y0 + gh
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(W, x1), min(H, y1)
    if cx1 <= cx0 or cy1 <= cy0:
        return
    gx0, gy0 = cx0 - x0, cy0 - y0
    gx1, gy1 = gx0 + (cx1 - cx0), gy0 + (cy1 - cy0)

    patch = canvas_rgb[cy0:cy1, cx0:cx1]
    g_rgb = glyph_rgba[gy0:gy1, gx0:gx1, :3].astype(np.float32) / 255.0
    g_a = (glyph_rgba[gy0:gy1, gx0:gx1, 3:4].astype(np.float32) / 255.0) * ink_opacity

    # Multiply ink onto paper where alpha > 0
    mult = (patch / 255.0) * g_rgb
    out = patch * (1.0 - g_a) + (mult * 255.0) * g_a
    canvas_rgb[cy0:cy1, cx0:cx1] = np.clip(out, 0, 255)


def draw_smooth_polyline(canvas, pts, color="blue", width=2.0, rng=None, wobble=0.0, alpha_scale=0.86, closed=False):
    """Draw a continuous, silky-smooth anti-aliased ballpoint pen polyline using 4x supersampling.

    Applies ONLY smooth low-frequency wrist drift (no per-vertex random jumps or width flipping)
    and multiplies the ink onto the paper canvas with subtle low-frequency pressure variation.
    """
    if pts is None or len(pts) < 2:
        return
    if rng is None:
        rng = random.Random()

    arr = np.asarray(pts, dtype=np.float64)
    # Remove zero-length consecutive duplicates so tangents are well-defined
    keep = [0]
    for i in range(1, len(arr)):
        if math.hypot(arr[i, 0] - arr[keep[-1], 0], arr[i, 1] - arr[keep[-1], 1]) > 0.2:
            keep.append(i)
    arr = arr[keep]
    if len(arr) < 2:
        return

    # Optional smooth low-frequency continuous wrist drift along arc length
    if wobble > 0.0:
        segs = np.diff(arr, axis=0)
        seg_lens = np.hypot(segs[:, 0], segs[:, 1])
        s = np.concatenate(([0.0], np.cumsum(seg_lens)))
        total_len = float(s[-1])
        if total_len > 1.0:
            # Compute smooth vertex tangents using central differences
            tang = np.zeros_like(arr)
            if len(arr) == 2:
                d = arr[1] - arr[0]
                tang[0] = d
                tang[1] = d
            else:
                tang[0] = arr[1] - arr[0]
                tang[-1] = arr[-1] - arr[-2]
                tang[1:-1] = arr[2:] - arr[:-2]
            t_len = np.hypot(tang[:, 0], tang[:, 1])
            t_len[t_len < 1e-6] = 1.0
            nx = -tang[:, 1] / t_len
            ny = tang[:, 0] / t_len

            u = s / total_len
            ph1 = rng.uniform(0.0, 2.0 * math.pi)
            ph2 = rng.uniform(0.0, 2.0 * math.pi)
            # Slow organic sinusoids over arc length (1–2 gentle waves total, zero high-freq jitter)
            f1 = max(0.7, min(3.2, total_len / rng.uniform(260.0, 420.0)))
            f2 = f1 * rng.uniform(1.6, 2.3)
            env = np.sin(np.pi * u) ** 0.45 if not closed else np.ones_like(u)
            drift = wobble * env * (
                0.70 * np.sin(2.0 * np.pi * f1 * u + ph1)
                + 0.30 * np.sin(2.0 * np.pi * f2 * u + ph2)
            )
            if _TREMOR_PROFILE and _TREMOR_PROFILE.get("dy_px"):
                prof = np.asarray(rng.choice(_TREMOR_PROFILE["dy_px"]), dtype=np.float64)
                if len(prof) >= 16:
                    # Avoid circular np.roll wrap seams: optional flip + contiguous sub-slice + Gaussian smoothing
                    if rng.random() < 0.5:
                        prof = prof[::-1]
                    sub_len = max(32, min(len(prof), int(len(prof) * rng.uniform(0.65, 1.0))))
                    if len(prof) > sub_len:
                        st = rng.randint(0, len(prof) - sub_len)
                        prof = prof[st:st + sub_len]
                    k = np.exp(-0.5 * (np.arange(-6, 7) / 2.2) ** 2)
                    k /= k.sum()
                    prof_s = np.convolve(np.pad(prof, 6, mode="edge"), k, mode="valid")
                    prof_s = prof_s - float(np.mean(prof_s))
                    p_std = float(np.std(prof_s))
                    if p_std > 1e-4:
                        prof_n = prof_s / (p_std * 2.2)
                        real_d = np.interp(u, np.linspace(0.0, 1.0, len(prof_n)), prof_n)
                        drift = 0.55 * drift + 0.45 * (wobble * env * np.clip(real_d, -1.5, 1.5))
            arr = arr.copy()
            arr[:, 0] += nx * drift
            arr[:, 1] += ny * drift

    H, W = canvas.shape[:2]
    pad = int(math.ceil(width)) + 5
    bx0 = max(0, int(math.floor(arr[:, 0].min())) - pad)
    by0 = max(0, int(math.floor(arr[:, 1].min())) - pad)
    bx1 = min(W, int(math.ceil(arr[:, 0].max())) + pad)
    by1 = min(H, int(math.ceil(arr[:, 1].max())) + pad)
    bw, bh = bx1 - bx0, by1 - by0
    if bw <= 1 or bh <= 1:
        return

    # 4x supersampled single-pass polyline avoids beads, joint darkening, and stair-stepping
    SS = 4
    # Guard against unexpectedly giant bounding boxes
    if bw * bh * SS * SS > 80_000_000:
        SS = 2

    mask_hi = np.zeros((bh * SS, bw * SS), dtype=np.uint8)
    pts_hi = np.round((arr - np.array([bx0, by0])) * SS).astype(np.int32).reshape((-1, 1, 2))
    thick_hi = max(1, int(round(width * SS)))
    cv2.polylines(mask_hi, [pts_hi], isClosed=closed, color=255, thickness=thick_hi, lineType=cv2.LINE_AA)

    mask = cv2.resize(mask_hi, (bw, bh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

    # Gentle low-frequency pressure modulation (NO per-pixel random speckle)
    np_rng = np.random.default_rng(rng.randint(0, 10**9))
    gh = max(2, min(16, int(math.ceil(bh / 56.0)) + 1))
    gw = max(2, min(16, int(math.ceil(bw / 56.0)) + 1))
    p_grid = np_rng.uniform(0.90, 1.00, (gh, gw)).astype(np.float32)
    pressure = cv2.resize(p_grid, (bw, bh), interpolation=cv2.INTER_CUBIC)
    mask = np.clip(mask * alpha_scale * pressure, 0.0, 1.0)

    if color == "red":
        ink_rgb = RED_INK_RGB
    else:
        ink_rgb = np.array([34.0, 38.0, 74.0], dtype=np.float32)  # authentic dark blue Bic ink

    patch = canvas[by0:by1, bx0:bx1]
    m3 = mask[:, :, None]
    mult = (patch / 255.0) * (ink_rgb[None, None, :] / 255.0) * 255.0
    canvas[by0:by1, bx0:bx1] = np.clip(patch * (1.0 - m3) + mult * m3, 0, 255)


def draw_hand_stroke(canvas, p0, p1, color="blue", width=2.0, rng=None, wobble=0.95, alpha_scale=0.86):
    """Draw a smooth, gently bowed organic ballpoint pen line using Multiply blending."""
    if rng is None:
        rng = random.Random()
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 0.8:
        return

    nx, ny = -(y1 - y0) / dist, (x1 - x0) / dist
    n_pts = max(8, int(math.ceil(dist / 6.0)))
    # Smooth low-frequency wrist arc: single gentle bow + faint secondary curve
    bow = rng.uniform(-1.0, 1.0) * wobble
    wave2 = rng.uniform(-0.35, 0.35) * wobble
    ph = rng.uniform(0.0, 2.0 * math.pi)
    pts = []
    for i in range(n_pts + 1):
        t = i / n_pts
        bx = x0 + (x1 - x0) * t
        by = y0 + (y1 - y0) * t
        env = math.sin(math.pi * t)
        off = env * (bow + wave2 * math.sin(2.0 * math.pi * t + ph))
        pts.append((bx + nx * off, by + ny * off))
    draw_smooth_polyline(canvas, pts, color=color, width=width, rng=rng, wobble=wobble * 0.40, alpha_scale=alpha_scale)


def draw_hand_box(canvas, x0, y0, x1, y1, color="blue", width=1.75, rng=None):
    """Draw a clean, slightly imperfect freehand rectangular box matching student's habit."""
    if rng is None:
        rng = random.Random()
    # Subtle corner tilt/imperfection (smaller & cleaner than v1)
    j = lambda s=2.0: rng.uniform(-s, s)
    tl = (x0 + j(1.8), y0 + j(1.6))
    tr = (x1 + j(1.8), y0 + j(1.8))
    br = (x1 + j(1.8), y1 + j(1.6))
    bl = (x0 + j(1.8), y1 + j(1.8))
    draw_hand_stroke(canvas, (tl[0] - rng.uniform(0, 1.8), tl[1]), (tr[0] + rng.uniform(0, 2.2), tr[1]), color, width, rng, wobble=1.0, alpha_scale=0.80)
    draw_hand_stroke(canvas, (tr[0], tr[1] - rng.uniform(0, 1.4)), (br[0], br[1] + rng.uniform(0, 1.8)), color, width, rng, wobble=0.9, alpha_scale=0.78)
    draw_hand_stroke(canvas, (br[0] + rng.uniform(0, 1.8), br[1]), (bl[0] - rng.uniform(0, 1.8), bl[1]), color, width, rng, wobble=1.0, alpha_scale=0.80)
    draw_hand_stroke(canvas, (bl[0], bl[1] + rng.uniform(0, 1.4)), (tl[0], tl[1] - rng.uniform(0, 1.8)), color, width, rng, wobble=0.9, alpha_scale=0.78)


def recolor_ink_rgba(rgba, color="blue", rng=None):
    """Recolor an RGBA glyph/ligature/shape crop to matching authentic blue or red ballpoint ink."""
    if rng is None:
        rng = random.Random()
    out = rgba.astype(np.float32)
    if color == "red":
        lum = (0.299 * out[:, :, 0] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 2]) / 255.0
        dark = np.clip(1.0 - lum, 0.0, 1.0)
        r_tint = RED_INK_RGB + rng.uniform(-8, 8)
        for c_i in range(3):
            out[:, :, c_i] = np.clip(255.0 - dark * (255.0 - r_tint[c_i]) * 1.38, 0, 255)
    else:
        tint = rng.uniform(0.96, 1.08)
        out[:, :, 0] = np.clip(255.0 - (255.0 - out[:, :, 0]) * tint * 1.16, 0, 255)
        out[:, :, 1] = np.clip(255.0 - (255.0 - out[:, :, 1]) * tint * 1.16, 0, 255)
        out[:, :, 2] = np.clip(255.0 - (255.0 - out[:, :, 2]) * tint * 1.24, 0, 255)
        out[:, :, 3] = np.clip(out[:, :, 3] * 1.15, 0, 255)
    return np.clip(out, 0, 255)


class LigatureBank:
    """Loads real connected handwritten word/label ligatures with strict case-exact matching."""
    def __init__(self, lig_dir=LIG_DIR):
        self.cache = {}       # raw key -> [(rgba, meta), ...]
        self.by_token = {}    # exact match_token -> [(rgba, meta), ...]
        self.recent = {}
        manifest_p = os.path.join(lig_dir, "manifest.json")
        if not os.path.isfile(manifest_p):
            return
        with open(manifest_p, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        for key, metas in manifest.items():
            for m in metas:
                fp = os.path.join(lig_dir, m["file"])
                bgra = cv2.imread(fp, cv2.IMREAD_UNCHANGED)
                if bgra is None:
                    continue
                rgba = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA)
                self.cache.setdefault(key, []).append((rgba, m))
                tok = m.get("match_token")
                if tok:
                    self.by_token.setdefault(tok, []).append((rgba, m))
        # Longest tokens first so multi-char tokens match greedily
        self.tokens = sorted(self.by_token.keys(), key=lambda t: -len(t))

    def _pick(self, pool_key, variants, rng):
        if len(variants) == 1:
            return variants[0]
        hist = self.recent.get(pool_key)
        if hist is None:
            hist = deque(maxlen=max(1, min(4, len(variants) - 1)))
            self.recent[pool_key] = hist
        idxs = [i for i in range(len(variants)) if i not in hist] or list(range(len(variants)))
        chosen = rng.choice(idxs)
        hist.append(chosen)
        return variants[chosen]

    def match_at(self, s, pos):
        """Return exact matching token starting at s[pos] with non-alphanumeric boundaries, else None."""
        if not self.by_token:
            return None
        # Left boundary must not be alphanumeric
        if pos > 0 and s[pos - 1].isascii() and s[pos - 1].isalnum():
            return None
        for tok in self.tokens:
            end = pos + len(tok)
            if end <= len(s) and s[pos:end] == tok:
                # Right boundary must not be alphanumeric
                if end < len(s) and s[end].isascii() and s[end].isalnum():
                    continue
                return tok
        return None

    def render_token(self, tok, base_h, color="blue", rng=None):
        """Return (rgba_uint8, y_top_rel_px, width_px) scaled by measured body_h and baseline_offset."""
        if rng is None:
            rng = random.Random()
        rgba, meta = self._pick(("tok", tok), self.by_token[tok], rng)
        # Scale ligature relative to x-height/cap baseline body_h
        body_h = max(16.0, float(meta.get("body_h", 50.0)))
        has_cap = any(ch.isupper() for ch in tok)
        target_body = (1.02 if has_cap else 0.72) * base_h
        sc = target_body / body_h
        sx = sc * rng.uniform(0.96, 1.04)
        sy = sc * rng.uniform(0.95, 1.05)
        gh, gw = rgba.shape[:2]
        nw, nh = max(2, int(round(gw * sx))), max(2, int(round(gh * sy)))
        interp = cv2.INTER_AREA if sy < 1.0 else cv2.INTER_CUBIC
        rs = cv2.resize(rgba, (nw, nh), interpolation=interp)
        out = recolor_ink_rgba(rs, color=color, rng=rng)
        # Mild organic angle jitter
        angle = rng.uniform(-1.1, 1.1)
        pad = 4
        padded = np.zeros((nh + 2 * pad, nw + 2 * pad, 4), dtype=np.float32)
        padded[pad:pad + nh, pad:pad + nw] = out
        ph, pw = padded.shape[:2]
        M = cv2.getRotationMatrix2D((pw * 0.5, ph * 0.5), angle, 1.0)
        warped = cv2.warpAffine(
            padded, M, (pw, ph),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255, 0)
        )
        am = warped[:, :, 3] > 18
        if np.any(am):
            ys, xs = np.where(am)
            crop_y0 = int(ys.min())
            warped = warped[crop_y0:int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
            bl_off = (meta["baseline_offset"] * sy + pad) - crop_y0
        else:
            bl_off = warped.shape[0] * 0.8
        yj = rng.uniform(-1.6, 1.6) * (base_h / 42.0)
        y_top_rel = -bl_off + yj
        return np.clip(warped, 0, 255).astype(np.uint8), y_top_rel, warped.shape[1]

    def get_named(self, key, target_h, color="blue", rng=None):
        """Fetch standalone named asset (e.g. 'ar_name', 'ar_code') scaled to target_h."""
        if key not in self.cache:
            return None
        if rng is None:
            rng = random.Random()
        rgba, meta = self._pick(("key", key), self.cache[key], rng)
        gh, gw = rgba.shape[:2]
        sc = target_h / max(1.0, float(gh))
        nw, nh = max(2, int(round(gw * sc))), max(2, int(round(gh * sc)))
        rs = cv2.resize(rgba, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_CUBIC)
        return recolor_ink_rgba(rs, color=color, rng=rng).astype(np.uint8)


class ShapeBank:
    """Loads real drawn lines, boxes, circles, arrows, and usable circuit symbols from shapes/."""
    def __init__(self, shape_dir=SHAPE_DIR):
        self.cache = {}
        self.recent = {}
        manifest_p = os.path.join(shape_dir, "manifest.json")
        if not os.path.isfile(manifest_p):
            return
        with open(manifest_p, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        for key, metas in manifest.items():
            for m in metas:
                if not m.get("usable", True):
                    continue
                fp = os.path.join(shape_dir, m["file"])
                bgra = cv2.imread(fp, cv2.IMREAD_UNCHANGED)
                if bgra is None:
                    continue
                rgba = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA)
                self.cache.setdefault(key, []).append((rgba, m))

    def has(self, key):
        return key in self.cache and len(self.cache[key]) > 0

    def pick(self, key, rng):
        variants = self.cache[key]
        if len(variants) == 1:
            return variants[0]
        hist = self.recent.get(key)
        if hist is None:
            hist = deque(maxlen=max(1, min(4, len(variants) - 1)))
            self.recent[key] = hist
        idxs = [i for i in range(len(variants)) if i not in hist] or list(range(len(variants)))
        chosen = rng.choice(idxs)
        hist.append(chosen)
        return variants[chosen]

    def render_h_line(self, canvas, x0, x1, y, color="blue", target_sw=2.0, rng=None, alpha_scale=0.88, tilt_px=0.0):
        """Composite a real extracted horizontal pen sweep with natural stroke-width scaling and optional tilt."""
        if rng is None:
            rng = random.Random()
        W = float(x1 - x0)
        if W < 10.0:
            return False
        if W < 130.0:
            pool = "line_h_short"
        elif W < 420.0:
            pool = "line_h_med"
        else:
            pool = "line_h_long"
        if not self.has(pool):
            pool = next((k for k in ("line_h_med", "line_h_long", "line_h_short") if self.has(k)), None)
            if pool is None:
                return False

        rgba, meta = self.pick(pool, rng)
        gh, gw = rgba.shape[:2]
        meas_sw = max(1.0, float(meta.get("stroke_width", 4.0)))
        # CRITICAL clamp [0.25, 1.10]: 254 DPI lines are ~4.0 px thick vs 1.85-2.10 px notebook target
        sy = float(np.clip(target_sw / meas_sw, 0.25, 1.10))
        nat_w = gw * sy
        if nat_w >= W * 1.02:
            # Resize isotropically to natural stroke weight, then crop a random contiguous sub-segment!
            rw = max(int(round(W)) + 2, int(round(nat_w)))
            rh = max(2, int(round(gh * sy)))
            rs = cv2.resize(rgba, (rw, rh), interpolation=cv2.INTER_AREA if sy < 1.0 else cv2.INTER_CUBIC)
            max_off = max(0, rw - int(round(W)))
            ox = rng.randint(0, max_off) if max_off > 0 else 0
            seg = rs[:, ox:ox + int(round(W))]
        else:
            # Stretch horizontally (up to 1.75x so ~895px line_h_long covers 1320px dividers)
            stretch = W / max(1.0, nat_w)
            if stretch > 1.75:
                return False
            rw = max(2, int(round(W)))
            rh = max(2, int(round(gh * sy)))
            seg = cv2.resize(rgba, (rw, rh), interpolation=cv2.INTER_AREA if sy < 1.0 else cv2.INTER_CUBIC)

        # Mild horizontal flip occasionally for extra natural variety
        if rng.random() < 0.35:
            seg = cv2.flip(seg, 1)
        out = recolor_ink_rgba(seg, color=color, rng=rng).astype(np.uint8)
        # Align stroke vertical ink centroid right onto y
        a_col = out[:, :, 3].astype(np.float32)
        s_all = float(a_col.sum())
        cy_ink = float((np.arange(out.shape[0])[:, None] * a_col).sum() / s_all) if s_all > 1.0 else out.shape[0] * 0.5
        if abs(tilt_px) > 0.25:
            pad_top = int(math.ceil(max(0.0, -tilt_px))) + 2
            out_h = out.shape[0] + int(math.ceil(abs(tilt_px))) + 4
            slope = float(tilt_px) / max(1.0, float(out.shape[1] - 1))
            M = np.array([[1.0, 0.0, 0.0], [slope, 1.0, float(pad_top)]], dtype=np.float32)
            out = cv2.warpAffine(
                out, M, (out.shape[1], out_h),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255, 0)
            )
            cy_ink = cy_ink + pad_top
        multiply_blend_rgba(canvas, out, x0, y - cy_ink, ink_opacity=alpha_scale)
        return True

    def render_box(self, canvas, x0, y0, x1, y1, color="blue", target_sw=1.75, rng=None, alpha_scale=0.84):
        """Composite a real drawn rectangle if both aspect ratio AND stroke width stay natural."""
        if rng is None:
            rng = random.Random()
        iw = float(x1 - x0)
        ih = float(y1 - y0)
        if iw < 16 or ih < 16:
            return False
        target_ar = iw / ih

        cands = []
        for pool in ("box_sm", "box_med", "box_wide"):
            if not self.has(pool):
                continue
            for rgba, meta in self.cache[pool]:
                ix0, iy0, ix1, iy1 = meta.get("inner_box_frac", [0.06, 0.10, 0.94, 0.90])
                cav_w = max(1.0, (ix1 - ix0) * rgba.shape[1])
                cav_h = max(1.0, (iy1 - iy0) * rgba.shape[0])
                sx = iw / cav_w
                sy = ih / cav_h
                box_sw = max(1.0, float(meta.get("stroke_width", 4.0)))
                ar_ratio = sx / max(1e-4, sy)
                eff_sw = max(sx, sy) * box_sw
                # Dual guard: prevent squashed corners AND thick marker-like borders!
                if 0.78 <= ar_ratio <= 1.30 and 1.15 <= eff_sw <= 2.50:
                    score = abs(math.log(target_ar / (cav_w / cav_h)))
                    cands.append((score, rgba, meta, sx, sy))
        if not cands:
            return False
        cands.sort(key=lambda t: t[0])
        top = cands[:min(3, len(cands))]
        _, rgba, meta, sx, sy = rng.choice(top)

        gh, gw = rgba.shape[:2]
        nw = max(4, int(round(gw * sx)))
        nh = max(4, int(round(gh * sy)))
        rs = cv2.resize(rgba, (nw, nh), interpolation=cv2.INTER_AREA if min(sx, sy) < 1.0 else cv2.INTER_CUBIC)
        out = recolor_ink_rgba(rs, color=color, rng=rng).astype(np.uint8)
        ix0, iy0, _, _ = meta.get("inner_box_frac", [0.06, 0.10, 0.94, 0.90])
        ox = x0 - ix0 * nw
        oy = y0 - iy0 * nh
        multiply_blend_rgba(canvas, out, ox, oy, ink_opacity=alpha_scale)
        return True

    def render_component(self, canvas, key, cx, cy, target_w=None, target_h=None, color="blue",
                         rng=None, alpha_scale=0.88):
        """Composite a real extracted usable circuit symbol centered at (cx, cy)."""
        if not self.has(key):
            return None
        if rng is None:
            rng = random.Random()
        rgba, meta = self.pick(key, rng)
        gh, gw = rgba.shape[:2]
        if target_w is not None and target_h is not None:
            sx = target_w / max(1.0, gw)
            sy = target_h / max(1.0, gh)
        elif target_w is not None:
            sx = sy = target_w / max(1.0, gw)
        elif target_h is not None:
            sx = sy = target_h / max(1.0, gh)
        else:
            sx = sy = 0.45
        nw = max(4, int(round(gw * sx)))
        nh = max(4, int(round(gh * sy)))
        rs = cv2.resize(rgba, (nw, nh), interpolation=cv2.INTER_AREA if min(sx, sy) < 1.0 else cv2.INTER_CUBIC)
        out = recolor_ink_rgba(rs, color=color, rng=rng).astype(np.uint8)
        ox = cx - nw * 0.5
        oy = cy - nh * 0.5
        multiply_blend_rgba(canvas, out, ox, oy, ink_opacity=alpha_scale)
        return (ox, oy, ox + nw, oy + nh, meta)


class GlyphBank:
    def __init__(self, glyph_dir=GLYPH_DIR, load_extras=True):
        manifest_path = os.path.join(glyph_dir, "manifest.json")
        if not os.path.isfile(manifest_path):
            raise FileNotFoundError(
                "Missing glyphs/manifest.json. Run 'python3 generate_capture_template.py', "
                "fill and photograph the 5 A4 pages into assets/capture_v1/, "
                "then run 'python3 extract_template.py'."
            )
        with open(manifest_path, "r", encoding="utf-8") as f:
            self.manifest = json.load(f)
        self.cache = {}
        self.last_used = {}
        for ch, metas in self.manifest.items():
            imgs = []
            for m in metas:
                p = os.path.join(glyph_dir, m["file"])
                bgra = cv2.imread(p, cv2.IMREAD_UNCHANGED)
                if bgra is None:
                    continue
                rgba = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA)
                imgs.append((rgba, m))
            if imgs:
                self.cache[ch] = imgs
        self.ligatures = LigatureBank() if load_extras else LigatureBank(lig_dir="/nonexistent")
        self.shapes = ShapeBank() if load_extras else ShapeBank(shape_dir="/nonexistent")
        self.calibration = None
        if load_extras and os.path.isfile(CAL_PATH):
            try:
                with open(CAL_PATH, "r", encoding="utf-8") as f:
                    self.calibration = json.load(f)
            except Exception:
                self.calibration = None

    def has(self, ch):
        return ch in self.cache

    def pick(self, ch, rng):
        variants = self.cache[ch]
        if len(variants) == 1:
            return variants[0]
        hist = self.last_used.get(ch)
        if hist is None:
            hist = deque(maxlen=max(1, min(4, len(variants) - 1)))
            self.last_used[ch] = hist
        idxs = [i for i in range(len(variants)) if i not in hist]
        if not idxs:
            idxs = list(range(len(variants)))
        chosen = rng.choice(idxs)
        hist.append(chosen)
        return variants[chosen]

    def transform_glyph(self, rgba, meta, ch, target_h, color="blue", rng=None, force_aspect_x=1.0, allow_jitter=True):
        if rng is None:
            rng = random.Random()
        gh, gw = rgba.shape[:2]
        # Scale based on real ink height (minus 4px padding from extractor)
        ink_h = max(1.0, gh - 4.0)
        scale = target_h / ink_h
        sx = scale * force_aspect_x * (rng.uniform(0.955, 1.045) if allow_jitter else 1.0)
        sy = scale * (rng.uniform(0.95, 1.05) if allow_jitter else 1.0)

        nw = max(2, int(round(gw * sx)))
        nh = max(2, int(round(gh * sy)))
        interp = cv2.INTER_AREA if sy < 1.0 else cv2.INTER_CUBIC
        resized = cv2.resize(rgba, (nw, nh), interpolation=interp)

        # Shared blue/red ballpoint recoloring
        out = recolor_ink_rgba(resized, color=color, rng=rng)

        if allow_jitter:
            angle = rng.uniform(-2.6, 2.6)
            shear = rng.uniform(-0.04, 0.04)
        else:
            angle = rng.uniform(-0.8, 0.8)
            shear = 0.0

        # Apply small rotation + shear with expanded canvas so no corner clips
        pad = 6
        padded = np.zeros((nh + 2 * pad, nw + 2 * pad, 4), dtype=np.float32)
        padded[pad:pad+nh, pad:pad+nw] = out
        ph, pw = padded.shape[:2]
        cx, cy = pw * 0.5, ph * 0.5
        M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        M[0, 1] += shear
        warped = cv2.warpAffine(
            padded, M, (pw, ph),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255, 0)
        )
        # Re-tighten bounding box horizontally for crisp kerning
        alpha_m = warped[:, :, 3] > 18
        if np.any(alpha_m):
            ys, xs = np.where(alpha_m)
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            warped = warped[y0:y1, x0:x1]
        return np.clip(warped, 0, 255).astype(np.uint8)

    def char_metrics(self, ch, base_h):
        """Return (target_h, lift_below_baseline_px) where glyph bottom sits at baseline - lift."""
        if ch in SYM_TARGET_H:
            th = SYM_TARGET_H[ch] * base_h
            lift = SYM_BASE_LIFT[ch] * base_h
            return th, lift
        if ch in DIGITS:
            return 0.96 * base_h, -0.01 * base_h
        if ch in UPPER:
            return 1.02 * base_h, -0.01 * base_h
        if ch in CHAR_SCALE_OVERRIDE:
            th = CHAR_SCALE_OVERRIDE[ch] * base_h
            shift = CHAR_BASELINE_SHIFT.get(ch, 0.0) * base_h
            return th, shift
        return 0.72 * base_h, 0.0


# ---- Composable Math Expression AST ----
# Each node implements:
#   measure(bank, base_h, rng) -> (width, ascent, descent, layout_cache)
#   render(canvas, bank, x, baseline_y, layout_cache, rng)

class Expr:
    pass


class Space(Expr):
    def __init__(self, px):
        self.px = px
    def measure(self, bank, base_h, rng):
        return (self.px * (base_h / 42.0), 0.0, 0.0, None)
    def render(self, canvas, bank, x, by, cache, rng):
        pass


class Text(Expr):
    def __init__(self, text, color="blue", scale=1.0, letter_gap=2.2, word_gap=18.0):
        self.text = text
        self.color = color
        self.scale = scale
        self.letter_gap = letter_gap
        self.word_gap = word_gap

    def measure(self, bank, base_h, rng):
        bh = base_h * self.scale
        items = []
        x = 0.0
        max_asc = 0.0
        max_desc = 0.0
        s = self.text
        i = 0
        while i < len(s):
            ch = s[i]
            if ch == " ":
                # slightly varied natural word spacing
                x += self.word_gap * (bh / 42.0) * rng.uniform(0.88, 1.15)
                i += 1
                continue
            # Real connected word/label ligatures (strict case-exact match, p=0.72)
            lig_tok = bank.ligatures.match_at(s, i) if hasattr(bank, "ligatures") else None
            if lig_tok is not None and rng.random() < 0.72:
                lg_rgba, y_top_rel, lg_w = bank.ligatures.render_token(lig_tok, bh, color=self.color, rng=rng)
                items.append(("GLYPH", lg_rgba, x, y_top_rel, rng.uniform(0.92, 1.0)))
                x += lg_w + self.letter_gap * (bh / 42.0) * rng.uniform(0.85, 1.25)
                max_asc = max(max_asc, -y_top_rel)
                max_desc = max(max_desc, y_top_rel + lg_rgba.shape[0])
                i += len(lig_tok)
                continue
            # Prefer real extracted glyphs first, then map clean aliases to real glyphs
            mapped = ch
            if not bank.has(mapped):
                if ch == "*" and bank.has("×"):
                    mapped = "×"
                elif ch == "≃" and bank.has("≈"):
                    mapped = "≈"
                elif ch in ("“", "”") and bank.has('"'):
                    mapped = '"'
                elif ch == "′":
                    mapped = "'" if bank.has("'") else ","
                elif ch == "–":
                    mapped = "-"
                elif ch == "/":
                    items.append(("SLASH", x, bh))
                    x += bh * 0.40
                    max_asc = max(max_asc, bh * 0.96)
                    max_desc = max(max_desc, bh * 0.12)
                    i += 1
                    continue
                elif ch in ("≈", "≃"):
                    items.append(("APPROX", x, bh))
                    x += bh * 0.72
                    max_asc = max(max_asc, bh * 0.65)
                    i += 1
                    continue
                elif ch == "μ":
                    rgba, meta = bank.pick("u", rng)
                    th, lift = bank.char_metrics("u", bh)
                    g = bank.transform_glyph(rgba, meta, "u", th, color=self.color, rng=rng)
                    gh, gw = g.shape[:2]
                    yj = rng.uniform(-1.5, 1.5) * (bh / 42.0)
                    y_top_rel = -(gh + lift) + yj
                    items.append(("MU", g, x + bh * 0.08, y_top_rel, bh, rng.uniform(0.90, 1.0)))
                    x += gw + bh * 0.14
                    max_asc = max(max_asc, -y_top_rel)
                    max_desc = max(max_desc, bh * 0.34)
                    i += 1
                    continue
                elif ch == "“" or ch == "”" or ch == '"':
                    items.append(("QUOTE", x, bh))
                    x += bh * 0.28
                    max_asc = max(max_asc, bh * 0.98)
                    i += 1
                    continue
                elif ch == "—":
                    items.append(("SLASH_DASH", x, bh))
                    x += bh * 0.65
                    max_asc = max(max_asc, bh * 0.45)
                    i += 1
                    continue
                elif ch == "∞":
                    items.append(("INF", x, bh))
                    x += bh * 0.92
                    max_asc = max(max_asc, bh * 0.62)
                    i += 1
                    continue
                elif ch == "|":
                    items.append(("PIPE", x, bh))
                    x += bh * 0.28
                    max_asc = max(max_asc, bh * 1.02)
                    max_desc = max(max_desc, bh * 0.18)
                    i += 1
                    continue
                elif ch == "%":
                    items.append(("PCT", x, bh))
                    x += bh * 0.78
                    max_asc = max(max_asc, bh * 0.94)
                    i += 1
                    continue
                elif ch == "&":
                    items.append(("AMP", x, bh))
                    x += bh * 0.68
                    max_asc = max(max_asc, bh * 0.94)
                    i += 1
                    continue
                else:
                    x += bh * 0.25
                    i += 1
                    continue
            rgba, meta = bank.pick(mapped, rng)
            th, lift = bank.char_metrics(mapped, bh)
            g = bank.transform_glyph(rgba, meta, mapped, th, color=self.color, rng=rng)
            gh, gw = g.shape[:2]
            # Extra spacing around operators for natural equation breathing room
            pre_pad = 0.0
            post_pad = self.letter_gap * (bh / 42.0) * rng.uniform(0.75, 1.35)
            if mapped in ("=", "+", "-", "×", "÷", "±", "≈", "≠", "<", ">", "≤", "≥", "→", "⇒", "↔", "∴", "∵"):
                if i > 0 and s[i - 1] != " ":
                    pre_pad = 4.0 * (bh / 42.0)
                if i + 1 < len(s) and s[i + 1] != " ":
                    post_pad = 5.0 * (bh / 42.0)
            if mapped in (",", ".", ":", ";"):
                post_pad = 4.5 * (bh / 42.0)
            if mapped == "°":
                pre_pad = -1.0
            # Baseline vertical jitter per character
            yj = rng.uniform(-2.0, 2.0) * (bh / 42.0)
            x += pre_pad
            # Glyph bottom sits at baseline - lift + yj
            y_top_rel = -(gh + lift) + yj
            items.append(("GLYPH", g, x, y_top_rel, rng.uniform(0.90, 1.0)))
            x += gw + post_pad
            max_asc = max(max_asc, -y_top_rel)
            max_desc = max(max_desc, y_top_rel + gh)
            i += 1
        return (x, max_asc, max_desc, items)

    def render(self, canvas, bank, x, by, cache, rng):
        for it in cache:
            kind = it[0]
            if kind == "QUOTE":
                _, ox, bh = it
                p1 = (x + ox, by - bh * 0.96)
                p2 = (x + ox + 1.5, by - bh * 0.72)
                p3 = (x + ox + bh * 0.14, by - bh * 0.96)
                p4 = (x + ox + bh * 0.14 + 1.5, by - bh * 0.72)
                draw_hand_stroke(canvas, p1, p2, self.color, 2.0, rng, wobble=0.6)
                draw_hand_stroke(canvas, p3, p4, self.color, 2.0, rng, wobble=0.6)
            elif kind == "SLASH":
                _, ox, bh = it
                draw_hand_stroke(canvas, (x + ox + bh * 0.30, by - bh * 0.92),
                                 (x + ox + 2, by + bh * 0.10), self.color, 2.2, rng, wobble=0.8)
            elif kind == "SLASH_DASH":
                _, ox, bh = it
                draw_hand_stroke(canvas, (x + ox + 2, by - bh * 0.36),
                                 (x + ox + bh * 0.56, by - bh * 0.36), self.color, 2.1, rng, wobble=0.7)
            elif kind == "INF":
                _, ox, bh = it
                cx, cy = x + ox + bh * 0.44, by - bh * 0.34
                rx, ry = bh * 0.21, bh * 0.18
                pts = []
                for k in range(36):
                    t = 2 * math.pi * k / 36.0
                    # Lemniscate-style figure 8
                    px = cx + (rx * 1.9 * math.cos(t)) / (1.0 + math.sin(t)**2)
                    py = cy + (ry * 1.9 * math.sin(t) * math.cos(t)) / (1.0 + math.sin(t)**2)
                    pts.append((px, py))
                draw_smooth_polyline(canvas, pts, self.color, 2.0, rng, wobble=0.3, closed=True)
            elif kind == "PIPE":
                _, ox, bh = it
                px = x + ox + bh * 0.12
                draw_hand_stroke(canvas, (px, by - bh * 0.96), (px, by + bh * 0.16),
                                 self.color, 1.9, rng, wobble=0.6)
            elif kind == "PCT":
                _, ox, bh = it
                # Diagonal slash
                draw_hand_stroke(canvas, (x + ox + bh * 0.58, by - bh * 0.86),
                                 (x + ox + bh * 0.10, by - bh * 0.04), self.color, 1.95, rng, wobble=0.45)
                # Two small circles
                for ccx, ccy in ((x + ox + bh * 0.16, by - bh * 0.72), (x + ox + bh * 0.54, by - bh * 0.18)):
                    r = bh * 0.11
                    cpts = [(ccx + r * math.cos(2*math.pi*k/16), ccy + r * math.sin(2*math.pi*k/16)) for k in range(16)]
                    draw_smooth_polyline(canvas, cpts, self.color, 1.75, rng, wobble=0.25, closed=True)
            elif kind == "AMP":
                _, ox, bh = it
                pts = [
                    (x + ox + bh * 0.56, by - bh * 0.12),
                    (x + ox + bh * 0.22, by - bh * 0.58),
                    (x + ox + bh * 0.36, by - bh * 0.86),
                    (x + ox + bh * 0.18, by - bh * 0.82),
                    (x + ox + bh * 0.16, by - bh * 0.52),
                    (x + ox + bh * 0.10, by - bh * 0.16),
                    (x + ox + bh * 0.32, by - bh * 0.06),
                    (x + ox + bh * 0.54, by - bh * 0.36),
                ]
                draw_smooth_polyline(canvas, pts, self.color, 1.95, rng, wobble=0.3)
            elif kind == "APPROX":
                _, ox, bh = it
                for dy in (-0.48, -0.26):
                    pts = []
                    for k in range(16):
                        t = k / 15.0
                        px = x + ox + t * bh * 0.58
                        py = by + bh * dy + math.sin(t * 2 * math.pi) * bh * 0.06
                        pts.append((px, py))
                    draw_smooth_polyline(canvas, pts, self.color, 1.9, rng, wobble=0.25)
            elif kind == "MU":
                _, g, ox, oy, bh, op = it
                wander = 1.4 * math.sin((x + ox) * 0.011)
                multiply_blend_rgba(canvas, g, x + ox, by + oy + wander, ink_opacity=op)
                # Left descender tail for Greek micro μ
                draw_hand_stroke(canvas, (x + ox + 2, by - bh * 0.44 + wander),
                                 (x + ox - 2, by + bh * 0.34 + wander), self.color, 2.2, rng, wobble=0.6)
            else:
                _, g, ox, oy, op = it
                wander = 1.4 * math.sin((x + ox) * 0.011)
                multiply_blend_rgba(canvas, g, x + ox, by + oy + wander, ink_opacity=op)


class Row(Expr):
    def __init__(self, items, gap=0.0):
        self.items = items
        self.gap = gap

    def measure(self, bank, base_h, rng):
        total_w = 0.0
        max_asc = 0.0
        max_desc = 0.0
        caches = []
        for idx, it in enumerate(self.items):
            if idx > 0:
                total_w += self.gap * (base_h / 42.0)
            w, a, d, c = it.measure(bank, base_h, rng)
            caches.append((it, total_w, c))
            total_w += w
            max_asc = max(max_asc, a)
            max_desc = max(max_desc, d)
        return (total_w, max_asc, max_desc, caches)

    def render(self, canvas, bank, x, by, cache, rng):
        for it, ox, c in cache:
            it.render(canvas, bank, x + ox, by, c, rng)


class Frac(Expr):
    def __init__(self, num, den, scale=0.80, color="blue", bar_pad=7.0):
        self.num = num
        self.den = den
        self.scale = scale
        self.color = color
        self.bar_pad = bar_pad

    def measure(self, bank, base_h, rng):
        sub_h = base_h * self.scale
        nw, na, nd, nc = self.num.measure(bank, sub_h, rng)
        dw, da, dd, dc = self.den.measure(bank, sub_h, rng)
        axis = 0.40 * base_h  # math axis above main baseline
        gap_bar = 7.0 * (base_h / 42.0)
        total_w = max(nw, dw) + 2 * self.bar_pad * (base_h / 42.0)
        num_by = -(axis + gap_bar + nd)
        den_by = -(axis - gap_bar - da)
        asc = max(axis + 4, -(num_by - na))
        desc = max(0.0, den_by + dd)
        return (total_w, asc, desc, (nw, dw, axis, num_by, den_by, nc, dc, total_w))

    def render(self, canvas, bank, x, by, cache, rng):
        nw, dw, axis, num_by, den_by, nc, dc, total_w = cache
        nx = x + (total_w - nw) * 0.5 + rng.uniform(-1.5, 1.5)
        dx = x + (total_w - dw) * 0.5 + rng.uniform(-1.5, 1.5)
        self.num.render(canvas, bank, nx, by + num_by, nc, rng)
        bar_y = by - axis + rng.uniform(-1.0, 1.0)
        if not (hasattr(bank, "shapes") and bank.shapes.render_h_line(
                canvas, x - 1, x + total_w + 1, bar_y, color=self.color, target_sw=2.05, rng=rng, alpha_scale=0.88)):
            draw_hand_stroke(canvas, (x - 1, bar_y), (x + total_w + 1, bar_y + rng.uniform(-1.0, 1.0)),
                             color=self.color, width=2.05, rng=rng, wobble=0.75, alpha_scale=0.88)
        self.den.render(canvas, bank, dx, by + den_by, dc, rng)


class Sqrt(Expr):
    def __init__(self, inner, color="blue"):
        self.inner = inner
        self.color = color

    def measure(self, bank, base_h, rng):
        iw, ia, id_, ic = self.inner.measure(bank, base_h, rng)
        inner_top = -(ia + 10.0 * (base_h / 42.0))
        inner_bot = id_ + 3.0 * (base_h / 42.0)
        total_h = max(base_h * 1.20, inner_bot - inner_top)
        # Use tall_√ (natural narrow aspect, dynamic elbow cut) for taller roots!
        if total_h > base_h * 1.55 and bank.has("tall_√"):
            rgba, meta = bank.pick("tall_√", rng)
            g = bank.transform_glyph(rgba, meta, "tall_√", total_h, color=self.color, rng=rng,
                                     force_aspect_x=1.0, allow_jitter=False)
            gh, gw = g.shape[:2]
            top_band = g[:max(4, int(gh * 0.18)), :, 3] > 40
            if np.any(top_band):
                top_xs = np.where(top_band.any(axis=0))[0]
                top_x0 = int(top_xs.min())
                hook_w = min(gw, max(int(gw * 0.30), top_x0 + 6))
            else:
                hook_w = max(16, int(gw * 0.36))
        else:
            rgba, meta = bank.pick("√", rng)
            g = bank.transform_glyph(rgba, meta, "√", total_h, color=self.color, rng=rng,
                                     force_aspect_x=0.68, allow_jitter=False)
            gh, gw = g.shape[:2]
            hook_w = max(18, int(gw * 0.52))
        hook = g[:, :hook_w]
        # Find where the top right of the hook stroke sits
        top_ys = np.where(hook[:, max(0, hook_w - 5):, 3] > 40)[0]
        hook_top_y = int(top_ys.min()) if len(top_ys) > 0 else 2
        inner_x_off = hook_w + 2
        total_w = inner_x_off + iw + 8
        asc = max(ia + 12.0, -(inner_top))
        desc = max(id_, inner_bot)
        return (total_w, asc, desc, (hook, hook_w, hook_top_y, inner_x_off, inner_top, iw, ic, total_w))

    def render(self, canvas, bank, x, by, cache, rng):
        hook, hook_w, hook_top_y, inner_x_off, inner_top, iw, ic, total_w = cache
        # Position hook so its top aligns seamlessly with inner_top vinculum bar
        hy = by + inner_top - hook_top_y
        multiply_blend_rgba(canvas, hook, x, hy, ink_opacity=0.96)
        bar_y = by + inner_top + 1.5
        if not (hasattr(bank, "shapes") and bank.shapes.render_h_line(
                canvas, x + hook_w - 3, x + total_w, bar_y, color=self.color, target_sw=2.05, rng=rng, alpha_scale=0.88)):
            draw_hand_stroke(canvas, (x + hook_w - 3, bar_y), (x + total_w, bar_y + rng.uniform(-1.0, 1.0)),
                             color=self.color, width=2.05, rng=rng, wobble=0.75, alpha_scale=0.88)
        self.inner.render(canvas, bank, x + inner_x_off, by, ic, rng)


class Sub(Expr):
    def __init__(self, base, sub, scale=0.62, drop=0.22):
        self.base = base
        self.sub = sub
        self.scale = scale
        self.drop = drop

    def measure(self, bank, base_h, rng):
        bw, ba, bd, bc = self.base.measure(bank, base_h, rng)
        sw, sa, sd, sc = self.sub.measure(bank, base_h * self.scale, rng)
        s_off_y = self.drop * base_h
        total_w = bw + sw - 1.0
        return (total_w, ba, max(bd, s_off_y + sd), (bw, s_off_y, bc, sc))

    def render(self, canvas, bank, x, by, cache, rng):
        bw, s_off_y, bc, sc = cache
        self.base.render(canvas, bank, x, by, bc, rng)
        self.sub.render(canvas, bank, x + bw - 1.0, by + s_off_y, sc, rng)


class Sup(Expr):
    def __init__(self, base, sup, scale=0.62, lift=0.52):
        self.base = base
        self.sup = sup
        self.scale = scale
        self.lift = lift

    def measure(self, bank, base_h, rng):
        bw, ba, bd, bc = self.base.measure(bank, base_h, rng)
        sw, sa, sd, sc = self.sup.measure(bank, base_h * self.scale, rng)
        s_off_y = -self.lift * base_h
        total_w = bw + sw
        return (total_w, max(ba, -s_off_y + sa), bd, (bw, s_off_y, bc, sc))

    def render(self, canvas, bank, x, by, cache, rng):
        bw, s_off_y, bc, sc = cache
        self.base.render(canvas, bank, x, by, bc, rng)
        self.sup.render(canvas, bank, x + bw, by + s_off_y, sc, rng)


class SubSup(Expr):
    def __init__(self, base, sub, sup, scale=0.60, drop=0.22, lift=0.52):
        self.base = base
        self.sub = sub
        self.sup = sup
        self.scale = scale
        self.drop = drop
        self.lift = lift

    def measure(self, bank, base_h, rng):
        bw, ba, bd, bc = self.base.measure(bank, base_h, rng)
        sbw, sba, sbd, sbc = self.sub.measure(bank, base_h * self.scale, rng)
        spw, spa, spd, spc = self.sup.measure(bank, base_h * self.scale, rng)
        total_w = bw + max(sbw, spw)
        return (total_w, max(ba, self.lift * base_h + spa), max(bd, self.drop * base_h + sbd),
                (bw, self.drop * base_h, -self.lift * base_h, bc, sbc, spc))

    def render(self, canvas, bank, x, by, cache, rng):
        bw, dy, uy, bc, sbc, spc = cache
        self.base.render(canvas, bank, x, by, bc, rng)
        self.sub.render(canvas, bank, x + bw, by + dy, sbc, rng)
        self.sup.render(canvas, bank, x + bw, by + uy, spc, rng)


class Paren(Expr):
    def __init__(self, inner, left="(", right=")", color="blue", pad=4.0):
        self.inner = inner
        self.left = left
        self.right = right
        self.color = color
        self.pad = pad

    def measure(self, bank, base_h, rng):
        iw, ia, id_, ic = self.inner.measure(bank, base_h, rng)
        target_h = max(base_h * 1.18, (ia + id_) * 1.06)
        mid_y = (id_ - ia) * 0.5  # relative to baseline
        # Prefer real tall delimiters without squashing already-slim tall glyphs
        tall_l, tall_r = f"tall_{self.left}", f"tall_{self.right}"
        if target_h > base_h * 1.65 and bank.has(tall_l) and bank.has(tall_r):
            l_rgba, l_meta = bank.pick(tall_l, rng)
            r_rgba, r_meta = bank.pick(tall_r, rng)
            aspect_x = max(0.85, min(1.10, (base_h * 2.15) / max(1.0, target_h)))
            lg = bank.transform_glyph(l_rgba, l_meta, tall_l, target_h, color=self.color, rng=rng,
                                      force_aspect_x=aspect_x, allow_jitter=False)
            rg = bank.transform_glyph(r_rgba, r_meta, tall_r, target_h, color=self.color, rng=rng,
                                      force_aspect_x=aspect_x, allow_jitter=False)
        else:
            aspect_x = max(0.38, min(1.0, (base_h * 1.18) / target_h * 0.92))
            l_rgba, l_meta = bank.pick(self.left, rng)
            r_rgba, r_meta = bank.pick(self.right, rng)
            lg = bank.transform_glyph(l_rgba, l_meta, self.left, target_h, color=self.color, rng=rng,
                                      force_aspect_x=aspect_x, allow_jitter=False)
            rg = bank.transform_glyph(r_rgba, r_meta, self.right, target_h, color=self.color, rng=rng,
                                      force_aspect_x=aspect_x, allow_jitter=False)
        lw, lh = lg.shape[1], lg.shape[0]
        rw, rh = rg.shape[1], rg.shape[0]
        p = self.pad * (base_h / 42.0)
        total_w = lw + p + iw + p + rw
        asc = max(ia, lh * 0.5 - mid_y)
        desc = max(id_, rh * 0.5 + mid_y)
        return (total_w, asc, desc, (lg, rg, lw, lh, rw, rh, mid_y, p, iw, ic))

    def render(self, canvas, bank, x, by, cache, rng):
        lg, rg, lw, lh, rw, rh, mid_y, p, iw, ic = cache
        multiply_blend_rgba(canvas, lg, x, by + mid_y - lh * 0.5, ink_opacity=0.95)
        self.inner.render(canvas, bank, x + lw + p, by, ic, rng)
        multiply_blend_rgba(canvas, rg, x + lw + p + iw + p, by + mid_y - rh * 0.5, ink_opacity=0.95)


class Int(Expr):
    def __init__(self, lower, upper, body, color="blue", scale=0.62):
        self.lower = lower
        self.upper = upper
        self.body = body
        self.color = color
        self.scale = scale

    def measure(self, bank, base_h, rng):
        bw, ba, bd, bc = self.body.measure(bank, base_h, rng)
        target_h = max(base_h * 1.75, (ba + bd) * 1.25)
        if target_h > base_h * 1.95 and bank.has("tall_∫"):
            rgba, meta = bank.pick("tall_∫", rng)
            g = bank.transform_glyph(rgba, meta, "tall_∫", target_h, color=self.color, rng=rng,
                                     force_aspect_x=1.0, allow_jitter=False)
        else:
            rgba, meta = bank.pick("∫", rng)
            g = bank.transform_glyph(rgba, meta, "∫", target_h, color=self.color, rng=rng,
                                     force_aspect_x=0.72, allow_jitter=False)
        gh, gw = g.shape[:2]
        lw, la, ld, lc = self.lower.measure(bank, base_h * self.scale, rng)
        uw, ua, ud, uc = self.upper.measure(bank, base_h * self.scale, rng)
        lim_w = max(lw, uw)
        axis = 0.35 * base_h
        int_top = -(gh * 0.5 + axis)
        int_bot = gh * 0.5 - axis
        total_w = gw + lim_w * 0.65 + 6 + bw
        asc = max(ba, -(int_top - ua * 0.8))
        desc = max(bd, int_bot + ld * 0.8)
        return (total_w, asc, desc, (g, gw, gh, int_top, int_bot, lw, uw, lc, uc, bc, gw + lim_w * 0.65 + 6))

    def render(self, canvas, bank, x, by, cache, rng):
        g, gw, gh, int_top, int_bot, lw, uw, lc, uc, bc, body_x = cache
        multiply_blend_rgba(canvas, g, x, by + int_top, ink_opacity=0.95)
        self.upper.render(canvas, bank, x + gw * 0.65, by + int_top + 10, uc, rng)
        self.lower.render(canvas, bank, x + gw * 0.45, by + int_bot + 10, lc, rng)
        self.body.render(canvas, bank, x + body_x, by, bc, rng)


class Box(Expr):
    def __init__(self, inner, color="blue", pad_x=13.0, pad_y=8.0, width=1.75):
        self.inner = inner
        self.color = color
        self.pad_x = pad_x
        self.pad_y = pad_y
        self.width = width

    def measure(self, bank, base_h, rng):
        iw, ia, id_, ic = self.inner.measure(bank, base_h, rng)
        px = self.pad_x * (base_h / 42.0)
        py = self.pad_y * (base_h / 42.0)
        return (iw + 2 * px, ia + py, id_ + py, (iw, ia, id_, px, py, ic))

    def render(self, canvas, bank, x, by, cache, rng):
        iw, ia, id_, px, py, ic = cache
        self.inner.render(canvas, bank, x + px, by, ic, rng)
        bx0, by0, bx1, by1 = x, by - ia - py, x + iw + 2 * px, by + id_ + py
        if not (hasattr(bank, "shapes") and bank.shapes.render_box(
                canvas, bx0, by0, bx1, by1, color=self.color, target_sw=self.width, rng=rng, alpha_scale=0.84)):
            draw_hand_box(canvas, bx0, by0, bx1, by1, color=self.color, width=self.width, rng=rng)


class Underline(Expr):
    def __init__(self, inner, color="red", offset=7.0, width=2.05):
        self.inner = inner
        self.color = color
        self.offset = offset
        self.width = width

    def measure(self, bank, base_h, rng):
        iw, ia, id_, ic = self.inner.measure(bank, base_h, rng)
        return (iw, ia, max(id_, self.offset + 4.0), (iw, ic))

    def render(self, canvas, bank, x, by, cache, rng):
        iw, ic = cache
        self.inner.render(canvas, bank, x, by, ic, rng)
        uy = by + self.offset
        if not (hasattr(bank, "shapes") and bank.shapes.render_h_line(
                canvas, x - 2, x + iw + 4, uy, color=self.color, target_sw=self.width, rng=rng, alpha_scale=0.84)):
            draw_hand_stroke(canvas, (x - 2, uy), (x + iw + 4, uy + rng.uniform(-1.5, 1.5)),
                             color=self.color, width=self.width, rng=rng, wobble=1.1, alpha_scale=0.84)


def apply_scan_finish(canvas_rgb, seed=123):
    """Apply subtle real-world CamScanner/smartphone-scan finish (natural grain + soft optics + slight lighting)."""
    rng = np.random.default_rng(seed)
    H, W = canvas_rgb.shape[:2]
    out = canvas_rgb.astype(np.float32)

    # Very subtle radial indoor lighting falloff (~3.5% at corners)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W * 0.5) / (W * 0.5)
    ny = (yy - H * 0.5) / (H * 0.5)
    vig = 1.0 - 0.038 * np.clip((nx * nx + ny * ny) * 0.5, 0.0, 1.0)
    out *= vig[:, :, None]

    # Very slight optical softness like a real phone camera lens
    out = cv2.GaussianBlur(out, (3, 3), 0.36)

    # Delicate sensor noise
    noise = rng.normal(0.0, 1.7, (H, W, 1)).astype(np.float32)
    out += noise

    return np.clip(out, 0, 255).astype(np.uint8)


class NotebookPage:
    def __init__(self, bank, width=1500, height=2000, line_step=70, top_margin_y=304,
                 seed=42, paper_style="plain"):
        self.bank = bank
        self.width = width
        self.height = height
        self.line_step = line_step
        self.rng = random.Random(seed)
        self.seed = seed
        self.paper_style = paper_style
        # Subtle organic human drift per page (scale & baseline mood)
        self.page_scale = self.rng.uniform(0.982, 1.018)
        self.page_y_drift = self.rng.uniform(-1.5, 1.5)
        if paper_style == "green":
            from green_paper import make_green_notebook_paper
            self.canvas, self.line_ys = make_green_notebook_paper(
                width=width, height=height, line_step=line_step,
                first_line_y=top_margin_y, seed=seed
            )
        else:
            self.canvas, self.line_ys = make_ruled_paper(width, height, line_step, top_margin_y, seed)

    def set_header(self, subject_text=None, date_text=None, student_line=None):
        """Write header info onto the green notebook Subject:/Date: blank lines."""
        if subject_text:
            self.draw(Text(subject_text, color="blue", word_gap=15.0),
                      x=592, y=166, base_h=28.0, max_right=1025, wobble_y=False)
        if date_text:
            self.draw(Text(date_text, color="blue", word_gap=16.0),
                      x=1215, y=162, base_h=25.5, max_right=1468, wobble_y=False)
        if student_line:
            self.draw(Text(student_line, color="blue", word_gap=13.0),
                      x=48, y=166, base_h=23.0, max_right=375, wobble_y=False)

    def line_y(self, idx):
        return self.line_ys[min(max(0, idx), len(self.line_ys) - 1)]

    def draw(self, expr, x, line_idx=None, y=None, base_h=38.0, max_right=1448, wobble_y=True):
        by = self.line_y(line_idx) if y is None else y
        bh = base_h * (self.page_scale if wobble_y else 1.0)
        if wobble_y:
            by = by - 5.0 + self.page_y_drift + self.rng.uniform(-2.0, 2.0)
        w, a, d, c = expr.measure(self.bank, bh, self.rng)
        # Auto-shrink gracefully if equation would overflow right margin
        if max_right is not None and (x + w) > max_right:
            ratio = max(0.68, (max_right - x) / max(1.0, w))
            w, a, d, c = expr.measure(self.bank, bh * ratio, self.rng)
        expr.render(self.canvas, self.bank, x, by, c, self.rng)
        return (w, a, d)

    def divider(self, line_idx=None, y=None, x0=70, x1=None, color="blue"):
        if x1 is None:
            x1 = self.width - 70
        yy = (self.line_y(line_idx) - 24) if y is None else y
        if not (hasattr(self.bank, "shapes") and self.bank.shapes.render_h_line(
                self.canvas, x0, x1, yy, color=color, target_sw=1.85, rng=self.rng, alpha_scale=0.72)):
            draw_hand_stroke(canvas=self.canvas, p0=(x0, yy), p1=(x1, yy + self.rng.uniform(-2.6, 2.6)),
                             color=color, width=1.85, rng=self.rng, wobble=1.8, alpha_scale=0.72)

    def save(self, path, quality=91):
        finished = apply_scan_finish(self.canvas, seed=self.seed + 7)
        bgr = cv2.cvtColor(finished, cv2.COLOR_RGB2BGR)
        cv2.imwrite(path, bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return path
