import os
import cv2
import numpy as np

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_HDR = os.path.join(OUT_DIR, "assets", "notebook_header_src.jpg")
SRC_GREEN = os.path.join(OUT_DIR, "assets", "notebook_footer_src.jpg")

W_DEFAULT = 1500
H_DEFAULT = 2000
HEADER_H = 242
FOOTER_Y = 1796
FOOTER_H = H_DEFAULT - FOOTER_Y  # 204px
LINE_STEP = 70
FIRST_LINE_Y = 304

_CACHED_BASE = None

def _white_balance_band(band_rgb, white_sample_rgb, paper_rgb):
    """Scale band using a real blank-paper sample (keeps true forest green color!)."""
    gain = paper_rgb / np.maximum(white_sample_rgb, 60.0)
    out = np.clip(band_rgb * gain[None, None, :], 0, 255)
    r, g, b = out[:, :, 0], out[:, :, 1], out[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    w = np.clip((lum - 208.0) / 30.0, 0.0, 1.0) * np.clip((18.0 - sat) / 14.0, 0.0, 1.0)
    w3 = w[:, :, None]
    out = out * (1.0 - w3) + paper_rgb[None, None, :] * w3
    return np.clip(out, 0, 255)

def _extract_clean_green_base(width=W_DEFAULT, height=H_DEFAULT):
    if not os.path.isfile(SRC_HDR) or not os.path.isfile(SRC_GREEN):
        raise FileNotFoundError(
            "Missing assets/notebook_header_src.jpg or assets/notebook_footer_src.jpg. "
            "Supply your own notebook scans or use paper_style='plain' in NotebookPage."
        )
    raw_h = cv2.imread(SRC_HDR)
    rgb_h = cv2.cvtColor(raw_h, cv2.COLOR_BGR2RGB).astype(np.float32)
    raw = cv2.imread(SRC_GREEN)
    rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB).astype(np.float32)
    paper_rgb = np.array([245.0, 244.0, 240.0], dtype=np.float32)

    # --- Dead-flat top green header from 214343_Photos.jpg (wavy line unbroken!) ---
    src_hdr = np.array([
        [34, 434],
        [818, 418],
        [824, 540],
        [24, 540],
    ], dtype=np.float32)
    dst_hdr = np.array([
        [24, 16],
        [width - 24, 16],
        [width - 24, HEADER_H - 12],
        [24, HEADER_H - 12],
    ], dtype=np.float32)
    M_h = cv2.getPerspectiveTransform(src_hdr, dst_hdr)
    hdr_warp = cv2.warpPerspective(rgb_h, M_h, (width, HEADER_H),
                                   flags=cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_CONSTANT,
                                   borderValue=(float(paper_rgb[0]), float(paper_rgb[1]), float(paper_rgb[2])))
    # Sample blank white paper right between Subject: and Date:
    ws_hdr = np.median(hdr_warp[125:155, 680:880].reshape(-1, 3), axis=0)
    hdr_clean = _white_balance_band(hdr_warp, ws_hdr, paper_rgb)
    # Remove tiny dark desk slivers strictly outside the green banner at top edge
    r, g, b = hdr_clean[:, :, 0], hdr_clean[:, :, 1], hdr_clean[:, :, 2]
    is_green = (g - r > 10.0) & (g - b > 4.0)
    top_strip = np.zeros((HEADER_H, width), dtype=bool)
    top_strip[:46, :] = True
    hdr_clean[top_strip & (~is_green) & (0.299*r + 0.587*g + 0.114*b < 195.0)] = paper_rgb
    # Remove any faint non-green gray bleed-through strictly inside Subject:/Date: blank band
    mid_band = np.zeros((HEADER_H, width), dtype=bool)
    mid_band[105:175, :] = True
    hdr_clean[mid_band & (~is_green) & (0.299*r + 0.587*g + 0.114*b > 155.0)] = paper_rgb
    # Remove any stray red/pink ink below wavy divider on bottom edge
    red_bot = np.zeros((HEADER_H, width), dtype=bool)
    red_bot[195:, :] = True
    hdr_clean[red_bot & ((r - g) > 12.0)] = paper_rgb
    # Remove tiny left/right border shadows
    hdr_clean[:, :26, :] = paper_rgb
    hdr_clean[:, width - 26:, :] = paper_rgb
    # Clean bottom 6px seam smoothly
    hdr_clean[HEADER_H - 6:, :, :] = paper_rgb

    # --- Bottom green footer from green2_bot.jpg (y=1470..1606, x=30..885) ---
    src_ftr = np.array([
        [36, 1474],
        [878, 1480],
        [876, 1602],
        [30, 1598],
    ], dtype=np.float32)
    dst_ftr = np.array([
        [24, 14],
        [width - 24, 14],
        [width - 24, FOOTER_H - 6],
        [24, FOOTER_H - 6],
    ], dtype=np.float32)
    M_f = cv2.getPerspectiveTransform(src_ftr, dst_ftr)
    ftr_warp = cv2.warpPerspective(rgb, M_f, (width, FOOTER_H),
                                   flags=cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_CONSTANT,
                                   borderValue=(float(paper_rgb[0]), float(paper_rgb[1]), float(paper_rgb[2])))
    # Sample blank white paper in middle of footer above green bar
    ws_ftr = np.median(ftr_warp[40:95, 500:900].reshape(-1, 3), axis=0)
    ftr_clean = _white_balance_band(ftr_warp, ws_ftr, paper_rgb)
    # Clean faint left/right dark outer margin slivers (x < 40, x > width-36)
    ftr_clean[:, :38, :] = paper_rgb
    ftr_clean[:, width - 34:, :] = paper_rgb
    # Clean top 16px edge smoothly
    ftr_clean[:16, :, :] = paper_rgb

    # Smooth horizontal paper assembly
    full = np.empty((height, width, 3), dtype=np.float32)
    full[:, :, :] = paper_rgb[None, None, :]
    full[:HEADER_H, :, :] = hdr_clean
    full[FOOTER_Y:, :, :] = ftr_clean

    # Softly blend top/bottom seam transitions (6px)
    for k_i in range(6):
        a = k_i / 6.0
        full[HEADER_H - 6 + k_i] = full[HEADER_H - 6 + k_i] * (1.0 - a) + paper_rgb * a
        full[FOOTER_Y + k_i] = paper_rgb * (1.0 - a) + full[FOOTER_Y + k_i] * a

    return full

def make_green_notebook_paper(width=W_DEFAULT, height=H_DEFAULT, line_step=LINE_STEP,
                              first_line_y=FIRST_LINE_Y, seed=42):
    """Return (canvas_rgb_float32, line_ys) for a compact 1500x2000 green 'المصطفى' spiral notebook page."""
    global _CACHED_BASE
    if _CACHED_BASE is None or _CACHED_BASE.shape[:2] != (height, width):
        _CACHED_BASE = _extract_clean_green_base(width, height)

    rng = np.random.default_rng(seed)
    canvas = _CACHED_BASE.copy()

    # Subtle unique paper tone/grain per page
    gh, gw = 10, 8
    low = rng.normal(0.0, 1.8, (gh, gw)).astype(np.float32)
    low_up = cv2.resize(low, (width, height), interpolation=cv2.INTER_CUBIC)
    grain = rng.normal(0.0, 1.25, (height, width)).astype(np.float32)
    canvas = np.clip(canvas + low_up[:, :, None] + grain[:, :, None], 0, 255)

    # 22 clean horizontal ruled gray lines (y = 294 .. 1764)
    line_ys = []
    y = first_line_y
    while y <= FOOTER_Y - 22:
        line_ys.append(int(y))
        y += line_step

    line_color = np.array([174.0, 179.0, 185.0], dtype=np.float32)
    for ly in line_ys:
        alpha = 0.72 + float(rng.uniform(-0.04, 0.04))
        yj = int(rng.choice([0, 0, 0, 1]))
        ry = min(height - 1, ly + yj)
        canvas[ry:ry+2, :, :] = canvas[ry:ry+2, :, :] * (1.0 - alpha * 0.56) + line_color * (alpha * 0.56)

    return np.clip(canvas, 0, 255).astype(np.float32), line_ys

if __name__ == "__main__":
    canvas, line_ys = make_green_notebook_paper(seed=101)
    print(f"Generated green paper {canvas.shape[1]}x{canvas.shape[0]}, {len(line_ys)} lines: first={line_ys[0]}, last={line_ys[-1]}")
    prev = canvas.astype(np.uint8)
    out_prev = os.path.join(OUT_DIR, "green_paper_preview.jpg")
    cv2.imwrite(out_prev, cv2.cvtColor(prev, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])
    print(f"Saved {out_prev}")
