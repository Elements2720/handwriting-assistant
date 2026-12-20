import math
import random
import cv2
import numpy as np
from math_renderer import (
    draw_hand_stroke, draw_smooth_polyline, multiply_blend_rgba,
    recolor_ink_rgba, Text, Sub
)


def paste_hand_sketch(page, image_path, x, y, target_w=None, target_h=None, ink_mode="auto", alpha_scale=0.92):
    """Extract ink from a photographed hand-drawn graph/sketch on white paper and Multiply-blend onto page."""
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read sketch image: {image_path}")
    H, W = img.shape[:2]
    k_sz = min(61, max(25, int(min(H, W) // 18)))
    if k_sz % 2 == 0:
        k_sz += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    bg = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)
    norm = np.clip(img.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0), 0.0, 1.0)
    b, g, r = norm[:, :, 0], norm[:, :, 1], norm[:, :, 2]
    lum = 0.114 * b + 0.587 * g + 0.299 * r
    dark = np.clip(1.0 - lum, 0.0, 1.0)
    mask = ((dark > 0.14) | ((b - r > 0.06) & (dark > 0.08)) | ((r - b > 0.08) & (dark > 0.08))).astype(np.uint8)

    # Remove tiny dust specks
    num, lbls, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    clean = np.zeros_like(mask)
    for idx in range(1, num):
        if stats[idx, cv2.CC_STAT_AREA] >= 6:
            clean[lbls == idx] = 1
    if not np.any(clean):
        return (x, y, x, y)

    ys, xs = np.where(clean > 0)
    pad = 4
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(W, int(xs.max()) + 1 + pad)
    y1 = min(H, int(ys.max()) + 1 + pad)

    sub_norm = norm[y0:y1, x0:x1]
    sub_dark = dark[y0:y1, x0:x1]
    sub_mask = clean[y0:y1, x0:x1].astype(np.float32)
    alpha = np.clip(sub_mask * np.clip(sub_dark * 2.4, 0.0, 1.0), 0.0, 1.0)
    rgb = np.clip(sub_norm[:, :, ::-1] * 255.0, 0, 255)  # BGR -> RGB
    rgba = np.dstack([rgb, alpha * 255.0]).astype(np.uint8)

    gh, gw = rgba.shape[:2]
    if target_w is not None and target_h is not None:
        sc = min(target_w / max(1.0, gw), target_h / max(1.0, gh))
    elif target_w is not None:
        sc = target_w / max(1.0, gw)
    elif target_h is not None:
        sc = target_h / max(1.0, gh)
    else:
        sc = 1.0
    nw = max(4, int(round(gw * sc)))
    nh = max(4, int(round(gh * sc)))
    interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_CUBIC
    rs = cv2.resize(rgba, (nw, nh), interpolation=interp)

    if ink_mode in ("blue", "red"):
        out = recolor_ink_rgba(rs, color=ink_mode, rng=page.rng).astype(np.uint8)
    else:
        out = rs
    multiply_blend_rgba(page.canvas, out, x, y, ink_opacity=alpha_scale)
    return (x, y, x + nw, y + nh)


def draw_polyline(canvas, pts, color="blue", width=2.0, rng=None, wobble=0.75, alpha=0.86, closed=False):
    if rng is None:
        rng = random.Random()
    draw_smooth_polyline(canvas, pts, color=color, width=width, rng=rng,
                         wobble=wobble, alpha_scale=alpha, closed=closed)

def draw_dashed_line(canvas, p0, p1, color="blue", width=1.25, dash=14, gap=10, rng=None, alpha=0.40):
    if rng is None:
        rng = random.Random()
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 1:
        return
    ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
    nx, ny = -uy, ux
    end_drift = rng.uniform(-12.0, 12.0) * min(1.0, dist / 500.0)
    bow = rng.uniform(-7.0, 7.0) * min(1.0, dist / 450.0)
    wave2 = rng.uniform(-2.6, 2.6) * min(1.0, dist / 450.0)
    ph = rng.uniform(0.0, 2.0 * math.pi)
    d = 0.0
    while d < dist:
        e = min(dist, d + dash * rng.uniform(0.55, 1.55))
        t0 = d / dist
        t1 = e / dist
        off0 = (end_drift * t0 + bow * math.sin(math.pi * t0)
                + wave2 * math.sin(2.0 * math.pi * t0 + ph) * math.sin(math.pi * t0)
                + rng.uniform(-2.2, 2.2))
        off1 = (end_drift * t1 + bow * math.sin(math.pi * t1)
                + wave2 * math.sin(2.0 * math.pi * t1 + ph) * math.sin(math.pi * t1)
                + rng.uniform(-2.2, 2.2))
        pa = (x0 + ux * d + nx * off0, y0 + uy * d + ny * off0)
        pb = (x0 + ux * e + nx * off1, y0 + uy * e + ny * off1)
        a_seg = min(0.95, alpha * rng.uniform(0.68, 1.28))
        draw_hand_stroke(canvas, pa, pb, color=color, width=width, rng=rng, wobble=0.35, alpha_scale=a_seg)
        d = e + gap * rng.uniform(0.60, 1.65)

def draw_circle(canvas, cx, cy, r, color="blue", width=1.95, rng=None, segs=36):
    if rng is None:
        rng = random.Random()
    # Smooth low-frequency organic oval/hand-drawn circle imperfection
    p1 = rng.uniform(0.0, 2.0 * math.pi)
    p2 = rng.uniform(0.0, 2.0 * math.pi)
    a1 = rng.uniform(0.02, 0.06)
    a2 = rng.uniform(0.01, 0.04)
    pts = []
    for i in range(segs):
        ang = 2.0 * math.pi * i / segs
        rj = r * (1.0 + a1 * math.cos(2.0 * ang + p1) + a2 * math.sin(3.0 * ang + p2))
        pts.append((cx + rj * math.cos(ang), cy + rj * math.sin(ang)))
    draw_polyline(canvas, pts, color=color, width=width, rng=rng, wobble=0.25, alpha=0.86, closed=True)

def draw_arrow_head(canvas, p_tip, angle_rad, size=10, color="blue", width=1.9, rng=None):
    if rng is None:
        rng = random.Random()
    tx, ty = p_tip
    p1 = (tx - size * math.cos(angle_rad - 0.48), ty - size * math.sin(angle_rad - 0.48))
    p2 = (tx - size * math.cos(angle_rad + 0.48), ty - size * math.sin(angle_rad + 0.48))
    draw_smooth_polyline(canvas, [p1, (tx, ty), p2], color=color, width=width, rng=rng, wobble=0.2, alpha_scale=0.86)

def _label(page, text, x, y, color="blue", h=22.0, sub=None):
    if sub:
        page.draw(Sub(Text(text, color=color), Text(sub, color=color)), x=x, y=y, base_h=h, max_right=1490, wobble_y=False)
    else:
        page.draw(Text(text, color=color), x=x, y=y, base_h=h, max_right=1490, wobble_y=False)

def draw_ac_source(page, cx, cy, r=26, label="Vs"):
    c, rng = page.canvas, page.rng
    shapes = getattr(page.bank, "shapes", None)
    used_real = False
    if shapes and shapes.has("circ_ac"):
        res = shapes.render_component(c, "circ_ac", cx, cy, target_w=2.05 * r, target_h=2.05 * r,
                                      color="blue", rng=rng, alpha_scale=0.90)
        used_real = res is not None
    if not used_real:
        draw_circle(c, cx, cy, r, "blue", 1.95, rng)
        # Smooth sine wave inside circle
        pts = []
        for i in range(25):
            t = i / 24.0
            px = cx - r * 0.56 + t * r * 1.12
            py = cy - math.sin(t * 2 * math.pi) * r * 0.34
            pts.append((px, py))
        draw_polyline(c, pts, "blue", 1.75, rng, wobble=0.2)
    _label(page, "+", cx - r - 18, cy - r + 6, "blue", 20)
    _label(page, "-", cx - r - 16, cy + r - 2, "blue", 20)
    if label == "Vs":
        _label(page, "V", cx - r - 48, cy + 8, "blue", 24, sub="s")
    elif label:
        _label(page, label, cx - r - 56, cy + 8, "blue", 22)

def draw_dc_source(page, cx, cy, r=24, label="Vdc"):
    c, rng = page.canvas, page.rng
    draw_circle(c, cx, cy, r, "blue", 1.95, rng)
    # + on top, - on bottom
    draw_hand_stroke(c, (cx - 6, cy - 9), (cx + 6, cy - 9), "blue", 1.8, rng, 0.25)
    draw_hand_stroke(c, (cx, cy - 15), (cx, cy - 3), "blue", 1.8, rng, 0.25)
    draw_hand_stroke(c, (cx - 6, cy + 10), (cx + 6, cy + 10), "blue", 1.8, rng, 0.25)
    if label == "Vdc":
        _label(page, "V", cx + r + 8, cy + 8, "blue", 23, sub="dc")

def draw_diode_h(page, cx, cy, sz=15, direction=1, scr=False, label="D", label_sub=None):
    c, rng = page.canvas, page.rng
    d = direction
    j = lambda s=1.0: rng.uniform(-s, s)
    pts = [
        (cx - d*sz + j(0.8), cy - sz + j(0.8)),
        (cx - d*sz + j(0.8), cy + sz + j(0.8)),
        (cx + d*sz + j(0.8), cy + j(0.8)),
    ]
    draw_polyline(c, pts, "blue", 1.95, rng, wobble=0.35, closed=True)
    draw_hand_stroke(c, (cx + d*sz, cy - sz - 1), (cx + d*sz, cy + sz + 1), "blue", 2.15, rng, wobble=0.45)
    if scr:
        draw_smooth_polyline(c, [
            (cx + d*sz*0.5, cy + sz*0.35),
            (cx + d*sz*0.95, cy + sz*1.55),
            (cx + d*sz*1.38, cy + sz*1.55),
        ], "blue", 1.8, rng, wobble=0.3)
    if label:
        _label(page, label, cx - 18 if scr else cx - 12, cy - sz - 8, "blue", 21, sub=label_sub)

def draw_diode_v(page, cx, cy, sz=14, up=True, scr=False, label="D", label_sub=None):
    c, rng = page.canvas, page.rng
    d = -1 if up else 1
    j = lambda s=0.8: rng.uniform(-s, s)
    pts = [
        (cx - sz + j(), cy - d*sz + j()),
        (cx + sz + j(), cy - d*sz + j()),
        (cx + j(), cy + d*sz + j()),
    ]
    draw_polyline(c, pts, "blue", 1.95, rng, wobble=0.35, closed=True)
    draw_hand_stroke(c, (cx - sz - 1, cy + d*sz), (cx + sz + 1, cy + d*sz), "blue", 2.1, rng, wobble=0.45)
    if scr:
        draw_hand_stroke(c, (cx + sz*0.4, cy + d*sz*0.5), (cx + sz*1.55, cy + d*sz*1.0), "blue", 1.8, rng, wobble=0.35)
    if label:
        _label(page, label, cx - sz - 38, cy + 7, "blue", 20, sub=label_sub)

def draw_resistor_v(page, cx, y0, y1, amp=9, label="R"):
    c, rng = page.canvas, page.rng
    L = y1 - y0
    shapes = getattr(page.bank, "shapes", None)
    if L >= 45.0 and shapes and shapes.has("circ_res_v"):
        body_h = min(L * 0.72, 68.0)
        res = shapes.render_component(c, "circ_res_v", cx, (y0 + y1) * 0.5,
                                      target_w=max(18.0, amp * 2.2), target_h=body_h,
                                      color="blue", rng=rng, alpha_scale=0.90)
        if res is not None:
            ox, oy, ox1, oy1, _ = res
            draw_hand_stroke(c, (cx, y0), (cx, oy + 2), "blue", 1.9, rng, wobble=0.25)
            draw_hand_stroke(c, (cx, oy1 - 2), (cx, y1), "blue", 1.9, rng, wobble=0.25)
            if label:
                _label(page, label, cx + amp + 10, (y0 + y1)/2 + 8, "blue", 23)
            return
    pts = [(cx, y0), (cx, y0 + L*0.16)]
    n = 6
    for i in range(n):
        yy = y0 + L*(0.16 + 0.68*(i + 0.5)/n) + rng.uniform(-1.0, 1.0)
        xx = cx + (amp if i % 2 == 0 else -amp) + rng.uniform(-1.0, 1.0)
        pts.append((xx, yy))
    pts.extend([(cx, y0 + L*0.84), (cx, y1)])
    draw_polyline(c, pts, "blue", 1.9, rng, wobble=0.28)
    if label:
        _label(page, label, cx + amp + 8, (y0 + y1)/2 + 8, "blue", 23)

def draw_resistor_h(page, x0, x1, cy, amp=8, label="R"):
    c, rng = page.canvas, page.rng
    L = x1 - x0
    shapes = getattr(page.bank, "shapes", None)
    if L >= 45.0 and shapes and shapes.has("circ_res_h"):
        body_w = min(L * 0.72, 68.0)
        res = shapes.render_component(c, "circ_res_h", (x0 + x1) * 0.5, cy,
                                      target_w=body_w, target_h=max(16.0, amp * 2.2),
                                      color="blue", rng=rng, alpha_scale=0.90)
        if res is not None:
            ox, oy, ox1, oy1, _ = res
            draw_hand_stroke(c, (x0, cy), (ox + 2, cy), "blue", 1.9, rng, wobble=0.25)
            draw_hand_stroke(c, (ox1 - 2, cy), (x1, cy), "blue", 1.9, rng, wobble=0.25)
            if label:
                _label(page, label, (x0 + x1)/2 - 8, cy - amp - 8, "blue", 22)
            return
    pts = [(x0, cy), (x0 + L*0.14, cy)]
    n = 6
    for i in range(n):
        xx = x0 + L*(0.14 + 0.72*(i + 0.5)/n) + rng.uniform(-1.0, 1.0)
        yy = cy + (-amp if i % 2 == 0 else amp) + rng.uniform(-1.0, 1.0)
        pts.append((xx, yy))
    pts.extend([(x0 + L*0.86, cy), (x1, cy)])
    draw_polyline(c, pts, "blue", 1.9, rng, wobble=0.28)
    if label:
        _label(page, label, (x0 + x1)/2 - 8, cy - amp - 8, "blue", 22)

def draw_inductor_h(page, x0, x1, cy, r=10, label="L"):
    c, rng = page.canvas, page.rng
    L = x1 - x0
    shapes = getattr(page.bank, "shapes", None)
    if L >= 45.0 and shapes and shapes.has("circ_ind_h"):
        body_w = min(L * 0.80, 68.0)
        res = shapes.render_component(c, "circ_ind_h", (x0 + x1) * 0.5, cy - r * 0.35,
                                      target_w=body_w, target_h=max(16.0, r * 2.2),
                                      color="blue", rng=rng, alpha_scale=0.90)
        if res is not None:
            ox, oy, ox1, oy1, _ = res
            draw_hand_stroke(c, (x0, cy), (ox + 2, cy), "blue", 1.9, rng, wobble=0.25)
            draw_hand_stroke(c, (ox1 - 2, cy), (x1, cy), "blue", 1.9, rng, wobble=0.25)
            if label:
                _label(page, label, (x0 + x1)/2 - 6, cy - r*1.5 - 8, "blue", 22)
            return
    n = 4
    w = (x1 - x0) / n
    pts = []
    for i in range(n):
        cx = x0 + w * (i + 0.5)
        r_i = r * rng.uniform(0.92, 1.08)
        for k in range(13):
            ang = math.pi + math.pi * k / 12.0  # upper bumps
            pts.append((cx + (w*0.51)*math.cos(ang), cy + r_i*1.35*math.sin(ang)))
    draw_polyline(c, pts, "blue", 1.9, rng, wobble=0.25)
    if label:
        _label(page, label, (x0 + x1)/2 - 6, cy - r*1.5 - 8, "blue", 22)

def draw_inductor_v(page, cx, y0, y1, r=10, label="L"):
    c, rng = page.canvas, page.rng
    L = y1 - y0
    shapes = getattr(page.bank, "shapes", None)
    if L >= 45.0 and shapes and shapes.has("circ_ind_v"):
        body_h = min(L * 0.80, 68.0)
        res = shapes.render_component(c, "circ_ind_v", cx + r * 0.30, (y0 + y1) * 0.5,
                                      target_w=max(16.0, r * 2.2), target_h=body_h,
                                      color="blue", rng=rng, alpha_scale=0.90)
        if res is not None:
            ox, oy, ox1, oy1, _ = res
            draw_hand_stroke(c, (cx, y0), (cx, oy + 2), "blue", 1.9, rng, wobble=0.25)
            draw_hand_stroke(c, (cx, oy1 - 2), (cx, y1), "blue", 1.9, rng, wobble=0.25)
            if label:
                _label(page, label, cx + r*1.6 + 8, (y0 + y1)/2 + 8, "blue", 22)
            return
    n = 4
    h = (y1 - y0) / n
    pts = []
    for i in range(n):
        cy = y0 + h * (i + 0.5)
        r_i = r * rng.uniform(0.92, 1.08)
        for k in range(13):
            ang = -math.pi/2 + math.pi * k / 12.0  # right bumps
            pts.append((cx + r_i*1.3*math.cos(ang), cy + (h*0.51)*math.sin(ang)))
    draw_polyline(c, pts, "blue", 1.9, rng, wobble=0.25)
    if label:
        _label(page, label, cx + r*1.5 + 8, (y0 + y1)/2 + 8, "blue", 22)

# ============ Pre-built Compact Circuit Schematics (~310x165) ============

def draw_hw_rectifier(page, x, y, load="R", scr=False, freewheel=False):
    c, rng = page.canvas, page.rng
    w, h = 285, 138
    xL, xR = x + 46, x + w - 42
    yT, yB = y + 26, y + h

    # AC source on left
    src_y = (yT + yB) * 0.5
    draw_hand_stroke(c, (xL, yT), (xL, src_y - 24), "blue", 2.0, rng)
    draw_ac_source(page, xL, src_y, r=24, label="Vs")
    draw_hand_stroke(c, (xL, src_y + 24), (xL, yB), "blue", 2.0, rng)

    # Bottom return wire
    draw_hand_stroke(c, (xL, yB), (xR, yB), "blue", 2.0, rng)

    # Top wire + diode/SCR
    if freewheel:
        dx = xL + 78
        draw_hand_stroke(c, (xL, yT), (dx - 15, yT), "blue", 2.0, rng)
        draw_diode_h(page, dx, yT, sz=13, scr=scr, label="D", label_sub="1")
        fwx = xL + 150
        draw_hand_stroke(c, (dx + 15, yT), (xR, yT), "blue", 2.0, rng)
        # Freewheeling diode D2 vertical
        draw_hand_stroke(c, (fwx, yT), (fwx, src_y - 13), "blue", 2.0, rng)
        draw_diode_v(page, fwx, src_y, sz=12, up=True, label="D", label_sub="2")
        draw_hand_stroke(c, (fwx, src_y + 13), (fwx, yB), "blue", 2.0, rng)
    else:
        dx = xL + 84
        draw_hand_stroke(c, (xL, yT), (dx - 14, yT), "blue", 2.0, rng)
        draw_diode_h(page, dx, yT, sz=14, scr=scr, label="SCR" if scr else "D")
        draw_hand_stroke(c, (dx + 14, yT), (xR, yT), "blue", 2.0, rng)

    # Load branch on right
    if load == "R":
        draw_resistor_v(page, xR, yT, yB, label="R")
    elif load == "RL":
        ym = (yT + yB) * 0.5
        draw_resistor_v(page, xR, yT, ym, amp=8, label="R")
        draw_inductor_v(page, xR, ym, yB, r=8, label="L")
    elif load == "RL_DC":
        y1 = yT + 44
        draw_hand_stroke(c, (xL + 98, yT), (xL + 114, yT), "blue", 2.0, rng)
        draw_resistor_v(page, xR, yT, y1 + 4, amp=7, label="R")
        draw_inductor_v(page, xR, y1 + 4, yB - 48, r=7, label="L")
        draw_dc_source(page, xR, yB - 26, r=19, label="Vdc")
        draw_hand_stroke(c, (xR, yB - 7), (xR, yB), "blue", 2.0, rng)
    elif load == "L_DC":
        draw_inductor_v(page, xR, yT, yB - 54, r=8, label="L")
        draw_dc_source(page, xR, yB - 30, r=20, label="Vdc")
        draw_hand_stroke(c, (xR, yB - 10), (xR, yB), "blue", 2.0, rng)

    # Vo arrow/polarity
    if load in ("R", "RL"):
        _label(page, "+", xR - 22, yT + 20, "red", 18)
        _label(page, "-", xR - 20, yB - 6, "red", 18)
        _label(page, "V", xR - 36, src_y + 8, "red", 20, sub="o")

def draw_fw_bridge(page, x, y, load="RL", scr=False, dc=False):
    c, rng = page.canvas, page.rng
    cx_b, cy_b = x + 150, y + 84
    w, h = 116, 108
    # Bridge diamond/rectangle: two vertical legs at cx_b-42, cx_b+42
    x1, x2 = cx_b - 42, cx_b + 42
    yT, yB = cy_b - 52, cy_b + 52
    yM = cy_b

    # AC source far left
    sx = x + 38
    draw_hand_stroke(c, (sx, yM - 22), (sx, yM - 34), "blue", 2.0, rng)
    draw_ac_source(page, sx, yM, r=22, label="Vs")
    draw_hand_stroke(c, (sx, yM + 22), (sx, yM + 34), "blue", 2.0, rng)
    # Connect AC source to bridge legs
    draw_hand_stroke(c, (sx, yM - 34), (x1, yM - 34), "blue", 1.9, rng)
    draw_hand_stroke(c, (x1, yM - 34), (x1, yM - 18), "blue", 1.9, rng)
    draw_hand_stroke(c, (sx, yM + 34), (x2, yM + 34), "blue", 1.9, rng)
    draw_hand_stroke(c, (x2, yM + 34), (x2, yM + 18), "blue", 1.9, rng)

    # Top and bottom DC bus wires
    draw_hand_stroke(c, (x1, yT), (x + 290, yT), "blue", 2.0, rng)
    draw_hand_stroke(c, (x1, yB), (x + 290, yB), "blue", 2.0, rng)

    # Left leg diodes (D4 bottom, D1 top)
    draw_hand_stroke(c, (x1, yT), (x1, yT + 14), "blue", 1.9, rng)
    draw_diode_v(page, x1, yT + 26, sz=10, up=True, scr=scr, label="")
    draw_hand_stroke(c, (x1, yT + 38), (x1, yB - 38), "blue", 1.9, rng)
    draw_diode_v(page, x1, yB - 26, sz=10, up=True, scr=scr, label="")
    draw_hand_stroke(c, (x1, yB - 14), (x1, yB), "blue", 1.9, rng)

    # Right leg diodes (D2 bottom, D3 top)
    draw_hand_stroke(c, (x2, yT), (x2, yT + 14), "blue", 1.9, rng)
    draw_diode_v(page, x2, yT + 26, sz=10, up=True, scr=scr, label="")
    draw_hand_stroke(c, (x2, yT + 38), (x2, yB - 38), "blue", 1.9, rng)
    draw_diode_v(page, x2, yB - 26, sz=10, up=True, scr=scr, label="")
    draw_hand_stroke(c, (x2, yB - 14), (x2, yB), "blue", 1.9, rng)

    # Load branch on far right
    lx = x + 290
    if load == "R":
        draw_resistor_v(page, lx, yT, yB, amp=8, label="R")
    elif dc:
        draw_resistor_v(page, lx, yT, yT + 40, amp=7, label="R")
        draw_inductor_v(page, lx, yT + 40, yB - 42, r=7, label="L")
        draw_dc_source(page, lx, yB - 22, r=18, label="Vdc")
        draw_hand_stroke(c, (lx, yB - 4), (lx, yB), "blue", 2.0, rng)
    else:
        draw_resistor_v(page, lx, yT, yM, amp=8, label="R")
        draw_inductor_v(page, lx, yM, yB, r=8, label="L")

# ============ Freehand ("كروكي") Waveform Plotters ============

def _sketch_arrow_tip(canvas, tip, angle_rad, color="blue", width=1.9, rng=None):
    """Draw a quick imperfect hand-sketched arrowhead with asymmetric arm lengths and angles."""
    if rng is None:
        rng = random.Random()
    tx, ty = float(tip[0]), float(tip[1])
    l1 = rng.uniform(7.5, 12.5)
    l2 = rng.uniform(7.5, 12.5)
    a1 = rng.uniform(0.36, 0.58)
    a2 = rng.uniform(0.36, 0.58)
    p1 = (tx - l1 * math.cos(angle_rad - a1), ty - l1 * math.sin(angle_rad - a1))
    p2 = (tx - l2 * math.cos(angle_rad + a2), ty - l2 * math.sin(angle_rad + a2))
    j_tx = tx + rng.uniform(-0.8, 0.8)
    j_ty = ty + rng.uniform(-0.8, 0.8)
    draw_smooth_polyline(canvas, [p1, (j_tx, j_ty), p2], color=color, width=width,
                         rng=rng, wobble=0.35, alpha_scale=0.84)


def _draw_loose_zero(canvas, xa, xb, y_fn, color="blue", width=2.0, rng=None):
    """Trace a hasty flat zero-interval with slight organic vertical wander and landing slop."""
    if rng is None:
        rng = random.Random()
    if xb - xa < 6.0:
        return
    sx = xa + rng.uniform(-3.0, 4.0)
    ex = xb + rng.uniform(-4.0, 3.0)
    if ex - sx < 5.0:
        return
    n = max(6, int((ex - sx) / 28.0))
    bow = rng.uniform(-3.8, 3.8)
    w2 = rng.uniform(-2.2, 2.2)
    ph = rng.uniform(0.0, 2.0 * math.pi)
    y_l = rng.uniform(-2.4, 2.4)
    y_r = rng.uniform(-2.4, 2.4)
    pts = []
    for k in range(n + 1):
        t = k / n
        px = sx + (ex - sx) * t
        env = math.sin(math.pi * t)
        dy = (y_l * (1.0 - t) + y_r * t) + env * (bow + w2 * math.sin(2.0 * math.pi * t + ph))
        pts.append((px, y_fn(px) + dy))
    draw_smooth_polyline(canvas, pts, color=color, width=width, rng=rng, wobble=2.0, alpha_scale=0.85)


class _SketchWave:
    """Organic hand-drawn phase grid so sine lobes, pulses, and labels share raw human spacing."""
    def __init__(self, ox, T, n_halves=6, rng=None, _from_copy=False):
        self.ox = float(ox)
        self.T = float(T)
        self.n_halves = int(n_halves)
        self.rng = rng or random.Random()
        self.knots = [self.ox]
        self.amp_muls = []
        self.skews = []
        self.powers = []
        self.bulges = []
        self.y_zeros = [self.rng.uniform(-3.0, 3.0)]
        if not _from_copy:
            half_T = self.T * 0.5
            for _ in range(n_halves):
                w = half_T * self.rng.uniform(0.86, 1.16)
                self.knots.append(self.knots[-1] + w)
                self.amp_muls.append(self.rng.uniform(0.85, 1.14))
                self.skews.append(self.rng.uniform(-0.14, 0.14))
                self.powers.append(self.rng.uniform(0.86, 1.10))
                self.bulges.append(self.rng.uniform(-0.09, 0.09))
                self.y_zeros.append(self.rng.uniform(-2.8, 2.8))

    def fork(self, rng, x_jitter=10.0, amp_jitter=0.12):
        """Return a rough by-eye aligned sibling wave for stacked waveforms on the same page."""
        child = _SketchWave(self.ox, self.T, self.n_halves, rng=rng, _from_copy=True)
        half_T = self.T * 0.5
        min_w = 0.55 * half_T
        child.knots = [self.knots[0] + rng.uniform(-3.0, 3.0)]
        for i in range(1, len(self.knots)):
            target = self.knots[i] + rng.uniform(-x_jitter, x_jitter)
            child.knots.append(max(child.knots[-1] + min_w, target))
        child.amp_muls = [
            max(0.78, min(1.22, a * rng.uniform(1.0 - amp_jitter, 1.0 + amp_jitter)))
            for a in self.amp_muls
        ]
        child.skews = [
            max(-0.17, min(0.17, s + rng.uniform(-0.05, 0.05)))
            for s in self.skews
        ]
        child.powers = [
            max(0.82, min(1.14, p + rng.uniform(-0.07, 0.07)))
            for p in self.powers
        ]
        child.bulges = [
            max(-0.12, min(0.12, b + rng.uniform(-0.05, 0.05)))
            for b in self.bulges
        ]
        child.y_zeros = [rng.uniform(-3.0, 3.0) for _ in self.y_zeros]
        return child

    def x_at(self, ph):
        """Map continuous phase (radians) to canvas x with organic per-lobe width."""
        u = max(0.0, ph / math.pi)
        idx = int(u)
        if idx >= len(self.knots) - 1:
            idx = len(self.knots) - 2
        frac = u - idx
        return self.knots[idx] + frac * (self.knots[idx + 1] - self.knots[idx])

    def lobe_params(self, idx, extra_rng=None):
        idx = min(max(0, idx), len(self.amp_muls) - 1)
        am = self.amp_muls[idx]
        sk = self.skews[idx]
        pw = self.powers[idx]
        bg = self.bulges[idx]
        if extra_rng is not None:
            am *= extra_rng.uniform(0.96, 1.04)
            sk += extra_rng.uniform(-0.025, 0.025)
            pw += extra_rng.uniform(-0.03, 0.03)
            bg += extra_rng.uniform(-0.02, 0.02)
        return am, max(-0.17, min(0.17, sk)), max(0.82, min(1.14, pw)), max(-0.12, min(0.12, bg))

    def sine_val(self, ph, amp, extra_rng=None, cache=None):
        ph_c = max(0.0, ph)
        idx = int(ph_c / math.pi)
        frac = (ph_c / math.pi) - idx
        if cache is not None and idx in cache:
            am, sk, pw, bg = cache[idx]
        else:
            am, sk, pw, bg = self.lobe_params(idx, extra_rng)
            if cache is not None:
                cache[idx] = (am, sk, pw, bg)
        f_skew = max(0.0, min(1.0, frac + sk * math.sin(math.pi * frac)))
        base = max(0.0, math.sin(math.pi * f_skew))
        shaped = (base ** pw) * (1.0 + bg * math.sin(2.0 * math.pi * f_skew))
        sign = 1.0 if (idx % 2 == 0) else -1.0
        # Smooth knot baseline wander near zero crossings
        y0 = self.y_zeros[min(idx, len(self.y_zeros) - 1)]
        y1 = self.y_zeros[min(idx + 1, len(self.y_zeros) - 1)]
        z_off = y0 * (1.0 - frac) + y1 * frac
        return sign * amp * am * shaped + z_off

    def sine_pts(self, y_fn, amp, ph_max, n_pts=150, mode="full", rng=None):
        """Return dense smooth polyline points for full / half-rectified / negative-half sine."""
        cache = {}
        drift_ph = rng.uniform(0.0, 2.0 * math.pi) if rng else 0.0
        drift_a = rng.uniform(1.5, 3.2) if rng else 0.0
        pts = []
        for k in range(n_pts + 1):
            ph = ph_max * k / n_pts
            px = self.x_at(ph)
            v = self.sine_val(ph, amp, extra_rng=rng, cache=cache)
            if mode == "pos" and v < 0.0:
                v = drift_a * math.sin(ph * 0.85 + drift_ph)
            elif mode == "neg" and v > 0.0:
                v = drift_a * math.sin(ph * 0.85 + drift_ph)
            pts.append((px, y_fn(px) - v))
        return pts

    def lobe_pts(self, y_fn, lobe_idx, amp, rng, n_pts=44, start_overshoot=True, end_overshoot=True):
        """Return points for a single independent hand-sketched half-cycle hump with slight landing error."""
        am, sk, pw, bg = self.lobe_params(lobe_idx, extra_rng=rng)
        sign = 1.0 if (lobe_idx % 2 == 0) else -1.0
        xa = self.knots[min(lobe_idx, len(self.knots) - 1)]
        xb = self.knots[min(lobe_idx + 1, len(self.knots) - 1)]
        s_dx = rng.uniform(-4.0, 4.0) if start_overshoot else 0.0
        e_dx = rng.uniform(-4.0, 4.0) if end_overshoot else 0.0
        s_dy = rng.uniform(-3.5, 3.5) if start_overshoot else 0.0
        e_dy = rng.uniform(-3.5, 3.5) if end_overshoot else 0.0
        pts = []
        for k in range(n_pts + 1):
            frac = k / n_pts
            px = (xa + s_dx) + ((xb + e_dx) - (xa + s_dx)) * frac
            f_skew = max(0.0, min(1.0, frac + sk * math.sin(math.pi * frac)))
            base = max(0.0, math.sin(math.pi * f_skew))
            shaped = (base ** pw) * (1.0 + bg * math.sin(2.0 * math.pi * f_skew))
            end_err = s_dy * ((1.0 - frac) ** 2.2) + e_dy * (frac ** 2.2)
            v = sign * amp * am * shaped + end_err
            pts.append((px, y_fn(px) - v))
        return pts


def _axes(page, ox, oy, width, up_h, dn_h, title=None, title_color="red", show_wt=True, title_dx=-72):
    """Draw tilted, real-ink hand-sketched axes; returns y_axis(x) helper."""
    c, rng = page.canvas, page.rng
    y_tilt = rng.uniform(-9.5, 11.5)
    x_tilt = rng.uniform(-6.5, 6.5)
    up_j = up_h + rng.uniform(-6.0, 8.0)
    dn_j = dn_h + rng.uniform(-6.0, 8.0)

    # Vertical y-axis with noticeable hand lean + smoothed real tremor
    x_bot = ox + x_tilt * 0.55
    x_top = ox - x_tilt * 0.55
    y_bot = oy + dn_j
    y_top = oy - up_j
    v_pts = [
        (x_bot + (x_top - x_bot) * (k / 17.0), y_bot + (y_top - y_bot) * (k / 17.0))
        for k in range(18)
    ]
    draw_smooth_polyline(c, v_pts, "blue", 2.0, rng, wobble=rng.uniform(2.4, 3.6), alpha_scale=0.84)
    ang_v = math.atan2(y_top - y_bot, x_top - x_bot)
    _sketch_arrow_tip(c, (x_top, y_top), ang_v, color="blue", width=1.85, rng=rng)

    # Horizontal x-axis: prefer real drawn ShapeBank line warped by y_tilt
    shapes = getattr(page.bank, "shapes", None)
    x0_ax = ox - 18.0
    x1_ax = ox + width
    used_real = False
    if shapes:
        used_real = shapes.render_h_line(
            c, x0_ax, x1_ax, oy, color="blue", target_sw=2.05,
            rng=rng, alpha_scale=0.84, tilt_px=y_tilt
        )
    if not used_real:
        draw_hand_stroke(c, (x0_ax, oy), (x1_ax, oy + y_tilt),
                         "blue", 2.0, rng, wobble=3.6, alpha_scale=0.84)
    ang_h = math.atan2(y_tilt, x1_ax - x0_ax)
    _sketch_arrow_tip(c, (x1_ax, oy + y_tilt), ang_h, color="blue", width=1.85, rng=rng)

    if show_wt:
        _label(page, "ωt", x1_ax + rng.uniform(7, 13), oy + y_tilt + rng.uniform(4, 10), "blue", 23)
    if title:
        ty = oy + rng.uniform(4, 11)
        tx = ox + title_dx + rng.uniform(-3, 3)
        if isinstance(title, tuple):
            _label(page, title[0], tx, ty, title_color, 27, sub=title[1])
        else:
            _label(page, title, tx, ty, title_color, 27)
    _label(page, "0", ox - 20 + rng.uniform(-3, 3), oy + 14 + rng.uniform(-2, 4), "blue", 18)
    return lambda px: oy + y_tilt * ((px - ox) / max(1.0, float(width)))


def _sketch_square_wave(canvas, intervals, y_fn, i_h, color="blue", width=2.2, rng=None):
    """Draw a raw freehand square wave with slanted risers, uneven/slanted tops, rounded corners & overshoot."""
    if rng is None:
        rng = random.Random()
    pts = []
    n = len(intervals)
    for idx, (xa, xb, high) in enumerate(intervals):
        y_base_a = y_fn(xa)
        y_base_b = y_fn(xb)
        if high:
            h_avg = i_h * rng.uniform(0.86, 1.14)
            h_delta = rng.uniform(-8.0, 8.0)
            h_left = max(18.0, h_avg - h_delta * 0.5)
            h_right = max(18.0, h_avg + h_delta * 0.5)
            bow = rng.uniform(-6.5, 6.5)
            # Visibly slanted rising & falling edges
            x_top_a = xa + rng.uniform(-5.5, 12.0) if idx > 0 else xa + rng.uniform(-1.5, 2.0)
            x_top_b = xb + rng.uniform(-11.5, 6.5) if idx < n - 1 else xb
            if idx == 0:
                pts.append((x_top_a, y_base_a - h_left))
            else:
                ov_l = rng.uniform(0.0, 3.2)
                pts.append((xa + (x_top_a - xa) * 0.16, y_base_a - 6.0))
                pts.append((x_top_a - (x_top_a - xa) * 0.12, y_base_a - h_left + 8.5))
                pts.append((x_top_a + rng.uniform(6.0, 10.0), y_base_a - h_left - ov_l))
            # Slanted + bowed top span
            m_steps = max(5, int(abs(x_top_b - x_top_a) / 34.0))
            for s in range(1, m_steps):
                t = s / m_steps
                px = x_top_a + (x_top_b - x_top_a) * t
                h_t = h_left * (1.0 - t) + h_right * t
                py = y_fn(px) - h_t + bow * math.sin(math.pi * t)
                pts.append((px, py))
            if idx < n - 1:
                ov_r = rng.uniform(0.0, 3.0)
                pts.append((x_top_b - rng.uniform(6.0, 10.0), y_base_b - h_right - ov_r))
                pts.append((x_top_b + (xb - x_top_b) * 0.14, y_base_b - h_right + 8.5))
                pts.append((xb, y_base_b - 6.5))
            else:
                pts.append((x_top_b, y_base_b - h_right))
        else:
            bow = rng.uniform(-3.6, 3.6)
            x_lo_a = xa + (rng.uniform(5.0, 9.0) if idx > 0 else 0.0)
            x_lo_b = xb - (rng.uniform(5.0, 9.0) if idx < n - 1 else 0.0)
            pts.append((x_lo_a, y_base_a + rng.uniform(-2.6, 2.6)))
            m_steps = max(4, int(abs(x_lo_b - x_lo_a) / 38.0))
            for s in range(1, m_steps):
                t = s / m_steps
                px = x_lo_a + (x_lo_b - x_lo_a) * t
                pts.append((px, y_fn(px) + bow * math.sin(math.pi * t)))
            pts.append((x_lo_b, y_base_b + rng.uniform(-2.6, 2.6)))
    draw_smooth_polyline(canvas, pts, color=color, width=width, rng=rng, wobble=2.1, alpha_scale=0.87)


def plot_hw_r_waveforms(page, y_start):
    c, rng = page.canvas, page.rng
    ox, W = 230, 1060
    T = 400.0  # 2π width
    amp = 74.0
    sw = _SketchWave(ox, T, n_halves=6, rng=rng)
    sw_vo = sw.fork(rng, x_jitter=10.0)
    sw_vd = sw.fork(rng, x_jitter=11.0)
    ph_max = 2.5 * 2.0 * math.pi

    # 1) Vs
    y1 = y_start + 82
    yf1 = _axes(page, ox, y1, W, 94, 90, ("V", "s"))
    pts = sw.sine_pts(yf1, amp, ph_max, n_pts=165, mode="full", rng=rng)
    draw_polyline(c, pts, "blue", 2.2, rng, wobble=2.8)
    _label(page, "Vm", ox - 46 + rng.uniform(-3, 3), y1 - amp + rng.uniform(5, 11), "blue", 20)
    _label(page, "-Vm", ox - 58 + rng.uniform(-3, 3), y1 + amp + rng.uniform(3, 9), "blue", 20)
    _label(page, "π", sw.x_at(math.pi) - 8 + rng.uniform(-3, 3), yf1(sw.x_at(math.pi)) + 27, "blue", 22)
    _label(page, "2π", sw.x_at(2 * math.pi) - 14 + rng.uniform(-3, 3), yf1(sw.x_at(2 * math.pi)) + 27, "blue", 22)

    # 2) Vo — independent hand-sketched positive humps + loose zero traces
    y2 = y_start + 290
    yf2 = _axes(page, ox, y2, W, 92, 42, ("V", "o"))
    for li in (0, 2, 4):
        pts_l = sw_vo.lobe_pts(yf2, li, amp, rng, n_pts=44)
        draw_polyline(c, pts_l, "blue", 2.2, rng, wobble=2.5)
    for li in (1, 3):
        _draw_loose_zero(c, sw_vo.x_at(li * math.pi), sw_vo.x_at((li + 1) * math.pi), yf2, "blue", 2.0, rng)
    _label(page, "Vm", ox - 46 + rng.uniform(-3, 3), y2 - amp + rng.uniform(5, 11), "blue", 20)
    _label(page, "π", sw_vo.x_at(math.pi) - 8 + rng.uniform(-3, 3), yf2(sw_vo.x_at(math.pi)) + 27, "blue", 22)
    _label(page, "2π", sw_vo.x_at(2 * math.pi) - 14 + rng.uniform(-3, 3), yf2(sw_vo.x_at(2 * math.pi)) + 27, "blue", 22)

    # 3) Vd — loose zero traces + independent negative humps
    y3 = y_start + 468
    yf3 = _axes(page, ox, y3, W, 42, 92, ("V", "d"))
    for li in (0, 2, 4):
        _draw_loose_zero(c, sw_vd.x_at(li * math.pi), sw_vd.x_at((li + 1) * math.pi), yf3, "blue", 2.0, rng)
    for li in (1, 3):
        pts_l = sw_vd.lobe_pts(yf3, li, amp, rng, n_pts=44)
        draw_polyline(c, pts_l, "blue", 2.2, rng, wobble=2.5)
    _label(page, "-Vm", ox - 58 + rng.uniform(-3, 3), y3 + amp + rng.uniform(3, 9), "blue", 20)
    _label(page, "π", sw_vd.x_at(math.pi) - 8 + rng.uniform(-3, 3), yf3(sw_vd.x_at(math.pi)) - 11, "blue", 22)
    _label(page, "2π", sw_vd.x_at(2 * math.pi) - 14 + rng.uniform(-3, 3), yf3(sw_vd.x_at(2 * math.pi)) - 11, "blue", 22)

    # Staggered vertical hand-flicked dashed guide lines
    for m in (1, 2, 3, 4):
        xx = sw.x_at(m * math.pi)
        yt = y1 - 80 + rng.uniform(-16, 16)
        yb = y3 + 80 + rng.uniform(-16, 16)
        draw_dashed_line(c, (xx, yt), (xx, yb), "blue", 1.15, alpha=0.26, rng=rng)


def plot_hw_rl_waveforms(page, y_start):
    c, rng = page.canvas, page.rng
    ox, W = 250, 1060
    T = 470.0
    amp = 78.0
    beta_rad = 3.50
    sw = _SketchWave(ox, T, n_halves=6, rng=rng)
    sw_vo = sw.fork(rng, x_jitter=8.5)
    sw_vr = sw.fork(rng, x_jitter=8.5)
    sw_vl = sw.fork(rng, x_jitter=8.5)
    sw_vd = sw.fork(rng, x_jitter=8.5)
    ph_max = 2.1 * 2.0 * math.pi

    ys = [y_start + 95, y_start + 355, y_start + 615, y_start + 875, y_start + 1140]

    # 1) Vs & Io
    yf0 = _axes(page, ox, ys[0], W, 98, 92, ("V", "s"))
    _label(page, "I", ox - 122 + rng.uniform(-4, 4), ys[0] + rng.uniform(5, 11), "red", 26, sub="o")
    pts_vs = sw.sine_pts(yf0, amp, ph_max, n_pts=165, mode="full", rng=rng)
    draw_polyline(c, pts_vs, "blue", 2.1, rng, wobble=2.8)

    # Asymmetric organic current pulse Io on [0, β] and [2π, 2π+β]
    def _io_pulse(wave_obj, yf, ph_shift, h_scale=72.0):
        pts_i = []
        a_mul = rng.uniform(0.86, 1.15)
        sk = rng.uniform(-0.14, 0.14)
        p_exp = rng.uniform(0.80, 1.22)
        s_dx = rng.uniform(-3.0, 3.0)
        e_dx = rng.uniform(-3.0, 3.0)
        s_dy = rng.uniform(-2.6, 2.6)
        e_dy = rng.uniform(-2.6, 2.6)
        for k in range(56):
            u = k / 55.0
            ph = beta_rad * max(0.0, min(1.0, u + sk * math.sin(math.pi * u)))
            cur = 0.935 * (math.sin(ph - 0.361) + math.sin(0.361) * math.exp(-ph / 0.377))
            cur = (max(0.0, cur) ** p_exp) * a_mul
            px_base = wave_obj.x_at(ph_shift + beta_rad * u)
            px = px_base + s_dx * (1.0 - u) + e_dx * u
            dy_end = s_dy * ((1.0 - u) ** 2.2) + e_dy * (u ** 2.2)
            pts_i.append((px, yf(px) - cur * h_scale + dy_end))
        return pts_i

    draw_polyline(c, _io_pulse(sw, yf0, 0.0), "red", 2.25, rng, wobble=2.4)
    draw_polyline(c, _io_pulse(sw, yf0, 2 * math.pi), "red", 2.25, rng, wobble=2.4)

    x_pi = sw.x_at(math.pi)
    x_b = sw.x_at(beta_rad)
    x_2pi = sw.x_at(2 * math.pi)
    _label(page, "Vm", ox - 46 + rng.uniform(-3, 3), ys[0] - amp + 6, "blue", 19)
    _label(page, "-Vm", ox - 58 + rng.uniform(-3, 3), ys[0] + amp + 6, "blue", 19)
    _label(page, "π", x_pi - 8, yf0(x_pi) + 25, "blue", 21)
    _label(page, "β", x_b + 3, yf0(x_b) - 9, "red", 21)
    _label(page, "2π", x_2pi - 14, yf0(x_2pi) + 25, "blue", 21)

    # 2) Vo — conducting wave with slanted hasty return stroke at β (never a vertical 90° wall)
    yf1 = _axes(page, ox, ys[1], W, 94, 72, ("V", "o"))
    cache_vo = {}
    for cyc_start in (0.0, 2.0 * math.pi):
        ph_end = min(ph_max, cyc_start + beta_rad)
        pts_vo = []
        n_s = 64 if ph_end - cyc_start > 1.5 else 24
        for k in range(n_s):
            ph = cyc_start + (ph_end - cyc_start) * k / max(1, n_s - 1)
            px = sw_vo.x_at(ph)
            v = sw_vo.sine_val(ph, amp, extra_rng=rng, cache=cache_vo)
            pts_vo.append((px, yf1(px) - v))
        if ph_end >= cyc_start + beta_rad - 1e-3:
            last_x, last_y = pts_vo[-1]
            dx_ret = rng.uniform(6.0, 13.5)
            ov = rng.uniform(0.8, 3.0)
            pts_vo.append((last_x + dx_ret * 0.42, (last_y + yf1(last_x + dx_ret * 0.42)) * 0.5))
            pts_vo.append((last_x + dx_ret, yf1(last_x + dx_ret) - ov))
        draw_polyline(c, pts_vo, "blue", 2.2, rng, wobble=2.5)
        if cyc_start == 0.0:
            _draw_loose_zero(c, sw_vo.x_at(beta_rad) + 8, sw_vo.x_at(2.0 * math.pi), yf1, "blue", 2.0, rng)
        elif ph_max > cyc_start + beta_rad:
            _draw_loose_zero(c, sw_vo.x_at(cyc_start + beta_rad) + 8, sw_vo.x_at(ph_max), yf1, "blue", 2.0, rng)
    _label(page, "π", sw_vo.x_at(math.pi) - 8, yf1(sw_vo.x_at(math.pi)) + 25, "blue", 21)
    _label(page, "β", sw_vo.x_at(beta_rad) + 3, yf1(sw_vo.x_at(beta_rad)) - 9, "blue", 21)
    _label(page, "2π", sw_vo.x_at(2 * math.pi) - 14, yf1(sw_vo.x_at(2 * math.pi)) + 25, "blue", 21)

    # 3) VR (same organic shape as Io)
    yf2 = _axes(page, ox, ys[2], W, 92, 42, ("V", "R"))
    draw_polyline(c, _io_pulse(sw_vr, yf2, 0.0, 69.0), "blue", 2.2, rng, wobble=2.4)
    draw_polyline(c, _io_pulse(sw_vr, yf2, 2 * math.pi, 69.0), "blue", 2.2, rng, wobble=2.4)
    _draw_loose_zero(c, sw_vr.x_at(beta_rad) + 4, sw_vr.x_at(2 * math.pi), yf2, "blue", 1.95, rng)
    _label(page, "π", sw_vr.x_at(math.pi) - 8, yf2(sw_vr.x_at(math.pi)) + 25, "blue", 21)
    _label(page, "β", sw_vr.x_at(beta_rad) + 3, yf2(sw_vr.x_at(beta_rad)) + 25, "blue", 21)
    _label(page, "2π", sw_vr.x_at(2 * math.pi) - 14, yf2(sw_vr.x_at(2 * math.pi)) + 25, "blue", 21)

    # 4) VL = Vo - VR with slanted hasty return stroke at β
    yf3 = _axes(page, ox, ys[3], W, 88, 76, ("V", "L"))
    for cyc_start in (0.0, 2.0 * math.pi):
        ph_end = min(ph_max, cyc_start + beta_rad)
        mul_vl = rng.uniform(0.90, 1.12)
        pts_vl = []
        n_s = 64 if ph_end - cyc_start > 1.5 else 24
        for k in range(n_s):
            ph = cyc_start + (ph_end - cyc_start) * k / max(1, n_s - 1)
            p_mod = ph - cyc_start
            px = sw_vl.x_at(ph)
            vs_v = math.sin(p_mod)
            vr_v = max(0.0, 0.935 * (math.sin(p_mod - 0.361) + math.sin(0.361) * math.exp(-p_mod / 0.377)))
            vl_v = (vs_v - vr_v) * amp * 1.15 * mul_vl
            pts_vl.append((px, yf3(px) - vl_v))
        if ph_end >= cyc_start + beta_rad - 1e-3:
            last_x, last_y = pts_vl[-1]
            dx_ret = rng.uniform(6.0, 13.0)
            ov = rng.uniform(1.0, 3.0)
            pts_vl.append((last_x + dx_ret * 0.45, (last_y + yf3(last_x + dx_ret * 0.45)) * 0.5))
            pts_vl.append((last_x + dx_ret, yf3(last_x + dx_ret) - ov))
        draw_polyline(c, pts_vl, "blue", 2.2, rng, wobble=2.5)
        if cyc_start == 0.0:
            _draw_loose_zero(c, sw_vl.x_at(beta_rad) + 8, sw_vl.x_at(2.0 * math.pi), yf3, "blue", 2.0, rng)
        elif ph_max > cyc_start + beta_rad:
            _draw_loose_zero(c, sw_vl.x_at(cyc_start + beta_rad) + 8, sw_vl.x_at(ph_max), yf3, "blue", 2.0, rng)
    _label(page, "π", sw_vl.x_at(math.pi) - 8, yf3(sw_vl.x_at(math.pi)) + 25, "blue", 21)
    _label(page, "β", sw_vl.x_at(beta_rad) + 3, yf3(sw_vl.x_at(beta_rad)) - 9, "blue", 21)
    _label(page, "2π", sw_vl.x_at(2 * math.pi) - 14, yf3(sw_vl.x_at(2 * math.pi)) + 25, "blue", 21)

    # 5) Vd — loose zero on [0, β], slanted drop stroke into negative arch up to 2π
    yf4 = _axes(page, ox, ys[4], W, 42, 92, ("V", "d"))
    cache_vd = {}
    for cyc_start in (0.0, 2.0 * math.pi):
        ph_b = cyc_start + beta_rad
        ph_2p = cyc_start + 2.0 * math.pi
        if ph_b < ph_max:
            _draw_loose_zero(c, sw_vd.x_at(cyc_start), sw_vd.x_at(ph_b), yf4, "blue", 2.0, rng)
            end_seg = min(ph_max, ph_2p)
            x_drop0 = sw_vd.x_at(ph_b)
            dx_drop = rng.uniform(5.0, 12.0)
            pts_vd = [(x_drop0, yf4(x_drop0) + rng.uniform(-2.0, 1.5))]
            n_s = 50 if end_seg - ph_b > 1.5 else 20
            for k in range(n_s):
                ph = ph_b + (end_seg - ph_b) * k / max(1, n_s - 1)
                px = sw_vd.x_at(ph) + (dx_drop * max(0.0, 1.0 - (k / 5.0)))
                vd_v = sw_vd.sine_val(ph, amp, extra_rng=rng, cache=cache_vd)
                pts_vd.append((px, yf4(px) - vd_v))
            draw_polyline(c, pts_vd, "blue", 2.2, rng, wobble=2.5)
        else:
            _draw_loose_zero(c, sw_vd.x_at(cyc_start), sw_vd.x_at(ph_max), yf4, "blue", 2.0, rng)
    _label(page, "π", sw_vd.x_at(math.pi) - 8, yf4(sw_vd.x_at(math.pi)) - 11, "blue", 21)
    _label(page, "β", sw_vd.x_at(beta_rad) + 3, yf4(sw_vd.x_at(beta_rad)) - 11, "blue", 21)
    _label(page, "2π", sw_vd.x_at(2 * math.pi) - 14, yf4(sw_vd.x_at(2 * math.pi)) - 11, "blue", 21)

    # Staggered hand-flicked vertical dashed guide lines
    for ph_mark in (math.pi, beta_rad, 2 * math.pi, 3 * math.pi, 2 * math.pi + beta_rad):
        xx = sw.x_at(ph_mark)
        yt = ys[0] - 85 + rng.uniform(-16, 16)
        yb = ys[4] + 82 + rng.uniform(-16, 16)
        draw_dashed_line(c, (xx, yt), (xx, yb), "blue", 1.1, alpha=0.24, rng=rng)


def plot_hw_rldc_waveform(page, y_start):
    c, rng = page.canvas, page.rng
    ox, W = 220, 1060
    T = 560.0
    amp = 155.0
    vdc_h = amp * (100.0 / 169.7)  # ~91px
    alpha_r, beta_r = 0.630, 3.38
    sw = _SketchWave(ox, T, n_halves=4, rng=rng)
    yc = y_start + 190
    yf = _axes(page, ox, yc, W, 185, 175, ("V", "s"))

    # Vs full sine (raw hand-sketched)
    pts = sw.sine_pts(yf, amp, 1.45 * 2.0 * math.pi, n_pts=150, mode="full", rng=rng)
    draw_polyline(c, pts, "blue", 2.25, rng, wobble=3.0)

    # Vdc red line: prefer real ShapeBank line with natural hand tilt
    vdc_tilt = rng.uniform(-9.0, 10.0)
    y_vdc_l = yc - vdc_h + rng.uniform(-3.0, 3.0)
    shapes = getattr(page.bank, "shapes", None)
    used_vdc = False
    if shapes:
        used_vdc = shapes.render_h_line(
            c, ox - 4, ox + W - 36, y_vdc_l, color="red", target_sw=2.05,
            rng=rng, alpha_scale=0.86, tilt_px=vdc_tilt
        )
    if not used_vdc:
        draw_hand_stroke(c, (ox - 4, y_vdc_l), (ox + W - 36, y_vdc_l + vdc_tilt),
                         "red", 2.05, rng, wobble=3.2, alpha_scale=0.86)
    _label(page, "V", ox + 590 + rng.uniform(-10, 10),
           y_vdc_l + vdc_tilt * 0.58 - 12, "red", 23, sub="dc")
    _label(page, "Vm", ox - 46 + rng.uniform(-3, 3), yc - amp + rng.uniform(5, 11), "blue", 20)

    # Organic hand-drawn current pulse i(ωt) from α to β
    pts_i = []
    mul_i = rng.uniform(0.88, 1.14)
    sk_i = rng.uniform(-0.12, 0.12)
    s_dx = rng.uniform(-4.0, 4.0)
    e_dx = rng.uniform(-4.0, 4.0)
    s_dy = rng.uniform(-2.8, 2.8)
    e_dy = rng.uniform(-2.8, 2.8)
    for k in range(58):
        u = k / 57.0
        u_sk = max(0.0, min(1.0, u + sk_i * math.sin(math.pi * u)))
        ph = alpha_r + (beta_r - alpha_r) * u_sk
        v = 21.8 * math.sin(ph - 1.31) - 50.0 + 75.3 * math.exp(-ph / 3.77)
        px = sw.x_at(alpha_r + (beta_r - alpha_r) * u) + s_dx * (1.0 - u) + e_dx * u
        dy_e = s_dy * ((1.0 - u) ** 2.2) + e_dy * (u ** 2.2)
        pts_i.append((px, yf(px) - max(0.0, v) * 14.0 * mul_i + dy_e))
    draw_polyline(c, pts_i, "red", 2.25, rng, wobble=2.6)
    _label(page, "i(ωt)", sw.x_at(alpha_r + 1.0) + rng.uniform(-6, 6), yc - 56 + rng.uniform(-5, 5), "red", 21)

    # Dashed marker at α & labels
    xa = sw.x_at(alpha_r)
    xb = sw.x_at(beta_r)
    xp = sw.x_at(math.pi)
    x2p = sw.x_at(2 * math.pi)
    draw_dashed_line(c, (xa, yc - vdc_h + rng.uniform(-4, 4)), (xa, yf(xa) + 22), "blue", 1.2, alpha=0.42, rng=rng)
    _label(page, "α", xa - 8 + rng.uniform(-3, 3), yf(xa) + 33, "blue", 22)
    _label(page, "π", xp - 8 + rng.uniform(-3, 3), yf(xp) + 31, "blue", 22)
    _label(page, "β", xb + 2 + rng.uniform(-3, 3), yf(xb) + 31, "red", 22)
    _label(page, "2π", x2p - 14 + rng.uniform(-3, 3), yf(x2p) + 31, "blue", 22)


def plot_freewheel_waveforms(page, y_start):
    c, rng = page.canvas, page.rng
    ox, W = 250, 1060
    T = 470.0
    amp = 150.0
    i_h = 80.0
    sw = _SketchWave(ox, T, n_halves=6, rng=rng)
    sw_id1 = sw.fork(rng, x_jitter=9.5)
    sw_id2 = sw.fork(rng, x_jitter=10.5)
    ph_max = 2.1 * 2.0 * math.pi

    x_pi = sw.x_at(math.pi)
    x_2pi = sw.x_at(2 * math.pi)
    x_3pi = sw.x_at(3 * math.pi)
    x_4pi = sw.x_at(4 * math.pi)
    x_end = sw.x_at(ph_max)

    # 1) Vo & Io (constant 13.5 A)
    y1 = y_start + 185
    yf1 = _axes(page, ox, y1, W, 180, 62, ("V", "o"))
    for li in (0, 2, 4):
        l_start = li * math.pi
        if l_start >= ph_max:
            continue
        if (li + 1) * math.pi <= ph_max:
            pts_l = sw.lobe_pts(yf1, li, amp, rng, n_pts=48, end_overshoot=True)
            draw_polyline(c, pts_l, "blue", 2.25, rng, wobble=2.6)
        else:
            # Partial final hump clipped cleanly at ph_max (stops near x_end, matching v3 bounds)
            pts_l = []
            for k in range(20):
                ph = l_start + (ph_max - l_start) * k / 19.0
                px = sw.x_at(ph)
                v = max(0.0, sw.sine_val(ph, amp, extra_rng=rng))
                pts_l.append((px, yf1(px) - v))
            draw_polyline(c, pts_l, "blue", 2.25, rng, wobble=2.2)
    for li in (1, 3):
        _draw_loose_zero(c, sw.x_at(li * math.pi), sw.x_at((li + 1) * math.pi), yf1, "blue", 2.05, rng)

    # Red Io = 13.5 A line: prefer real ShapeBank line with natural hand tilt
    io_tilt = rng.uniform(-8.5, 10.5)
    y_io_l = y1 - i_h + rng.uniform(-3.0, 3.0)
    shapes = getattr(page.bank, "shapes", None)
    used_io = False
    if shapes:
        used_io = shapes.render_h_line(
            c, ox - 2, x_end + rng.uniform(-6, 6), y_io_l, color="red",
            target_sw=2.15, rng=rng, alpha_scale=0.87, tilt_px=io_tilt
        )
    if not used_io:
        draw_hand_stroke(c, (ox - 2, y_io_l), (x_end, y_io_l + io_tilt),
                         "red", 2.15, rng, wobble=3.2, alpha_scale=0.87)
    _label(page, "240√2 V", ox - 132 + rng.uniform(-3, 3), y1 - amp + rng.uniform(5, 11), "blue", 20)
    _label(page, "13.5 A", ox - 94 + rng.uniform(-3, 3), y_io_l + rng.uniform(5, 11), "red", 20)
    _label(page, "I", ox + T * 0.72 + rng.uniform(-8, 8), y_io_l + io_tilt * 0.35 - 12, "red", 22, sub="o")
    _label(page, "π", x_pi - 8, yf1(x_pi) + 27, "blue", 22)
    _label(page, "2π", x_2pi - 14, yf1(x_2pi) + 27, "blue", 22)

    # 2) ID1 (raw hand-sketched square pulse on [0, π], [2π, 3π])
    y2 = y_start + 545
    yf2 = _axes(page, ox, y2, W, 130, 50, ("I", "D1"), title_dx=-94)
    x1_p, x1_2p, x1_3p = sw_id1.x_at(math.pi), sw_id1.x_at(2 * math.pi), sw_id1.x_at(3 * math.pi)
    x1_end = sw_id1.x_at(ph_max)
    sq1_iv = [(ox, x1_p, True), (x1_p, x1_2p, False), (x1_2p, x1_3p, True), (x1_3p, x1_end, False)]
    _sketch_square_wave(c, sq1_iv, yf2, i_h, color="blue", width=2.2, rng=rng)
    _label(page, "13.5 A", ox - 94 + rng.uniform(-3, 3), y2 - i_h + rng.uniform(5, 11), "blue", 20)
    _label(page, "π", x1_p - 8, yf2(x1_p) + 27, "blue", 22)
    _label(page, "2π", x1_2p - 14, yf2(x1_2p) + 27, "blue", 22)

    # 3) ID2 (raw hand-sketched square pulse on [π, 2π], [3π, 4π])
    y3 = y_start + 885
    yf3 = _axes(page, ox, y3, W, 130, 50, ("I", "D2"), title_dx=-94)
    x2_p, x2_2p = sw_id2.x_at(math.pi), sw_id2.x_at(2 * math.pi)
    x2_3p, x2_4p = sw_id2.x_at(3 * math.pi), sw_id2.x_at(4 * math.pi)
    x2_end = sw_id2.x_at(ph_max)
    sq2_iv = [(ox, x2_p, False), (x2_p, x2_2p, True), (x2_2p, x2_3p, False),
              (x2_3p, x2_4p, True), (x2_4p, x2_end, False)]
    _sketch_square_wave(c, sq2_iv, yf3, i_h, color="blue", width=2.2, rng=rng)
    _label(page, "13.5 A", ox - 94 + rng.uniform(-3, 3), y3 - i_h + rng.uniform(5, 11), "blue", 20)
    _label(page, "π", x2_p - 8, yf3(x2_p) + 27, "blue", 22)
    _label(page, "2π", x2_2p - 14, yf3(x2_2p) + 27, "blue", 22)

    for xx in (x_pi, x_2pi, x_3pi, x_4pi):
        yt = y1 - 150 + rng.uniform(-16, 16)
        yb = y3 + 35 + rng.uniform(-14, 18)
        draw_dashed_line(c, (xx, yt), (xx, yb), "blue", 1.1, alpha=0.24, rng=rng)


def plot_rc_filter_waveform(page, y_start):
    c, rng = page.canvas, page.rng
    ox, W = 220, 1080
    T = 430.0
    amp = 152.0
    yc = y_start + 195
    theta_r = 1.62
    alpha_r = 0.843
    ph_max = 2.35 * 2.0 * math.pi
    sw = _SketchWave(ox, T, n_halves=6, rng=rng)

    yf = _axes(page, ox, yc, W, 185, 175, ("V", "s"))
    # Vs full sine (raw hand-sketched blue curve)
    cache_vs = {}
    pts_vs = []
    for k in range(165):
        ph = ph_max * k / 164.0
        px = sw.x_at(ph)
        v = sw.sine_val(ph, amp, extra_rng=rng, cache=cache_vs)
        pts_vs.append((px, yf(px) - v))
    draw_polyline(c, pts_vs, "blue", 1.9, rng, wobble=2.8, alpha=0.72)

    # Vo red curve: hand-traced charging segments + gently sagging downward discharge curves
    pts_vo = []

    def _trace_charge(ph_a, ph_b):
        dx0 = rng.uniform(-3.2, 3.2)
        dx1 = rng.uniform(-3.2, 3.2)
        dy0 = rng.uniform(-2.5, 2.5)
        dy1 = rng.uniform(-3.2, 3.2)
        seg = []
        n_c = 28 if (ph_b - ph_a) > 0.9 else 16
        for k in range(n_c + 1):
            u = k / n_c
            ph = ph_a + (ph_b - ph_a) * u
            px = sw.x_at(ph) + dx0 * (1.0 - u) + dx1 * u
            v = max(0.0, sw.sine_val(ph, amp, cache=cache_vs))
            py = yf(px) - v + dy0 * (1.0 - u) + dy1 * u
            seg.append((px, py))
        return seg

    def _trace_discharge(p_start, p_end):
        sx, sy = p_start
        ex, ey = p_end
        dy = ey - sy
        if dy > 2.0:
            # Gentle downward sag proportional to drop & span so curve stays monotonically falling
            max_bow = min(6.5, max(1.5, abs(ex - sx) * 0.018), dy * 0.35)
            bow = rng.uniform(1.0, max(1.1, max_bow))
        else:
            bow = 0.0
        seg = []
        for k in range(1, 24):
            u = k / 23.0
            px = sx + (ex - sx) * u
            py = sy + dy * u + bow * math.sin(math.pi * u)
            seg.append((px, py))
        return seg

    # Cycle 0 charge [0, θ]
    pts_vo.extend(_trace_charge(0.0, theta_r))
    # Subsequent discharge/charge cycles
    cyc = 0
    while True:
        ph_dis_start = cyc * 2.0 * math.pi + theta_r
        ph_chg_start = (cyc + 1) * 2.0 * math.pi + alpha_r
        ph_chg_end = (cyc + 1) * 2.0 * math.pi + theta_r
        if ph_dis_start >= ph_max:
            break
        if ph_chg_start >= ph_max:
            x_e = sw.x_at(ph_max)
            d_end = ph_max - ph_dis_start
            v_end = amp * sw.amp_muls[min(cyc * 2, len(sw.amp_muls) - 1)] * math.sin(theta_r) * math.exp(-d_end / 14.0)
            y_e = max(pts_vo[-1][1] + rng.uniform(8.0, 16.0), yf(x_e) - v_end + rng.uniform(-2.0, 3.0))
            pts_vo.extend(_trace_discharge(pts_vo[-1], (x_e, y_e)))
            break
        c_end = min(ph_chg_end, ph_max)
        chg_seg = _trace_charge(ph_chg_start, c_end)
        # Ensure discharge slopes downward smoothly into the next charging point
        if chg_seg[0][1] < pts_vo[-1][1] + 6.0:
            dy_fix = (pts_vo[-1][1] + rng.uniform(8.0, 16.0)) - chg_seg[0][1]
            chg_seg = [(px, py + dy_fix * (1.0 - idx / max(1, len(chg_seg) - 1)) ** 1.5)
                       for idx, (px, py) in enumerate(chg_seg)]
        pts_vo.extend(_trace_discharge(pts_vo[-1], chg_seg[0]))
        pts_vo.extend(chg_seg)
        cyc += 1
    draw_polyline(c, pts_vo, "red", 2.35, rng, wobble=2.1)

    _label(page, "Vm", ox - 46 + rng.uniform(-3, 3), yc - amp + rng.uniform(5, 11), "blue", 20)
    xt = sw.x_at(theta_r)
    x_half_pi = sw.x_at(math.pi * 0.5)
    x2p = sw.x_at(2.0 * math.pi)
    xa2 = sw.x_at(2.0 * math.pi + alpha_r)
    draw_dashed_line(c, (xt, yc - amp + rng.uniform(-6, 6)), (xt, yf(xt) + 12), "blue", 1.15, alpha=0.36, rng=rng)
    _label(page, "π/2", x_half_pi - 46, yf(x_half_pi) + 35, "blue", 19)
    _label(page, "θ", xt + 10, yf(xt) + 33, "blue", 21)
    _label(page, "2π", x2p - 14, yf(x2p) + 33, "blue", 21)
    _label(page, "2π+α", xa2 - 6, yf(xa2) + 33, "red", 19)
    _label(page, "V", xt + 10, yc - amp - 18, "red", 20, sub="θ")
    _label(page, "V", sw.x_at(1.16 * math.pi), yc - amp + 14, "red", 21, sub="o")

    # Hand-sketched ΔVo bracket on right (slanted vertical bar, uneven tilted ticks)
    xr = sw.x_at(ph_max) + 18
    v_top = yc - amp + rng.uniform(-3, 3)
    v_bot = yc - amp * math.sin(theta_r) * math.exp(-(2 * math.pi + alpha_r - theta_r) / 14.0) + rng.uniform(-3, 4)
    xr_t = xr + rng.uniform(-3.5, 3.5)
    xr_b = xr + rng.uniform(-3.5, 3.5)
    draw_hand_stroke(c, (xr_t, v_top), (xr_b, v_bot), "red", 1.8, rng, wobble=1.6)
    draw_hand_stroke(c, (xr_t - rng.uniform(7, 11), v_top + rng.uniform(-2, 2)),
                     (xr_t + rng.uniform(6, 11), v_top + rng.uniform(-2, 2)), "red", 1.7, rng, wobble=1.2)
    draw_hand_stroke(c, (xr_b - rng.uniform(7, 11), v_bot + rng.uniform(-2, 2)),
                     (xr_b + rng.uniform(6, 11), v_bot + rng.uniform(-2, 2)), "red", 1.7, rng, wobble=1.2)
    _label(page, "ΔV", xr + 14, (v_top + v_bot) / 2 + 8, "red", 20, sub="o")

