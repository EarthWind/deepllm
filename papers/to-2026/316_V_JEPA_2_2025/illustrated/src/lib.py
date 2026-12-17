"""Minimal SVG drawing helpers for the V-JEPA 2 (Assran et al., 2025) paper-figure illustrations
(copied from the V-JEPA set).

Color semantics: BLUE = V-JEPA 2 encoder / representations / predictions (and V-JEPA 2 in result charts);
ORANGE = targets: EMA target encoder, target representations, goal image / goal representation;
GREEN = robot side: actions, end-effector states, the action-conditioned predictor V-JEPA 2-AC;
gray = baselines (DINOv2, SigLIP2, PE, Octo, Cosmos ...); INK = neutral (loss, text, frames).

Style: paper-figure — white background, dark-gray ink, accents blue + orange + green.
Rendering: headless Chrome (local, no network).
"""
import html
import math
import os
import re
import shutil
import subprocess
import sys

W, H = 1600, 900

INK = "#1F2937"
MUTED = "#6B7280"
FAINT = "#9CA3AF"
LINE = "#D1D5DB"
PANEL = "#F8FAFC"
PANEL2 = "#F1F5F9"
BLUE = "#2563EB"
BLUE_L = "#DBEAFE"
BLUE_LL = "#EFF6FF"
ORANGE = "#EA580C"
ORANGE_L = "#FFEDD5"
ORANGE_LL = "#FFF7ED"
GREEN = "#059669"
GREEN_L = "#D1FAE5"
GREEN_LL = "#ECFDF5"

FONT = "Noto Sans CJK SC, Noto Sans SC, PingFang SC, Microsoft YaHei, sans-serif"
MONO = "DejaVu Sans Mono, Menlo, Consolas, monospace"
MATH = "DejaVu Serif, Times New Roman, serif"

TOTAL_PAGES = 7
SOURCE = "Assran et al., V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning (arXiv:2506.09985v1, 2025)"


def esc(s):
    return html.escape(str(s), quote=True)


_RICH = re.compile(r"(_\{[^}]*\}|\^\{[^}]*\}|\*\*[^*]+\*\*)")


def rich(s, size):
    """Convert a mini markup to tspans: x_{k}, x^{T}, **bold**."""
    out = []
    small = round(size * 0.68, 1)
    for part in _RICH.split(s):
        if not part:
            continue
        if part.startswith("_{"):
            out.append(f'<tspan dy="{size*0.28:.1f}" font-size="{small}">{esc(part[2:-1])}</tspan>'
                       f'<tspan dy="{-size*0.28:.1f}">​</tspan>')
        elif part.startswith("^{"):
            out.append(f'<tspan dy="{-size*0.40:.1f}" font-size="{small}">{esc(part[2:-1])}</tspan>'
                       f'<tspan dy="{size*0.40:.1f}">​</tspan>')
        elif part.startswith("**"):
            out.append(f'<tspan font-weight="700">{esc(part[2:-2])}</tspan>')
        else:
            out.append(esc(part))
    return "".join(out)


def text(x, y, s, size=18, fill=INK, weight=400, anchor="start", family=FONT,
         italic=False, lh=1.35, rotate=None, opacity=None):
    lines = s if isinstance(s, (list, tuple)) else [s]
    attrs = (f'font-family="{family}" font-size="{size}" fill="{fill}" '
             f'font-weight="{weight}" text-anchor="{anchor}"')
    if italic:
        attrs += ' font-style="italic"'
    if opacity is not None:
        attrs += f' opacity="{opacity}"'
    if rotate is not None:
        attrs += f' transform="rotate({rotate} {x} {y})"'
    if len(lines) == 1:
        return f'<text x="{x}" y="{y}" {attrs}>{rich(lines[0], size)}</text>'
    spans = []
    for i, ln in enumerate(lines):
        dy = 0 if i == 0 else size * lh
        spans.append(f'<tspan x="{x}" dy="{dy:.1f}">{rich(ln, size) or "&#8203;"}</tspan>')
    return f'<text x="{x}" y="{y}" {attrs}>{"".join(spans)}</text>'


def ctext(x, y, s, size=18, **kw):
    """Centered text; y is the vertical center of the block."""
    lines = s if isinstance(s, (list, tuple)) else [s]
    lh = kw.get("lh", 1.35)
    total = size * lh * (len(lines) - 1)
    y0 = y - total / 2 + size * 0.36
    kw.setdefault("anchor", "middle")
    return text(x, round(y0, 1), lines, size, **kw)


def rect(x, y, w, h, fill="none", stroke=INK, sw=1.5, rx=10, dash=None, opacity=None):
    a = f'x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"'
    if dash:
        a += f' stroke-dasharray="{dash}"'
    if opacity is not None:
        a += f' opacity="{opacity}"'
    return f"<rect {a}/>"


def box(x, y, w, h, label=None, size=18, fill="#FFFFFF", stroke=INK, sw=1.6, rx=10,
        color=INK, weight=600, dash=None, sub=None, sub_size=14, sub_color=MUTED):
    parts = [rect(x, y, w, h, fill, stroke, sw, rx, dash)]
    if label is not None and sub is None:
        parts.append(ctext(x + w / 2, y + h / 2, label, size, fill=color, weight=weight))
    elif label is not None:
        lab = label if isinstance(label, (list, tuple)) else [label]
        sb = sub if isinstance(sub, (list, tuple)) else [sub]
        lab_h = size * 1.3 * len(lab)
        sub_h = sub_size * 1.35 * len(sb)
        top = y + h / 2 - (lab_h + sub_h + 4) / 2
        parts.append(ctext(x + w / 2, top + lab_h / 2, lab, size, fill=color, weight=weight, lh=1.3))
        parts.append(ctext(x + w / 2, top + lab_h + 4 + sub_h / 2, sb, sub_size, fill=sub_color, lh=1.35))
    return "".join(parts)


def line(x1, y1, x2, y2, stroke=INK, sw=1.5, dash=None, opacity=None):
    a = f'x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{sw}"'
    if dash:
        a += f' stroke-dasharray="{dash}"'
    if opacity is not None:
        a += f' opacity="{opacity}"'
    return f"<line {a}/>"


_MARKERS = {}


def _marker_id(color):
    mid = "ah_" + color.strip("#")
    _MARKERS[mid] = color
    return mid


def path(d, stroke=INK, sw=1.8, fill="none", arrow=False, dash=None, opacity=None, start_arrow=False):
    a = f'd="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"'
    if arrow:
        a += f' marker-end="url(#{_marker_id(stroke)})"'
    if start_arrow:
        a += f' marker-start="url(#{_marker_id(stroke)}_s)"'
        _MARKERS[_marker_id(stroke) + "_s"] = stroke
    if dash:
        a += f' stroke-dasharray="{dash}"'
    if opacity is not None:
        a += f' opacity="{opacity}"'
    return f"<path {a}/>"


def arrow(x1, y1, x2, y2, stroke=INK, sw=1.8, dash=None):
    return path(f"M{x1},{y1} L{x2},{y2}", stroke, sw, arrow=True, dash=dash)


def poly_arrow(points, stroke=INK, sw=1.8, dash=None, r=10):
    """Orthogonal polyline with rounded corners and an arrow head."""
    d = f"M{points[0][0]},{points[0][1]}"
    for i in range(1, len(points) - 1):
        (x0, y0), (x1, y1), (x2, y2) = points[i - 1], points[i], points[i + 1]
        l1 = math.hypot(x1 - x0, y1 - y0)
        l2 = math.hypot(x2 - x1, y2 - y1)
        rr = min(r, l1 / 2, l2 / 2)
        ax = x1 - (x1 - x0) / l1 * rr if l1 else x1
        ay = y1 - (y1 - y0) / l1 * rr if l1 else y1
        bx = x1 + (x2 - x1) / l2 * rr if l2 else x1
        by = y1 + (y2 - y1) / l2 * rr if l2 else y1
        d += f" L{ax:.1f},{ay:.1f} Q{x1},{y1} {bx:.1f},{by:.1f}"
    d += f" L{points[-1][0]},{points[-1][1]}"
    return path(d, stroke, sw, arrow=True, dash=dash)


def circle(cx, cy, r, fill="#FFFFFF", stroke=INK, sw=1.5):
    return f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def plus_node(cx, cy, r=13, stroke=INK, fill="#FFFFFF"):
    return (circle(cx, cy, r, fill, stroke, 1.6) + line(cx - r * 0.55, cy, cx + r * 0.55, cy, stroke, 1.8)
            + line(cx, cy - r * 0.55, cx, cy + r * 0.55, stroke, 1.8))


def mix(c1, c2, t):
    """Linear blend of two hex colors, t in [0,1]."""
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(a[i] + (b[i] - a[i]) * t):02X}" for i in range(3))


def grid(x, y, rows, cols, cell, fill_fn=None, stroke="#FFFFFF", sw=1.2, values=None,
         vsize=12, vcolor_fn=None, cell_h=None):
    ch = cell_h or cell
    parts = []
    for r in range(rows):
        for c in range(cols):
            f = fill_fn(r, c) if fill_fn else BLUE_L
            parts.append(f'<rect x="{x + c * cell}" y="{y + r * ch}" width="{cell}" height="{ch}" '
                         f'fill="{f}" stroke="{stroke}" stroke-width="{sw}"/>')
            if values is not None:
                v = values[r][c]
                col = vcolor_fn(r, c) if vcolor_fn else INK
                parts.append(ctext(x + c * cell + cell / 2, y + r * ch + ch / 2, v, vsize, fill=col, family=FONT))
    return "".join(parts)


def chip(x, y, w, h, s, fill=PANEL2, stroke=LINE, color=INK, size=16, weight=500, rx=6):
    return rect(x, y, w, h, fill, stroke, 1.2, rx) + ctext(x + w / 2, y + h / 2, s, size, fill=color, weight=weight)


def tag(x, y, s, fill=BLUE, color="#FFFFFF", size=14, pad=9, h=24):
    w = estimate_width(s, size) + pad * 2
    return rect(x, y, w, h, fill, fill, 1, h / 2) + ctext(x + w / 2, y + h / 2, s, size, fill=color, weight=600)


def estimate_width(s, size):
    s = re.sub(r"[_^]\{([^}]*)\}", r"\1", s).replace("**", "")
    w = 0
    for ch in s:
        w += size * (1.0 if ord(ch) > 0x2E80 else 0.58)
    return w


def step_badge(x, y, n, fill=INK, r=14):
    return circle(x, y, r, fill, fill, 1) + ctext(x, y, str(n), r * 1.1, fill="#FFFFFF", weight=700)


def header(title, subtitle, page, kicker):
    p = []
    p.append(text(60, 62, kicker, 17, fill=MUTED, weight=700))
    p.append(text(60, 102, title, 34, fill=INK, weight=700))
    p.append(text(60, 134, subtitle, 18, fill=MUTED))
    p.append(line(60, 152, W - 60, 152, LINE, 1.2))
    return "".join(p)


def footer(page):
    p = []
    p.append(text(60, H - 22, SOURCE + " · 依据原文重新绘制；数字均出自论文表格，标“示意”的除外", 13, fill=FAINT))
    p.append(text(W - 60, H - 22, f"{page:02d} / {TOTAL_PAGES:02d}", 15, fill=MUTED, weight=600, anchor="end"))
    return "".join(p)


def document(body):
    _markers = []
    for mid, color in _MARKERS.items():
        if mid.endswith("_s"):
            _markers.append(
                f'<marker id="{mid}" viewBox="0 0 10 10" refX="1" refY="5" markerWidth="7" markerHeight="7" '
                f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{color}"/></marker>')
        else:
            _markers.append(
                f'<marker id="{mid}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                f'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{color}"/></marker>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
            f'<defs>{"".join(_markers)}</defs>'
            f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>{body}</svg>')


def render(name, body, scale=2):
    here = os.path.dirname(os.path.abspath(__file__))
    outdir = os.path.dirname(here)
    svg_path = os.path.join(here, f"{name}.svg")
    png_path = os.path.join(outdir, f"{name}.png")
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(document(body))
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    if not chrome:
        sys.exit("no chrome found")
    cmd = [chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-sandbox",
           f"--force-device-scale-factor={scale}", f"--window-size={W},{H}",
           "--default-background-color=FFFFFFFF",
           f"--screenshot={png_path}", "file://" + svg_path]
    for attempt in range(3):              # headless Chrome occasionally crashes; retry
        if subprocess.run(cmd, capture_output=True).returncode == 0:
            break
    else:
        sys.exit("chrome failed 3 times")
    print("wrote", png_path)


def segs(x, y, parts, size=18, family=FONT, anchor="start"):
    """One text line made of differently styled segments: [(text, color, weight), ...]."""
    out = []
    for p in parts:
        s, col, wt = (p + (INK, 400))[:3] if isinstance(p, tuple) else (p, INK, 400)
        out.append(f'<tspan fill="{col}" font-weight="{wt}">{rich(s, size)}</tspan>')
    return (f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" '
            f'text-anchor="{anchor}">{"".join(out)}</text>')


def wrap(s, width, size):
    """Greedy line wrap by estimated width; CJK breaks anywhere, latin words stay whole."""
    toks = re.findall(r"[A-Za-z0-9_.+\-/×√()=≈≥αβεθ{}^]+|\s|.", s)
    out, cur = [], ""
    for tk in toks:
        if estimate_width(cur + tk, size) > width and cur.strip() and tk not in "，。；、：）」”,.;:)%":
            out.append(cur.rstrip())
            cur = "" if tk.isspace() else tk
        else:
            cur += tk
    if cur.strip():
        out.append(cur.rstrip())
    return out


# ---------------- shared chart helpers ----------------
def hbar(x, y, w, h, frac, fill, label=None, size=13, lcolor=INK, weight=700):
    out = [rect(x, y, max(frac * w, 1), h, fill, "none", 0, 3)]
    if label is not None:
        out.append(text(x + frac * w + 8, y + h / 2 + size * 0.36, label, size, fill=lcolor, weight=weight))
    return "".join(out)


def card(x, y, w, h, title, sub=None, accent=INK, fill="#FFFFFF"):
    out = [rect(x, y, w, h, fill, LINE, 1.2, 12)]
    out.append(text(x + 20, y + 34, title, 17, weight=800, fill=accent))
    if sub:
        out.append(text(x + 20, y + 58, sub, 13, fill=MUTED))
    return "".join(out)


def bullets(x, y, items, width, size=14, lh=1.45, gap=6, color=INK, weight=400, prefix="· "):
    """Wrapped bullet list; returns (svg, next_y)."""
    out = []
    for s in items:
        lines = wrap(prefix + s, width, size)
        out.append(text(x, y, lines, size, lh=lh, fill=color, weight=weight))
        y += size * lh * len(lines) + gap
    return "".join(out), y


# ---------------- paper-specific pieces ----------------
GRAY_P = "#E5E7EB"   # patch not used


def patch_grid(x, y, n, cell, context=(), targets=(), gap=1.5, show_ids=False, tcolor=ORANGE):
    """n×n patch grid. context: set of indices (blue); targets: list of sets (orange, darker by order)."""
    out = []
    shades = [mix(ORANGE_L, tcolor, t) for t in (0.55, 0.75, 0.9, 1.0)]
    for r in range(n):
        for c in range(n):
            k = r * n + c
            hit = [i for i, tb in enumerate(targets) if k in tb]
            if hit:
                f = shades[hit[0] % len(shades)]
            elif k in context:
                f = BLUE_L
            else:
                f = GRAY_P
            out.append(f'<rect x="{x + c * cell + gap / 2:.1f}" y="{y + r * cell + gap / 2:.1f}" '
                       f'width="{cell - gap:.1f}" height="{cell - gap:.1f}" rx="1.5" fill="{f}"/>')
            if show_ids and hit:
                out.append(ctext(x + c * cell + cell / 2, y + r * cell + cell / 2, str(hit[0] + 1),
                                 cell * 0.55, fill="#FFFFFF", weight=700))
    return "".join(out)


def rect_set(n, top, left, h, w):
    return {(top + i) * n + left + j for i in range(h) for j in range(w)}


def vit_box(x, y, w, h, label, sub=None, color=BLUE, size=17):
    fill = {BLUE: BLUE_LL, ORANGE: ORANGE_LL, GREEN: GREEN_LL}.get(color, "#FFFFFF")
    return box(x, y, w, h, label, size, fill, color, 1.8, 12, color, 700, sub=sub, sub_size=13)


def token_row(x, y, n, size, fill, stroke, gap=4):
    return "".join(rect(x + i * (size + gap), y, size, size, fill, stroke, 1.2, 3) for i in range(n))


def legend(x, y, items, size=14, gap=26):
    """items: [(color_fill, color_stroke, label)]."""
    out = []
    cx = x
    for f, s, lab in items:
        out.append(rect(cx, y - 8, 18, 16, f, s, 1.4, 3))
        out.append(text(cx + 26, y + size * 0.36, lab, size, fill=MUTED))
        cx += 26 + estimate_width(lab, size) + gap
    return "".join(out)


def tbar(s="θ"):
    """θ with an overline (θ̄) as an SVG tspan, for use inside raw <text>."""
    return f'<tspan text-decoration="overline">{s}</tspan>'


def raw_text(x, y, inner, size=15, fill=INK, weight=700, family=MATH, anchor="start"):
    return (f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" fill="{fill}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{inner}</text>')


# ---------------- V-JEPA pieces ----------------
import random as _random


def sample_spatial_mask(seed, n_blocks, scale, n=14, aspect=(0.75, 1.5)):
    """官方 multiblock3d 的空间部分：同一个块大小，n_blocks 个位置取并集。返回被遮的空间下标集合。"""
    rng = _random.Random(seed)
    keep = int(n * n * scale)
    ar = rng.uniform(*aspect)
    bh = min(n, int(round(math.sqrt(keep * ar))))
    bw = min(n, int(round(math.sqrt(keep / ar))))
    out = set()
    for _ in range(n_blocks):
        top, left = rng.randint(0, n - bh), rng.randint(0, n - bw)
        out |= rect_set(n, top, left, bh, bw)
    return out


def frame_stack(x, y, n, cell, masked, frames=4, dx=16, dy=-14, gap=1.2, all_color=None):
    """几帧叠在一起的视频片段（后面的帧向右上错开）。masked：被遮的空间位置，贯穿所有帧。
    all_color：给定时整帧画成一种颜色（用于 y-encoder 看完整视频）。"""
    out = []
    for f in reversed(range(frames)):
        fx, fy = x + f * dx, y + f * dy
        out.append(rect(fx - 3, fy - 3, n * cell + 6, n * cell + 6, "#FFFFFF", LINE, 1.0, 4))
        for r in range(n):
            for c in range(n):
                k = r * n + c
                mk = masked[f] if isinstance(masked, list) else masked
                if all_color:
                    col = all_color
                else:
                    col = mix(ORANGE_L, ORANGE, 0.7) if k in mk else BLUE_L
                out.append(f'<rect x="{fx + c * cell + gap / 2:.1f}" y="{fy + r * cell + gap / 2:.1f}" '
                           f'width="{cell - gap:.1f}" height="{cell - gap:.1f}" rx="1" fill="{col}"/>')
    return "".join(out)


def hbars(x, y, w, h, title, sub, groups, vmin, vmax, lw=200, rowh=27, note=None):
    """分组横条图。groups: [(组名 or None, [(标签, 数值, 是否本文)])]。"""
    out = [rect(x, y, w, h, "#FFFFFF", LINE, 1.2, 12)]
    out.append(text(x + 20, y + 32, title, 17, weight=800))
    if sub:
        out.append(text(x + 20, y + 54, sub, 12.5, fill=MUTED))
    yy = y + 76
    bw = w - lw - 70
    for gname, rows in groups:
        if gname:
            out.append(text(x + 20, yy + 12, gname, 12.5, fill=MUTED, weight=700))
            yy += 22
        for lab, v, ours in rows:
            out.append(text(x + 20, yy + 15, lab, 13.5, fill=BLUE if ours else INK, weight=700 if ours else 400))
            out.append(rect(x + lw, yy + 2, bw, 18, PANEL2, "none", 0, 3))
            out.append(hbar(x + lw, yy + 2, bw, 18, max(0.0, (v - vmin) / (vmax - vmin)), BLUE if ours else FAINT,
                            f"{v}", 13.5, BLUE if ours else INK))
            yy += rowh
        yy += 4
    out.append(text(x + w - 16, y + h - 12, note or f"横轴从 {vmin} 起", 11.5, fill=FAINT, anchor="end"))
    return "".join(out)
