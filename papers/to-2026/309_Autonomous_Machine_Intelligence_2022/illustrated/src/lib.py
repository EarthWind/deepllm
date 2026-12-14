"""Minimal SVG drawing helpers for the "A Path Towards Autonomous Machine Intelligence" (LeCun 2022)
paper-figure illustrations (copied from the Mini-Frontier-Lab set).

Color semantics: BLUE = representations and prediction (encoders, s_x / s_y, predictor, world model,
latent z drawn hollow); ORANGE = cost / energy and its minimisation (cost module, energy terms D and R(z),
gradients used for planning); gray = baselines (generative / contrastive / LLM) and raw observations x, y;
INK = neutral modules (actor, configurator, memory) and text.

Style: paper-figure — white background, dark-gray ink, two accents (blue + orange).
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

FONT = "Noto Sans CJK SC, Noto Sans SC, PingFang SC, Microsoft YaHei, sans-serif"
MONO = "DejaVu Sans Mono, Menlo, Consolas, monospace"
MATH = "DejaVu Serif, Times New Roman, serif"

TOTAL_PAGES = 7
SOURCE = "LeCun, A Path Towards Autonomous Machine Intelligence, Version 0.9.2 (OpenReview, 2022-06-27)"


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
    p.append(text(60, H - 22, SOURCE + " · 依据原文正文与图 1–20 重新绘制；标“示意”的数字为玩具例子，不是论文结果", 13, fill=FAINT))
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
def var_node(cx, cy, label, kind="obs", r=26, size=18):
    """Variable circle. kind: obs (gray filled), rep (blue filled), latent (hollow blue, dashed)."""
    if kind == "obs":
        out = circle(cx, cy, r, PANEL2, MUTED, 1.6)
        col = INK
    elif kind == "rep":
        out = circle(cx, cy, r, BLUE_L, BLUE, 1.8)
        col = BLUE
    else:
        out = (f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#FFFFFF" stroke="{BLUE}" stroke-width="1.8" '
               f'stroke-dasharray="5 4"/>')
        col = BLUE
    return out + ctext(cx, cy, label, size, fill=col, weight=700, family=MATH, italic=True)


def energy_box(x, y, w, h, label, size=18):
    """Energy term: orange rectangle (sharp corners, like the paper's red factor boxes)."""
    return rect(x, y, w, h, ORANGE_LL, ORANGE, 2, 3) + ctext(x + w / 2, y + h / 2, label, size,
                                                            fill=ORANGE, weight=700, family=MATH)


def fn_box(x, y, w, h, label, size=17, color=BLUE, fill=None):
    """Deterministic function: rounded rectangle."""
    return rect(x, y, w, h, fill or (BLUE_LL if color == BLUE else "#FFFFFF"), color, 1.8, 14) + \
        ctext(x + w / 2, y + h / 2, label, size, fill=color, weight=700, family=MATH)


def jepa(x0, y0, s=1.0, show_r=True, labels=True):
    """Generic JEPA (paper Fig. 12) in a ~560x380 box scaled by s. Returns svg string."""
    def X(v): return round(x0 + v * s, 1)
    def Y(v): return round(y0 + v * s, 1)
    r = 26 * s
    out = []
    # observations
    out.append(var_node(X(70), Y(340), "x", "obs", r, 20 * s))
    out.append(var_node(X(470), Y(340), "y", "obs", r, 20 * s))
    # encoders
    out.append(fn_box(X(20), Y(230), 100 * s, 52 * s, "Enc_{x}", 17 * s))
    out.append(fn_box(X(420), Y(230), 100 * s, 52 * s, "Enc_{y}", 17 * s))
    out.append(arrow(X(70), Y(314), X(70), Y(284), MUTED, 1.8))
    out.append(arrow(X(470), Y(314), X(470), Y(284), MUTED, 1.8))
    # representations
    out.append(var_node(X(70), Y(160), "s_{x}", "rep", r, 18 * s))
    out.append(var_node(X(470), Y(160), "s_{y}", "rep", r, 18 * s))
    out.append(arrow(X(70), Y(230), X(70), Y(188), BLUE, 1.8))
    out.append(arrow(X(470), Y(230), X(470), Y(188), BLUE, 1.8))
    # predictor + latent
    out.append(fn_box(X(170), Y(134), 120 * s, 52 * s, "Pred", 18 * s))
    out.append(arrow(X(96), Y(160), X(168), Y(160), BLUE, 1.8))
    out.append(var_node(X(230), Y(258), "z", "latent", 22 * s, 18 * s))
    out.append(arrow(X(230), Y(236), X(230), Y(188), BLUE, 1.6, dash="5 4"))
    if show_r:
        out.append(energy_box(X(270), Y(240), 70 * s, 36 * s, "R(z)", 15 * s))
        out.append(line(X(252), Y(258), X(270), Y(258), ORANGE, 1.6))
    out.append(var_node(X(350), Y(160), "s̃_{y}", "rep", r, 18 * s))
    out.append(arrow(X(290), Y(160), X(322), Y(160), BLUE, 1.8))
    # energy D
    out.append(energy_box(X(360), Y(40), 100 * s, 46 * s, "D(s_{y}, s̃_{y})", 14.5 * s))
    out.append(path(f"M{X(350)},{Y(134)} L{X(380)},{Y(88)}", ORANGE, 1.6))
    out.append(path(f"M{X(470)},{Y(134)} L{X(440)},{Y(88)}", ORANGE, 1.6))
    if labels:
        out.append(text(X(70), Y(392), "观测部分", 13 * s, fill=MUTED, anchor="middle"))
        out.append(text(X(470), Y(392), "待预测部分", 13 * s, fill=MUTED, anchor="middle"))
    return "".join(out)


def legend(x, y, items, size=14, gap=26):
    """items: [(kind, label)], kind in rep/obs/latent/energy/ink."""
    out = []
    cx = x
    for kind, lab in items:
        if kind in ("rep", "obs", "latent"):
            out.append(var_node(cx + 9, y, "", kind, 9, 10))
        elif kind == "energy":
            out.append(rect(cx, y - 8, 18, 16, ORANGE_LL, ORANGE, 1.8, 2))
        else:
            out.append(rect(cx, y - 8, 18, 16, "#FFFFFF", INK, 1.5, 5))
        out.append(text(cx + 26, y + size * 0.36, lab, size, fill=MUTED))
        cx += 26 + estimate_width(lab, size) + gap
    return "".join(out)
