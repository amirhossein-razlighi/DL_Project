"""Small PIL drawing toolkit for the demo video (anti-aliased shapes, text, photo cards)."""
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

W, H = 1920, 1080
BG = (11, 15, 23)
FG = (234, 238, 246)
MUTED = (139, 150, 170)
DIM = (74, 86, 108)
CARD = (21, 28, 41)
LINE = (47, 58, 78)
ACC = (255, 176, 64)
SLATE = (96, 112, 142)

# ---------------------------------------------------------------- easing
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def prog(t, a, b):
    """linear progress of t between a and b, clamped to [0,1]"""
    return clamp((t - a) / (b - a)) if b > a else float(t >= a)


def ease_out(p):
    return 1 - (1 - p) ** 3


def ease_io(p):
    return p * p * (3 - 2 * p)


def back(p, k=1.5):
    p = clamp(p)
    return 1 + (k + 1) * (p - 1) ** 3 + k * (p - 1) ** 2


def lerp(a, b, p):
    return a + (b - a) * p


def mix(c1, c2, p):
    return tuple(int(round(lerp(a, b, p))) for a, b in zip(c1, c2))


# ---------------------------------------------------------------- fonts
_FONT_DIRS = ["/Library/Fonts", "/System/Library/Fonts/Supplemental"]


@lru_cache(maxsize=None)
def font(size, bold=False):
    names = (["SF-Compact-Display-Bold.otf", "Arial Bold.ttf"] if bold
             else ["SF-Compact-Display-Medium.otf", "Arial.ttf"])
    for d in _FONT_DIRS:
        for n in names:
            p = Path(d) / n
            if p.exists():
                return ImageFont.truetype(str(p), size)
    import matplotlib
    p = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    return ImageFont.truetype(str(p), size)


_BG = None


def bg():
    global _BG
    if _BG is None:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = np.sqrt(((xx - W / 2) / (W * 0.75)) ** 2 + ((yy - H * 0.45) / (H * 0.85)) ** 2)
        g = np.clip(1 - d, 0, 1) ** 1.6
        base = np.array(BG, np.float32)[None, None, :]
        glow = np.array([16, 22, 36], np.float32)[None, None, :]
        arr = base + glow * g[..., None]
        _BG = Image.fromarray(arr.clip(0, 255).astype(np.uint8), "RGB")
    return _BG.copy()


def dim(img, a, color=BG):
    """blend the frame toward `color` by a (0..1)"""
    if a <= 0:
        return img
    return Image.blend(img, Image.new("RGB", img.size, color), clamp(a))


# ---------------------------------------------------------------- masks
def _scale_mask(m, a):
    if a >= 0.999:
        return m
    return m.point([int(i * a) for i in range(256)])


@lru_cache(maxsize=2048)
def _text_mask(s, size, bold):
    f = font(size, bold)
    l, t, r, b = f.getbbox(s, anchor="ls")
    pad = 3
    m = Image.new("L", (r - l + 2 * pad, b - t + 2 * pad), 0)
    ImageDraw.Draw(m).text((pad - l, pad - t), s, font=f, fill=255, anchor="ls")
    return m, l - pad, t - pad, f.getlength(s)


def text_width(s, size, bold=False):
    return font(size, bold).getlength(s)


def text(img, xy, s, size, fill=FG, bold=False, alpha=1.0, anchor="l", va="m"):
    """Draw text. anchor l/m/r horizontal; va t/m/b vertical (m = visual middle of caps)."""
    if alpha <= 0.01 or not s:
        return
    m, l, t, adv = _text_mask(s, size, bold)
    x, y = xy
    if anchor == "m":
        x -= adv / 2
    elif anchor == "r":
        x -= adv
    base = {"t": y + size * 0.78, "m": y + size * 0.36, "b": y}[va]
    img.paste(fill, (int(round(x + l)), int(round(base + t)),
                     int(round(x + l)) + m.size[0], int(round(base + t)) + m.size[1]), _scale_mask(m, alpha))


@lru_cache(maxsize=1024)
def _rr_mask(w, h, r):
    S = 4
    m = Image.new("L", (w * S, h * S), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, w * S - 1, h * S - 1), radius=r * S, fill=255)
    return m.resize((w, h), Image.LANCZOS)


@lru_cache(maxsize=1024)
def _rr_ring(w, h, r, ow):
    outer = _rr_mask(w, h, r)
    inner = Image.new("L", (w, h), 0)
    iw, ih = max(1, w - 2 * ow), max(1, h - 2 * ow)
    inner.paste(_rr_mask(iw, ih, max(1, r - ow)), (ow, ow))
    return ImageChops.subtract(outer, inner)


def rrect(img, box, r, fill=None, alpha=1.0, outline=None, ow=2, oalpha=None):
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    w, h = x1 - x0, y1 - y0
    if w < 2 or h < 2 or alpha <= 0.01:
        return
    r = int(min(r, w // 2, h // 2))
    if fill is not None:
        img.paste(fill, (x0, y0, x1, y1), _scale_mask(_rr_mask(w, h, r), alpha))
    if outline is not None:
        img.paste(outline, (x0, y0, x1, y1), _scale_mask(_rr_ring(w, h, r, ow), alpha if oalpha is None else oalpha))


@lru_cache(maxsize=512)
def _disc(r):
    S = 4
    d = int(math.ceil(r * 2)) + 2
    m = Image.new("L", (d * S, d * S), 0)
    ImageDraw.Draw(m).ellipse(((d / 2 - r) * S, (d / 2 - r) * S, (d / 2 + r) * S - 1, (d / 2 + r) * S - 1), fill=255)
    return m.resize((d, d), Image.LANCZOS)


def disc(img, c, r, fill, alpha=1.0):
    if alpha <= 0.01 or r <= 0.3:
        return
    m = _disc(round(r * 2) / 2)
    d = m.size[0]
    x, y = int(round(c[0] - d / 2)), int(round(c[1] - d / 2))
    img.paste(fill, (x, y, x + d, y + d), _scale_mask(m, alpha))


def aa(img, bbox, fn, fill, alpha=1.0, S=3):
    """Draw anti-aliased vector content: fn(draw, tx) where tx maps frame coords -> supersampled mask coords."""
    x0, y0, x1, y1 = [int(v) for v in bbox]
    x0, y0 = max(x0, -50), max(y0, -50)
    w, h = max(1, x1 - x0), max(1, y1 - y0)
    m = Image.new("L", (w * S, h * S), 0)
    d = ImageDraw.Draw(m)
    fn(d, lambda p: ((p[0] - x0) * S, (p[1] - y0) * S), S)
    m = m.resize((w, h), Image.LANCZOS)
    img.paste(fill, (x0, y0, x0 + w, y0 + h), _scale_mask(m, alpha))


def line(img, pts, width, fill, alpha=1.0):
    if alpha <= 0.01 or len(pts) < 2:
        return
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    pad = width + 2
    bbox = (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)

    def fn(d, tx, S):
        q = [tx(p) for p in pts]
        d.line(q, fill=255, width=int(width * S), joint="curve")
        for p in (q[0], q[-1]):
            r = width * S / 2
            d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=255)
    aa(img, bbox, fn, fill, alpha)


def polygon(img, pts, fill, alpha=1.0):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    aa(img, (min(xs) - 2, min(ys) - 2, max(xs) + 2, max(ys) + 2),
       lambda d, tx, S: d.polygon([tx(p) for p in pts], fill=255), fill, alpha)


def arrowhead(img, tip, ang, size, fill, alpha=1.0):
    a = math.radians(ang)
    p1 = (tip[0] - size * math.cos(a - 0.45), tip[1] - size * math.sin(a - 0.45))
    p2 = (tip[0] - size * math.cos(a + 0.45), tip[1] - size * math.sin(a + 0.45))
    polygon(img, [tip, p1, p2], fill, alpha)


def trunc(pts, p):
    """polyline truncated to fraction p of its length"""
    if p >= 1:
        return list(pts)
    seg = [math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    goal, out = sum(seg) * p, [pts[0]]
    for i, s in enumerate(seg):
        if goal >= s:
            out.append(pts[i + 1])
            goal -= s
        else:
            f = goal / s if s else 0
            out.append((lerp(pts[i][0], pts[i + 1][0], f), lerp(pts[i][1], pts[i + 1][1], f)))
            break
    return out


def point_at(pts, p):
    seg = [math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    goal = sum(seg) * (p % 1.0)
    for i, s in enumerate(seg):
        if goal <= s:
            f = goal / s if s else 0
            return (lerp(pts[i][0], pts[i + 1][0], f), lerp(pts[i][1], pts[i + 1][1], f))
        goal -= s
    return pts[-1]


def arc(img, c, r, a0, a1, width, fill, alpha=1.0):
    bbox = (c[0] - r - width, c[1] - r - width, c[0] + r + width, c[1] + r + width)

    def fn(d, tx, S):
        (x0, y0), (x1, y1) = tx((c[0] - r, c[1] - r)), tx((c[0] + r, c[1] + r))
        d.arc((x0, y0, x1, y1), a0, a1, fill=255, width=int(width * S))
    aa(img, bbox, fn, fill, alpha)


# ---------------------------------------------------------------- photos
_PH = {}


def load_photo(path):
    if path not in _PH:
        _PH[path] = Image.open(path).convert("RGB")
    return _PH[path]


@lru_cache(maxsize=256)
def _shadow(w, h, r):
    pad = 30
    m = Image.new("L", (w + 2 * pad, h + 2 * pad), 0)
    m.paste(_rr_mask(w, h, r), (pad, pad))
    return m.filter(ImageFilter.GaussianBlur(12))


_SZ = {}


def _sized(path, w, h):
    k = (path, w, h)
    if k not in _SZ:
        _SZ[k] = load_photo(path).resize((w, h), Image.LANCZOS)
    return _SZ[k]


def photo(img, path, center, size, alpha=1.0, angle=0.0, radius=16, shadow=True, border=None):
    """rounded photo card centered on `center`, optional rotation (degrees)"""
    if alpha <= 0.01 or size < 4:
        return
    w = h = int(size)
    cx, cy = center
    if shadow and abs(angle) < 0.01:
        sh = _shadow(w, h, radius)
        img.paste((0, 0, 0), (int(cx - w / 2 - 30), int(cy - h / 2 - 30 + 10), int(cx - w / 2 - 30) + sh.size[0],
                              int(cy - h / 2 - 30 + 10) + sh.size[1]), _scale_mask(sh, 0.55 * alpha))
    ph = _sized(path, w, h)
    mask = _rr_mask(w, h, radius)
    if abs(angle) < 0.01:
        img.paste(ph, (int(round(cx - w / 2)), int(round(cy - h / 2))), _scale_mask(mask, alpha))
        if border:
            rrect(img, (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), radius, None, alpha, outline=border, ow=3)
        return
    rgba = ph.convert("RGBA")
    rgba.putalpha(mask)
    rot = rgba.rotate(angle, resample=Image.BICUBIC, expand=True)
    a = rot.getchannel("A")
    img.paste(rot.convert("RGB"), (int(round(cx - rot.size[0] / 2)), int(round(cy - rot.size[1] / 2))),
              _scale_mask(a, alpha))


def pill(img, center, s, size, fill=CARD, color=FG, alpha=1.0, outline=None, bold=True, padx=18, padh=None):
    tw = text_width(s, size, bold)
    h = padh or int(size * 1.7)
    box = (center[0] - tw / 2 - padx, center[1] - h / 2, center[0] + tw / 2 + padx, center[1] + h / 2)
    rrect(img, box, h / 2, fill, alpha, outline=outline, ow=2)
    text(img, center, s, size, color, bold, alpha, anchor="m")
    return box


def fmt_money(v):
    return "£{:,.0f}".format(v)
