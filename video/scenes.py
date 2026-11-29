"""The eight scenes. Each scene is f(t, D, S) -> PIL image, t = seconds since scene start,
D = scene duration, S = list of narration-sentence start times (seconds, from tts cues)."""
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from draw import (ACC, BG, CARD, DIM, FG, H, LINE, MUTED, SLATE, W, arc, arrowhead, back, bg, clamp, dim, disc,
                  ease_io, ease_out, fmt_money, lerp, line, mix, photo, pill, point_at, polygon, prog, rrect,
                  text, text_width, trunc)

ASSETS = Path(__file__).resolve().parent / "build" / "assets"
META = json.loads((ASSETS / "meta.json").read_text())


def A(name):
    return str(ASSETS / name)


def rise(t, t0, d=0.6):
    return ease_out(prog(t, t0, t0 + d))


def chrome(img, n, label, t, tag=None):
    a = rise(t, 0.2, 0.6)
    text(img, (80, 66), "%02d" % n, 26, ACC, True, a)
    text(img, (124, 66), label.upper(), 22, MUTED, True, a)
    line(img, [(80, 96), (80 + 60 * a, 96)], 3, ACC, a)
    if tag:
        pill(img, (W - 80 - text_width(tag, 20, True) / 2 - 18, 66), tag, 20, CARD, MUTED, a, outline=LINE)


def bar_h(img, x, y, w, h, fill, alpha=1.0):
    if w >= 2:
        rrect(img, (x, y, x + w, y + h), min(10, h / 2), fill, alpha)


def count(p, target, dec=0):
    v = target * ease_out(p)
    return ("{:,.%df}" % dec).format(v)


# ===================================================================== 1 hook
_ORDER = np.random.RandomState(5).permutation(45)
_ANG = np.random.RandomState(6).uniform(0, 2 * math.pi, 45)
_ROT = np.random.RandomState(8).uniform(-28, 28, 45)


@lru_cache(maxsize=64)
def _title_mask(a):
    from PIL import Image, ImageDraw, ImageFilter
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).rounded_rectangle((330, 400, 1590, 680), 60, fill=int(255 * a))
    return m.filter(ImageFilter.GaussianBlur(70))


def s1(t, D, S):
    img = bg()
    cols, rows = 9, 5
    sx, sy = W / cols, H / rows
    for rank in range(45):
        k = int(_ORDER[rank])
        i, j = k % cols, k // cols
        cx, cy = sx * (i + 0.5), sy * (j + 0.5)
        t0 = 0.15 + 2.9 * rank / 45
        p = prog(t, t0, t0 + 1.0)
        if p <= 0:
            continue
        e = ease_out(p)
        far = 1500 * (1 - e)
        px, py = cx + math.cos(_ANG[rank]) * far, cy + math.sin(_ANG[rank]) * far
        m = META["mosaic"][k]
        photo(img, A(m["file"]), (px, py), 196, alpha=clamp(p * 2.2), angle=_ROT[rank] * (1 - e), radius=18,
              shadow=(p >= 1))
        if p >= 1:
            a = rise(t, t0 + 1.0, 0.4)
            pill(img, (cx, cy + 74), fmt_money(m["price"]), 22, (13, 18, 28), ACC, a * 0.95, padx=12, padh=34)
    # title panel over a dimmed mosaic
    img = dim(img, 0.82 * ease_io(prog(t, 1.0, 3.2)))
    a = rise(t, 1.1, 0.9)
    img.paste(BG, (0, 0, W, H), _title_mask(a * 0.8))
    y = 470 - 24 * (1 - a)
    text(img, (W / 2, y), "What's a car worth", 104, FG, True, a, "m")
    text(img, (W / 2, y + 120), "from one photo?", 104, ACC, True, a, "m")
    a2 = rise(t, S[1] + 0.1, 0.8)
    text(img, (W / 2, 745), "Deep networks  ·  real UK adverts  ·  real prices", 36, MUTED, False, a2, "m")
    return img


# ===================================================================== 2 data
def s2(t, D, S):
    img = bg()
    chrome(img, 1, "The data", t)
    ad = META["ad"]
    # photo card
    a = rise(t, 0.4, 0.8)
    photo(img, A("ad.jpg"), (290 - 40 * (1 - a), 350), 330, alpha=a)
    text(img, (290, 548), ad["name"], 30, FG, True, a, "m")
    text(img, (290, 586), "one front photo", 22, MUTED, False, a, "m")
    text(img, (500, 350), "+", 56, DIM, True, rise(t, 1.0, 0.5), "m")
    # spec chips
    specs = [("Registered", str(ad["year"])), ("Mileage", "{:,} mi".format(ad["miles"])),
             ("Engine", "%.1f L" % ad["engine"]), ("Fuel", ad["fuel"]), ("Gearbox", ad["gearbox"]),
             ("Body", ad["body"])]
    for k, (lab, val) in enumerate(specs):
        t0 = S[0] + 0.8 + k * 0.85
        a = rise(t, t0, 0.5)
        if a <= 0:
            continue
        x, y = 580 + (k % 2) * 330, 236 + (k // 2) * 84
        rrect(img, (x, y + 12 * (1 - a), x + 310, y + 12 * (1 - a) + 66), 14, CARD, a, outline=LINE, ow=2)
        text(img, (x + 20, y + 33 + 12 * (1 - a)), lab, 21, MUTED, False, a)
        text(img, (x + 290, y + 33 + 12 * (1 - a)), val, 26, FG, True, a, "r")
    text(img, (900, 192), "specs", 22, MUTED, True, rise(t, S[0] + 0.6, 0.5), "m")
    # arrow -> price
    pa = prog(t, S[1], S[1] + 0.9)
    pts = [(1250, 350), (1440, 350)]
    line(img, trunc(pts, ease_out(pa)), 4, ACC, pa > 0)
    if pa >= 1:
        arrowhead(img, (1452, 350), 0, 20, ACC)
    a = rise(t, S[1] + 0.5, 0.6)
    rrect(img, (1470, 230, 1840, 480), 26, CARD, a, outline=ACC, ow=3)
    text(img, (1655, 268), "ASKING PRICE", 22, MUTED, True, a, "m")
    pc = prog(t, S[1] + 0.6, S[1] + 2.2)
    text(img, (1655, 352), fmt_money(ad["price"] * ease_out(pc)), 78, ACC, True, a, "m")
    text(img, (1655, 436), "target = ln(price) = %.2f" % math.log(ad["price"]), 24, FG, False, a, "m")
    # stats
    line(img, [(80, 690), (80 + 1760 * rise(t, S[2] - 0.2, 0.9), 690)], 2, LINE)
    stats = [(55147, "adverts", 0.0), (62, "makers", 2.6), (681, "car models", 4.4)]
    for k, (val, lab, off) in enumerate(stats):
        cx = 330 + k * 630
        t0 = S[2] + 0.1 + off
        a = rise(t, t0, 0.5)
        p = prog(t, t0, t0 + 1.8)
        text(img, (cx, 800), count(p, val), 130, ACC if k == 0 else FG, True, a, "m")
        text(img, (cx, 898), lab, 34, MUTED, False, a, "m")
    a = rise(t, S[2] + 6.0, 0.8)
    text(img, (W / 2, 990), "DVM-CAR  ·  UK adverts  ·  60,527 background-removed front photos", 28, MUTED,
         False, a, "m")
    return img


# ===================================================================== 3 trap
_PERM = np.random.RandomState(11).permutation(681)
_HELD = set(_PERM[:82].tolist())
_HORDER = {int(v): r for r, v in enumerate(np.random.RandomState(12).permutation(sorted(_HELD)))}


def s3(t, D, S):
    img = bg()
    chrome(img, 2, "The trap", t, tag="SCHEMATIC")
    # ---- left: identical photos
    a = rise(t, S[0], 0.6)
    text(img, (80, 160), "Same photo, many adverts", 40, FG, True, a)
    leak = META["leak"]
    ap = rise(t, S[1], 0.7)
    photo(img, A("leak.jpg"), (220, 400), 220, alpha=ap)
    for k, L in enumerate(leak):
        t0 = S[1] + 1.2 + k * 0.7
        a = rise(t, t0, 0.5)
        y = 300 + k * 84
        pts = [(340, 400), (440, y + 33)]
        line(img, trunc(pts, a), 3, DIM, a)
        rrect(img, (450 + 20 * (1 - a), y, 910 + 20 * (1 - a), y + 66), 14, CARD, a, outline=LINE)
        text(img, (472 + 20 * (1 - a), y + 33), "ad %d" % (k + 1), 21, MUTED, True, a)
        text(img, (540 + 20 * (1 - a), y + 33), "{} · {} · {:,} mi".format(L["name"], L["year"], L["miles"]), 19,
             FG, False, a)
        text(img, (890 + 20 * (1 - a), y + 33), fmt_money(L["price"]), 26, ACC, True, a, "r")
    a = rise(t, S[2], 0.7)
    text(img, (80, 580), "283 photos are shared by 652 adverts", 30, MUTED, False, a)
    # train / test bar and chips
    a = rise(t, S[2] + 0.4, 0.6)
    rrect(img, (80, 650, 640, 790), 18, CARD, a, outline=LINE)
    rrect(img, (680, 650, 910, 790), 18, CARD, a, outline=LINE)
    text(img, (100, 668), "TRAIN", 20, MUTED, True, a, va="t")
    text(img, (700, 668), "TEST", 20, MUTED, True, a, va="t")
    fix = ease_io(prog(t, S[2] + 4.2, S[2] + 5.4))
    chips = [((150, 735), (150, 735)), ((260, 735), (260, 735)), ((795, 735), (370, 735))]
    for k, (p0, p1) in enumerate(chips):
        cx, cy = lerp(p0[0], p1[0], fix), lerp(p0[1], p1[1], fix)
        rrect(img, (cx - 40, cy - 22, cx + 40, cy + 22), 10, mix(CARD, ACC, 0.25), a, outline=ACC, ow=2)
        text(img, (cx, cy), "ad %d" % (k + 1), 20, FG, True, a, "m")
    if fix < 0.5:
        text(img, (80, 835), "Random split: copies land on both sides - the test is partly memorised", 25, ACC, True,
             a * (1 - fix * 2))
    else:
        text(img, (80, 835), "Grouped by identical photo: copies always stay together", 25, FG, True, (fix - 0.5) * 2)
    # ---- right: held-out models
    line(img, [(960, 150), (960, 1000)], 2, LINE, rise(t, S[3] - 0.3, 0.8))
    a = rise(t, S[3], 0.6)
    text(img, (1010, 160), "Unseen car models", 40, FG, True, a)
    cols, sp = 31, 26.5
    for k in range(681):
        cx, cy = 1030 + (k % cols) * sp, 250 + (k // cols) * 24.5
        held = k in _HELD
        c = DIM
        al = 0.55 * rise(t, S[3] - 0.2, 0.8)
        if held:
            th = S[3] + 0.8 + 2.4 * _HORDER[k] / 82
            p = prog(t, th, th + 0.5)
            if p > 0:
                disc(img, (cx, cy), 8 + 7 * math.sin(math.pi * p), ACC, 1.0)
                continue
        disc(img, (cx, cy), 7.5, c, al)
    nheld = sum(1 for k in _HELD if t >= S[3] + 0.8 + 2.4 * _HORDER[k] / 82)
    a = rise(t, S[3] + 0.8, 0.6)
    text(img, (1830, 160), "%d of 681" % nheld, 40, ACC, True, a, "r")
    # unseen photos
    a = rise(t, S[4], 0.7)
    for k, u in enumerate(META["unseen"]):
        cx = 1110 + k * 270
        photo(img, A(u["file"]), (cx, 925), 170, alpha=a)
        text(img, (cx, 1032), u["name"], 21, MUTED, False, a, "m")
    text(img, (1830, 802), "held out entirely - never seen in training", 24, ACC, True, a, "r")
    return img


# ===================================================================== 4 model
def _flow(img, pts, t, t0, col=ACC, speed=0.45, n=3):
    a = rise(t, t0, 0.5)
    if a <= 0:
        return
    line(img, trunc(pts, ease_out(prog(t, t0, t0 + 0.7))), 3, LINE if a < 1 else mix(LINE, DIM, 0.5))
    if t > t0 + 0.8:
        for i in range(n):
            ph = ((t - t0) * speed + i / n) % 1.0
            disc(img, point_at(pts, ph), 5.5, col, 0.95)


def _tok(img, c, size, fill, alpha=1.0, label=None):
    x, y = c
    rrect(img, (x - size / 2, y - size / 2, x + size / 2, y + size / 2), 10, fill, alpha)
    if label:
        text(img, c, label, 15, BG, True, alpha, "m")


def s4(t, D, S):
    img = bg()
    chrome(img, 3, "The model", t, tag="ILLUSTRATION")
    R = {"photo": 280, "spec": 560, "id": 840}
    ink = (170, 180, 200)
    # ---------------- photo path
    t0 = S[1]
    a = rise(t, t0, 0.6)
    photo(img, A("ad.jpg"), (215, R["photo"]), 170, alpha=a)
    text(img, (215, R["photo"] + 108), "photo", 22, MUTED, False, a, "m")
    a = rise(t, t0 + 0.5, 0.6)
    rrect(img, (440, R["photo"] - 75, 780, R["photo"] + 75), 20, CARD, a, outline=SLATE, ow=2)
    text(img, (610, R["photo"] - 22), "CLIP vision transformer", 27, FG, True, a, "m")
    text(img, (610, R["photo"] + 22), "ViT-B/32", 22, MUTED, False, a, "m")
    pill(img, (610, R["photo"] + 58), "frozen", 17, BG, MUTED, a, outline=DIM, padx=10, padh=26)
    _flow(img, [(310, R["photo"]), (440, R["photo"])], t, t0 + 0.2)
    _flow(img, [(780, R["photo"]), (900, R["photo"])], t, t0 + 1.4)
    a = rise(t, t0 + 1.5, 0.5)
    pulse = 0.0
    if t > S[5]:
        pulse = 0.5 + 0.5 * math.sin((t - S[5]) * 5)
    _tok(img, (926, R["photo"]), 52, mix(ACC, (255, 255, 255), 0.25 * pulse), a)
    if pulse > 0:
        rrect(img, (926 - 34, R["photo"] - 34, 926 + 34, R["photo"] + 34), 14, None, 1, outline=ACC, ow=3,
              oalpha=0.4 + 0.5 * pulse)
    text(img, (926, R["photo"] + 52), "photo token", 18, MUTED, False, a, "m")
    # ---------------- spec path
    t0 = S[2]
    a = rise(t, t0, 0.6)
    for k, (lab, val) in enumerate([("age", "4.2"), ("mileage", "64,271"), ("engine", "2.0")]):
        y = R["spec"] - 46 + k * 46
        rrect(img, (110, y - 18, 330, y + 18), 10, CARD, a, outline=LINE)
        text(img, (126, y), lab, 18, MUTED, False, a)
        text(img, (316, y), val, 20, FG, True, a, "r")
    a = rise(t, t0 + 0.5, 0.6)
    rrect(img, (440, R["spec"] - 75, 780, R["spec"] + 75), 20, CARD, a, outline=SLATE, ow=2)
    text(img, (610, R["spec"] - 40), "PLR periodic embeddings", 27, FG, True, a, "m")
    # little sine waves
    for k, f in enumerate([1, 2, 3.5]):
        pts = [(470 + i * 3.2, R["spec"] + 12 + 14 * math.sin(i / 95 * f * 2 * math.pi + k)) for i in range(0, 95)]
        line(img, pts, 2.4, mix(ACC, DIM, 0.35 * k), a)
    _flow(img, [(330, R["spec"]), (440, R["spec"])], t, t0 + 0.2)
    _flow(img, [(780, R["spec"]), (900, R["spec"])], t, t0 + 1.4)
    a = rise(t, t0 + 1.5, 0.5)
    for k in range(4):
        _tok(img, (926 + k * 66, R["spec"]), 52, mix(ACC, SLATE, 0.45), a)
    text(img, (1025, R["spec"] + 52), "spec tokens", 18, MUTED, False, a, "m")
    # ---------------- identity path
    t0 = S[3]
    a = rise(t, t0, 0.6)
    for k, lab in enumerate(["Volkswagen", "Passat"]):
        y = R["id"] - 24 + k * 48
        rrect(img, (110, y - 19, 330, y + 19), 10, CARD, a, outline=LINE)
        text(img, (126, y), ["maker", "model"][k], 18, MUTED, False, a)
        text(img, (316, y), lab, 20, FG, True, a, "r")
    a = rise(t, t0 + 0.5, 0.6)
    rrect(img, (440, R["id"] - 75, 780, R["id"] + 75), 20, CARD, a, outline=SLATE, ow=2)
    text(img, (610, R["id"] - 20), "identity embeddings", 27, FG, True, a, "m")
    text(img, (610, R["id"] + 24), "maker + model tokens", 22, MUTED, False, a, "m")
    _flow(img, [(330, R["id"]), (440, R["id"])], t, t0 + 0.2)
    _flow(img, [(780, R["id"]), (900, R["id"])], t, t0 + 1.4)
    a = rise(t, t0 + 1.5, 0.5)
    # identity dropout: tokens flicker to UNKNOWN during training, and stay UNKNOWN for an unseen model
    for k in range(2):
        x = 926 + k * 66
        unk = 0.0
        if S[4] <= t < S[5]:
            unk = 1.0 if math.sin((t - S[4]) * 4.0 + k * 2.1) > 0.15 else 0.0
        elif t >= S[5]:
            unk = 1.0
        if unk:
            rrect(img, (x - 26, R["id"] - 26, x + 26, R["id"] + 26), 10, BG, a, outline=ACC, ow=2)
            text(img, (x, R["id"]), "?", 30, ACC, True, a, "m")
        else:
            _tok(img, (x, R["id"]), 52, mix(ACC, (230, 230, 240), 0.4), a)
    text(img, (959, R["id"] + 52), "identity tokens", 18, MUTED, False, a, "m")
    if t >= S[4]:
        a2 = rise(t, S[4], 0.5) * (1 - 0.0)
        txt = "training: identity dropout (token -> UNKNOWN)" if t < S[5] else "unseen car model: UNKNOWN stays, the photo carries identity"
        text(img, (610, R["id"] + 122), txt, 24, ACC, True, a2, "m")
    # ---------------- concat, MLP, output
    t0 = S[2] + 3.0
    a = rise(t, t0, 0.6)
    ends = [(955, R["photo"]), (1153, R["spec"]), (1021, R["id"])]
    rrect(img, (1236, 230, 1262, 890), 12, mix(CARD, SLATE, 0.35), a, outline=SLATE, ow=2)
    text(img, (1249, 930), "concat", 20, MUTED, False, a, "m")
    for (ex, ey), rr in zip(ends, [R["photo"], R["spec"], R["id"]]):
        la = rise(t, t0 + 0.3, 0.6)
        if la > 0:
            line(img, [(ex, ey), (1236, ey if False else 560 + (ey - 560) * 0.55)], 2, LINE, la)
            if t > t0 + 1.0:
                ph = ((t - t0) * 0.5 + ey / 1000) % 1.0
                disc(img, point_at([(ex, ey), (1236, 560 + (ey - 560) * 0.55)], ph), 4.5, ACC, 0.9)
    # ensemble stack behind MLP
    ens = prog(t, S[6], S[6] + 1.2)
    n_back = int(4 * ease_out(ens))
    bx0, bx1, by0, by1 = 1330, 1560, 360, 760
    for k in range(n_back, 0, -1):
        o = k * 14
        rrect(img, (bx0 + o, by0 - o, bx1 + o, by1 - o), 22, CARD, 1, outline=mix(LINE, SLATE, 0.4), ow=2)
    a = rise(t, t0 + 0.8, 0.7)
    rrect(img, (bx0, by0, bx1, by1), 22, CARD, a, outline=SLATE, ow=2)
    layers = [3, 5, 5, 3]
    pos = []
    for li, n in enumerate(layers):
        lx = bx0 + 45 + li * 47
        pos.append([(lx, 560 + (j - (n - 1) / 2) * 52) for j in range(n)])
    for li in range(len(layers) - 1):
        for p0 in pos[li]:
            for p1 in pos[li + 1]:
                line(img, [p0, p1], 1.2, DIM, a * 0.7)
    for L in pos:
        for p in L:
            disc(img, p, 9, mix(SLATE, ACC, 0.35), a)
    text(img, ((bx0 + bx1) / 2, by1 + 34), "MLP", 28, FG, True, a, "m")
    _flow(img, [(1262, 560), (bx0, 560)], t, t0 + 1.0, n=2)
    # output
    a = rise(t, t0 + 1.4, 0.6)
    _flow(img, [(bx1 + n_back * 14 + 4, 560), (1660, 560)], t, t0 + 1.4, n=2)
    rrect(img, (1660, 470, 1860, 650), 22, CARD, a, outline=ACC, ow=3)
    text(img, (1760, 530), "log price", 30, ACC, True, a, "m")
    text(img, (1760, 580), "-> £", 24, MUTED, False, a, "m")
    if ens > 0:
        a = rise(t, S[6] + 0.3, 0.7)
        text(img, ((bx0 + bx1) / 2 + 30, 300), "5 seeds, averaged", 26, ACC, True, a, "m")
        text(img, (1760, 700), "deep ensemble", 24, FG, True, a, "m")
    return img


# ===================================================================== 5 photo only
def s5(t, D, S):
    img = bg()
    chrome(img, 4, "Photo only", t, tag="REAL RESULTS")
    a = rise(t, S[0], 0.6)
    text(img, (80, 160), "How much does the photo know?", 52, FG, True, a)
    text(img, (80, 214), "No specs at all. Test error (MAPE %), seen car models, lower is better.", 25, MUTED, False, a)
    rows = [("Mean price (baseline)", 82.5, SLATE, S[1]), ("Frozen CLIP probe", 20.5, SLATE, S[2]),
            ("Fine-tuned CLIP B/32", 17.9, SLATE, S[3] + 0.2), ("Fine-tuned CLIP L/14", 15.0, ACC, S[3] + 3.2)]
    sc = 860 / 82.5
    for k, (lab, v, col, t0) in enumerate(rows):
        y = 290 + k * 105
        a = rise(t, t0, 0.5)
        if a <= 0:
            continue
        p = prog(t, t0, t0 + 1.3)
        text(img, (100, y), lab, 26, FG if col == ACC else MUTED, True, a)
        w = 860 * 0 + v * sc * ease_out(p)
        bar_h(img, 100, y + 22, w, 42, col, a)
        text(img, (100 + w + 18, y + 44), count(p, v, 1) + "%", 36, ACC if col == ACC else FG, True, a)
    # real training curve inset
    a = rise(t, S[3], 0.6)
    cx0, cy0, cw, ch = 130, 770, 800, 200
    c = META["curve"]
    text(img, (100, 730), "Real validation MAPE (%) per epoch while fine-tuning CLIP B/32", 22, MUTED, True, a)
    for g in range(3):
        yy = cy0 + ch * g / 2
        line(img, [(cx0, yy), (cx0 + cw, yy)], 1.5, LINE, a)
    ymin, ymax = 17, 25
    pts = []
    for e, v in zip(c["epoch"], c["val_mape"]):
        pts.append((cx0 + (e - 1) / (len(c["epoch"]) - 1) * cw, cy0 + ch * (1 - (v - ymin) / (ymax - ymin))))
    pr = ease_io(prog(t, S[3] + 0.3, S[3] + 5.5))
    line(img, trunc(pts, pr), 4, ACC, a)
    for i, p in enumerate(pts):
        if pr >= i / (len(pts) - 1) - 1e-6:
            disc(img, p, 7, ACC, a)
    text(img, (cx0 - 14, cy0 + 4), "25", 18, MUTED, False, a, "r")
    text(img, (cx0 - 14, cy0 + ch), "17", 18, MUTED, False, a, "r")
    text(img, (cx0 + cw / 2, cy0 + ch + 28), "epoch", 18, MUTED, False, a, "m")
    text(img, (cx0, cy0 + ch + 28), "1", 18, MUTED, False, a, "m")
    text(img, (cx0 + cw, cy0 + ch + 28), "5", 18, MUTED, False, a, "m")
    # real grad-cam tiles
    a = rise(t, S[4], 0.6)
    text(img, (1130, 160), "Where it looks", 40, FG, True, a)
    text(img, (1130, 208), "Grad-CAM from the fine-tuned model: warm = pushes the price up", 21, MUTED, False, a)
    for k, cm in enumerate(META["cams"]):
        ak = rise(t, S[4] + 0.5 + k * 0.35, 0.6)
        x, y = 1110 + (k % 2) * 380 + 175, 245 + (k // 2) * 385 + 175
        photo(img, A(cm["file"]), (x, y + 14 * (1 - ak)), 350, alpha=ak, radius=18)
        pill(img, (x - 100, y + 150 + 14 * (1 - ak)), cm["name"], 18, (13, 18, 28), FG, ak * 0.92, padx=10, padh=30)
    return img


# ===================================================================== 6 headline
def _ci(img, x, y, w, lo, hi, a, label):
    """number line from -0.02 to +0.01 with a CI bar"""
    def X(v):
        return x + (v + 0.02) / 0.03 * w
    line(img, [(x, y), (x + w, y)], 2, DIM, a)
    line(img, [(X(0), y - 22), (X(0), y + 22)], 3, FG, a)
    text(img, (X(0), y + 40), "0 = no difference", 18, MUTED, False, a, "m")
    pr = a
    rrect(img, (X(lo), y - 8, lerp(X(lo), X(hi), pr), y + 8), 8, ACC, a)
    text(img, (X(lo), y - 40), label, 20, ACC, True, a, "m")
    text(img, (x + w, y - 40), "excludes 0: significant", 20, FG, False, a, "r")


def s6(t, D, S):
    img = bg()
    chrome(img, 5, "The headline", t, tag="REAL RESULTS")
    a = rise(t, S[0], 0.6)
    text(img, (80, 160), "Test error (MAPE %)  ·  lower is better", 40, FG, True, a)
    sc = 40.0
    # panels
    for px, title, sub, t0 in [(80, "Seen car models", "random split", S[0]),
                               (980, "Unseen car models", "82 models held out", S[3])]:
        a = rise(t, t0, 0.6)
        rrect(img, (px, 220, px + 860, 770), 26, CARD, a, outline=LINE)
        text(img, (px + 40, 262), title, 34, FG, True, a)
        text(img, (px + 820, 262), sub, 22, MUTED, False, a, "r")
    def row(px, y, lab, v, col, t0, strong=False):
        a = rise(t, t0, 0.5)
        if a <= 0:
            return
        p = prog(t, t0, t0 + 1.4)
        text(img, (px + 40, y), lab, 24, FG if strong else MUTED, True, a)
        w = v * sc * ease_out(p)
        bar_h(img, px + 40, y + 24, w, 36, col, a)
        text(img, (px + 40 + w + 16, y + 42), count(p, v, 2), 34, ACC if strong else FG, True, a)
    # seen
    row(80, 310, "XGBoost, specs only", 8.94, SLATE, S[1] + 0.3)
    row(80, 410, "Deep ensemble, specs + photo", 8.06, ACC, S[2], True)
    row(980, 310, "XGBoost, specs only", 16.50, SLATE, S[3] + 0.7)
    row(980, 410, "XGBoost + CLIP features", 13.56, SLATE, S[4])
    row(980, 510, "Deep ensemble, specs + photo", 12.50, ACC, S[4] + 3.2, True)
    # CI strips
    a = rise(t, S[2] + 2.6, 0.8)
    if a > 0:
        text(img, (120, 600), "difference in MAE(log) vs XGBoost, paired bootstrap 95% CI", 19, MUTED, False, a)
        _ci(img, 130, 690, 700, -0.0096, -0.0066, a, "[-0.0096, -0.0066]")
    a = rise(t, S[4] + 5.6, 0.8)
    if a > 0:
        text(img, (1020, 600), "difference in MAE(log) vs XGBoost + CLIP, paired bootstrap 95% CI", 19, MUTED, False, a)
        _ci(img, 1030, 690, 700, -0.0140, -0.0094, a, "[-0.0140, -0.0094]")
    # message + ring
    a = rise(t, S[5], 0.8)
    text(img, (80, 835), "The photo helps most", 62, FG, True, a)
    text(img, (80, 915), "when the car model is new.", 62, ACC, True, a)
    a = rise(t, S[6], 0.6)
    p = prog(t, S[6] + 0.2, S[6] + 2.2)
    cx, cy, r = 1010, 900, 100
    arc(img, (cx, cy), r, 0, 360, 18, LINE, a)
    arc(img, (cx, cy), r, -90, -90 + 360 * 0.624 * ease_out(p), 18, ACC, a)
    text(img, (cx, cy), count(p, 62.4, 1) + "%", 50, ACC, True, a, "m")
    text(img, (cx + 135, cy - 36), "of unseen-model test", 24, FG, True, a)
    text(img, (cx + 135, cy - 4), "adverts: fusion model", 24, FG, True, a)
    text(img, (cx + 135, cy + 28), "closer than XGBoost", 24, FG, True, a)
    return img


# ===================================================================== 7 airbnb
def s7(t, D, S):
    img = bg()
    chrome(img, 6, "Transfer", t, tag="REAL RESULTS")
    a = rise(t, S[0], 0.6)
    text(img, (80, 160), "Does it transfer?", 60, FG, True, a)
    a = rise(t, S[1], 0.6)
    text(img, (80, 222), "London Airbnb  ·  29,192 listings  ·  held-out neighbourhoods  ·  test MAPE %",
         28, MUTED, False, a)
    base, sc = 900, 15.5
    line(img, [(300, base), (1620, base)], 2, LINE, rise(t, S[1], 0.8))
    for cx, lab, v, col, t0 in [(640, "Specs-only XGBoost", 30.2, SLATE, S[1] + 0.8),
                                (1280, "Deep model", 25.8, ACC, S[2] + 0.3)]:
        a = rise(t, t0, 0.5)
        if a <= 0:
            continue
        p = prog(t, t0, t0 + 1.8)
        h = v * sc * ease_out(p)
        rrect(img, (cx - 130, base - h, cx + 130, base), 18, col, a)
        text(img, (cx, base - h - 56), count(p, v, 1) + "%", 84, ACC if col == ACC else FG, True, a, "m")
        text(img, (cx, base + 40), lab, 30, FG if col == ACC else MUTED, True, a, "m")
    a = rise(t, S[2] + 2.4, 0.7)
    if a > 0:
        y = 330
        line(img, [(780, y), (1130, y)], 4, ACC, a)
        arrowhead(img, (1142, y), 0, 20, ACC, a)
        pill(img, (955, y - 50), "-4.4 points", 30, CARD, ACC, a, outline=ACC)
    return img


# ===================================================================== 8 demo + end card
def s8(t, D, S):
    img = bg()
    u = META["unseen"][0]
    a_in = rise(t, 0.3, 0.7)
    a_out = 1 - ease_io(prog(t, S[1] - 0.2, S[1] + 0.5))
    a = a_in * a_out
    if a > 0:
        sc = 1 - 0.05 * (1 - a_out)
        x0, y0, x1, y1 = 320, 150, 1600, 900
        rrect(img, (x0, y0, x1, y1), 28, CARD, a, outline=LINE, ow=2)
        for k in range(3):
            disc(img, (x0 + 40 + k * 28, y0 + 34), 8, [(255, 95, 86), (255, 189, 46), (39, 201, 63)][k], a)
        rrect(img, (x0 + 160, y0 + 16, x1 - 40, y0 + 52), 18, BG, a)
        text(img, (x0 + 190, y0 + 34), "live demo  ·  upload a photo, add the specs, get a price", 20, MUTED, False, a)
        photo(img, A(u["file"]), (x0 + 270, y0 + 330), 360, alpha=a, shadow=False)
        text(img, (x0 + 270, y0 + 560), u["name"], 28, FG, True, a, "m")
        for k, (lab, val) in enumerate([("Registered", str(u["year"])), ("Mileage", "{:,} mi".format(u["miles"]))]):
            y = y0 + 250 + k * 80
            rrect(img, (x0 + 500, y, x0 + 800, y + 60), 14, BG, a, outline=LINE)
            text(img, (x0 + 520, y + 30), lab, 20, MUTED, False, a)
            text(img, (x0 + 780, y + 30), val, 24, FG, True, a, "r")
        btn = rise(t, 1.8, 0.4)
        rrect(img, (x0 + 500, y0 + 430, x0 + 800, y0 + 490), 14, ACC, a * btn)
        text(img, (x0 + 650, y0 + 460), "Predict", 26, BG, True, a * btn, "m")
        pa = prog(t, 2.2, 3.7)
        rrect(img, (x0 + 860, y0 + 220, x0 + 1240, y0 + 520), 24, BG, a * btn, outline=ACC, ow=3)
        text(img, (x0 + 1050, y0 + 270), "PREDICTED PRICE", 20, MUTED, True, a * btn, "m")
        text(img, (x0 + 1050, y0 + 350), fmt_money(u["pred"] * ease_out(pa)), 64, ACC, True, a * btn, "m")
        text(img, (x0 + 1050, y0 + 430), "asking price: " + fmt_money(u["true"]), 26, FG, False, a * btn, "m")
        text(img, (x0 + 1050, y0 + 468), "held-out car model, real test ad", 18, MUTED, False, a * btn, "m")
        pill(img, (960, 940), "MOCK-UP OF THE DEMO  ·  VALUES FROM A REAL HELD-OUT TEST ADVERT", 18, CARD, MUTED, a,
             outline=LINE)
    # end card
    e = rise(t, S[1] + 0.3, 0.8)
    if e > 0:
        text(img, (W / 2, 330), "How much of a used car's price", 62, FG, True, e, "m")
        text(img, (W / 2, 405), "can a photo recover?", 62, ACC, True, e, "m")
        e2 = rise(t, S[1] + 0.9, 0.8)
        rrect(img, (W / 2 - 540, 500, W / 2 + 540, 590), 24, CARD, e2, outline=ACC, ow=3)
        text(img, (W / 2, 546), "github.com/amirhossein-razlighi/DL_Project", 44, ACC, True, e2, "m")
        e3 = rise(t, S[1] + 1.5, 0.8)
        text(img, (W / 2, 700), "Data: DVM-CAR dataset of UK car adverts, licensed CC BY-NC 4.0", 28, MUTED, False,
             e3, "m")
        text(img, (W / 2, 750), "Models: CLIP (frozen and fine-tuned), gradient-boosted trees, deep tabular MLPs", 28,
             MUTED, False, e3, "m")
        text(img, (W / 2, 800), "Deep Learning course project", 28, MUTED, False, e3, "m")
    return img


SCENES = [("s1", s1), ("s2", s2), ("s3", s3), ("s4", s4), ("s5", s5), ("s6", s6), ("s7", s7), ("s8", s8)]
