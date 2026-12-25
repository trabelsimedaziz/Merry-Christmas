"""The renderer: turns the point cloud of christmas_tree.py into letters, frames and an mp4.

Every frame is a pure function of time, so frames render in parallel.
Needs: numpy, pillow and ffmpeg (imageio-ffmpeg brings its own copy).
"""
import argparse, io, keyword, os, shutil, subprocess, sys, tokenize
import multiprocessing as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

TAU = 2 * np.pi
W, H, FPS = 1080, 1920, 30
CW, CH = 10, 18                       # one letter cell
COLS, ROWS = W // CW, 71              # the picture; the code panel is below
SH = ROWS * CH
F, DIST, PITCH = 2330., 7., np.radians(9)
HERE = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------ helpers used by the scene
def polar(a, r, y):
    a, r, y = np.broadcast_arrays(np.asarray(a, float), r, y)
    return np.stack([r * np.cos(a), y, r * np.sin(a)], -1)

def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)

def sphere(n):
    i = np.arange(n) + .5
    y, a = 1 - 2 * i / n, i * np.pi * (1 + 5 ** .5)
    r = np.sqrt(1 - y * y)
    return np.stack([r * np.cos(a), y, r * np.sin(a)], 1)

def turned(p, a):
    c, s = np.cos(a), np.sin(a)
    return p @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])

RAMPS = {                             # dark -> bright, per material
    "needle": ".'^<>v{}xyY&8W$#", "tinsel": "-=+oS$0@", "ball": ":co0O@", "wrap": ":;=b8B8B",
    "ribbon": "ixHXNH", "star": "+%$&#@", "light": "*", "snow": " .-~=:+*#%#", "sky": ".",
}
MATS = list(RAMPS)
KINDS = ["show", "sprout", "pop", "drop"]


class Letters:
    """A growing bag of coloured points that know when and how they appear."""
    def __init__(self):
        self.rows = []

    def add(self, p, n, colour, mat, born, how, home=(0, 0, 0)):
        k = len(p)
        f = lambda x, *s: np.broadcast_to(np.asarray(x, np.float32), (k, *s))
        m = np.vectorize(MATS.index)(mat) if isinstance(mat, np.ndarray) else MATS.index(mat)
        self.rows.append((f(p, 3), f(n, 3), f(colour, 3), np.broadcast_to(np.uint8(m), k), f(born),
                          np.full(k, KINDS.index(how), np.uint8), f(home, 3)))

    def __len__(self):
        return sum(len(r[0]) for r in self.rows)

    def pack(self):
        return [np.concatenate(c) for c in zip(*self.rows)]


# ------------------------------------------------------------------ fonts and the code panel
def font(size, bold=False):
    name = f"JetBrainsMono-{'Bold' if bold else 'Regular'}.ttf"
    for path in (os.path.join(HERE, "fonts", name), "/usr/share/fonts/truetype/jetbrains-mono/" + name, name,
                 "consolab.ttf" if bold else "consola.ttf", "Menlo.ttc", "DejaVuSansMono.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    raise SystemExit("No monospace font found: put JetBrainsMono-*.ttf in ./fonts")

INK = dict(text=(205, 210, 232), key=(240, 112, 128), num=(240, 170, 110), str=(196, 214, 140),
           com=(98, 104, 138), func=(130, 170, 255), dim=(66, 72, 106), gold=(236, 184, 92))
LINE, PANEL, FOLD = 30, SH + 62, 1340  # code line height, top of the code, header text

def paint_code(src, points):
    """The whole script as one tall strip, coloured with Python's own tokenizer."""
    lines = src.splitlines()
    tail = ["", "", "$ python christmas_tree.py", f"{points:,} points, 240 lights. Merry Christmas."]
    f = font(17)
    adv = f.getlength("M")
    img = Image.new("RGB", (W, LINE * (len(lines) + len(tail) + 1)))
    d = ImageDraw.Draw(img)
    put = lambda r, c, s, ink: d.text((74 + c * adv, r * LINE + 4), s, INK[ink], f)
    prev = ""
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        kind, s, (r, c) = tok.type, tok.string, tok.start
        if not s.strip():
            continue
        ink = "text"
        if kind == tokenize.COMMENT: ink = "com"
        elif kind == tokenize.NUMBER: ink = "num"
        elif kind == tokenize.STRING: ink = "str"
        elif kind == tokenize.NAME:
            if keyword.iskeyword(s): ink = "key"
            elif prev == "def" or tok.line[tok.end[1]:tok.end[1] + 1] == "(": ink = "func"
        for j, part in enumerate(s.split("\n")):
            put(r - 1 + j, c if j == 0 else 0, part, ink)
        prev = s
    for i in range(len(lines)):
        d.text((50, i * LINE + 4), str(i + 1), INK["dim"], f, anchor="ra")
    put(len(lines) + 2, 0, tail[2], "com")
    put(len(lines) + 3, 0, tail[3], "gold")
    return np.asarray(img, np.float32) / 255, len(lines)


# ------------------------------------------------------------------ everything computed once
def noise1(n, step, rng):
    k = rng.random(n // step)
    x = np.arange(n) / step
    i, f = x.astype(int), x % 1
    f = f * f * (3 - 2 * f)
    return k[i % len(k)] * (1 - f) + k[(i + 1) % len(k)] * f

class Stage:
    def __init__(s):
        import christmas_tree as scene
        s.sc = scene
        s.BAR, rng = scene.BAR, np.random.default_rng(7)
        q, (s.bulbs, s.wake) = scene.build()
        s.P, s.N, s.C, s.M, s.B, s.K, s.O = q.pack()
        s.total = len(s.P)
        s.wake = s.wake.astype(np.float32)
        s.bulbs = s.bulbs.astype(np.float32)
        # how much each point is lit by its nearest fairy light
        s.near = np.empty(s.total, np.int32); s.spill = np.empty(s.total, np.float32)
        for i in range(0, s.total, 40000):
            p = s.P[i:i + 40000]
            d = (p ** 2).sum(1)[:, None] + (s.bulbs ** 2).sum(1) - 2 * p @ s.bulbs.T
            s.near[i:i + 40000] = j = d.argmin(1)
            s.spill[i:i + 40000] = np.exp(-d[np.arange(len(p)), j] / .0045)
        # letters
        s.glyphs = "".join(sorted(set("".join(RAMPS.values()) + " /\\|-.:'*+^")))
        s.id = {c: i for i, c in enumerate(s.glyphs)}
        fb = font(16, True)
        s.atlas = np.zeros((len(s.glyphs), CH, CW), np.float32)
        for c, i in s.id.items():
            im = Image.new("L", (CW, CH)); ImageDraw.Draw(im).text((0, -2), c, 255, fb)
            s.atlas[i] = np.asarray(im) / 255
        width = max(map(len, RAMPS.values()))
        s.ramp = np.zeros((len(MATS), width), np.int32)
        s.rlen = np.array([len(RAMPS[m]) for m in MATS])
        for i, m in enumerate(MATS):
            s.ramp[i, :s.rlen[i]] = [s.id[c] for c in RAMPS[m]]
        s.grain = rng.random((ROWS, COLS)).astype(np.float32)
        s.tex = rng.random((128, 128)).astype(np.float32)
        # sky
        gx, gy = np.meshgrid(np.arange(COLS), np.arange(ROWS))
        s.gx, s.gy = gx, gy
        band = np.exp(-((gx - 78 + .75 * (gy - 18)) / 15.) ** 2)
        cloud = np.array(Image.fromarray((rng.random((12, 16)) * 255).astype(np.uint8)).resize((COLS, ROWS), 3)) / 255
        s.milky = rng.random((ROWS, COLS)) < band * .75 * np.clip(cloud * 1.8 - .45, 0, 1)
        s.stars = rng.random((ROWS, COLS)) < .013
        s.starch = rng.choice([s.id[c] for c in "+.*+"], (ROWS, COLS))
        # every star becomes a letter of the outro
        far = np.random.default_rng(11)
        ry, cx = np.nonzero(s.stars & (gy < 38))
        mixed = far.permutation(len(ry)); ry, cx = ry[mixed], cx[mixed]
        s.home = [((c + .5) * CW, (r + .5) * CH) for r, c in zip(ry, cx)]
        s.keys = landings(scene)
        assert len(s.home) >= len(s.keys), "more letters in OUTRO than stars in the sky"
        s.leave = np.array([s.keys[i % len(s.keys)][0] for i in range(len(ry))]) - far.uniform(.8, .95, len(ry))
        s.curl = far.uniform(-150, 150, len(ry))
        s.gone = np.full((ROWS, COLS), np.inf); s.gone[ry, cx] = s.leave
        s.phase = rng.random((ROWS, COLS)) * TAU
        # a forest that slides past as we walk around
        s.pan = 4320
        x = np.arange(s.pan); s.forest = np.zeros((2, s.pan), np.float32)
        for layer in range(2):
            for _ in range(150 - 40 * layer):
                c, h = rng.random() * s.pan, rng.uniform(70, 175 + 45 * layer)
                dist = np.abs((x - c + s.pan / 2) % s.pan - s.pan / 2)
                tier = (dist % 11) * 1.5                     # drooping branches
                s.forest[layer] = np.maximum(s.forest[layer], h - dist * 3.1 + tier - 8)
        # fireworks around the star
        m = 1500
        dirs = unit(rng.normal(0, 1, (m, 3)))
        s.spark = dirs * (rng.uniform(.25, 1, m) ** .5 * 2.5)[:, None]
        s.sparkt = rng.uniform(.8, 2.6, m); s.sparkc = rng.choice([s.id[c] for c in "*+^.*#"], m)
        # falling snow, in front of everything
        s.flakes = [(rng.random() * W, rng.random() * H, rng.uniform(50, 130), rng.uniform(8, 30), rng.random() * TAU,
                     int(rng.choice([3, 4, 5, 6], p=[.35, .35, .2, .1]))) for _ in range(120)]
        s.flakes += [(rng.random() * W, rng.random() * H, rng.uniform(150, 260), rng.uniform(20, 50),
                      rng.random() * TAU, int(rng.integers(10, 21))) for _ in range(20)]
        s.disc = {}
        for r in {f[5] for f in s.flakes}:
            y, x = np.mgrid[-r:r + 1, -r:r + 1]
            d = np.hypot(x, y) / r
            s.disc[r] = (np.clip(1 - d, 0, 1) ** (.8 if r < 8 else .6) * (.95 if r < 8 else .26)).astype(np.float32)
        s.pile = noise1(COLS, 9, rng) * .6 + rng.random(COLS) * .4
        # the code panel
        src = open(os.path.join(HERE, "christmas_tree.py"), encoding="utf8").read()
        s.code, n = paint_code(src, s.total)
        at = lambda name: src[:src.index(name)].count("\n")
        z = scene
        s.marks = np.array([
            (0, at("def comet")), (z.GROW, at("return fly, np")), (z.GROW + .15, at("def grow")),
            (z.GROW + 1.9, at("def bend")), (z.GARLAND - .1, at("q.add(p, unit(normal), colour")),
            (z.GARLAND, at("def garland")), (z.BALLS - .1, at('[1.0, 0.70, 0.24]')),
            (z.BALLS, at("def baubles")), (z.GIFTS - .2, at('paint[k % 7]')), (z.GIFTS - .05, at("def presents")),
            (z.HUSH, at('q.add(b, turned(')), (z.HUSH + .15, at("def star")), (z.STAR, at('GOLD, "star"')),
            (z.STAR + .1, at("def lights")), (z.WISH - .1, at("return where, wake")), (z.WISH, at("def wish")),
            (z.WISH + 2.2, at("return out")), (z.WISH + 2.4, at("def build")), (z.WISH + 3.6, at("return q, bulbs")),
            (z.WISH + 4.0, n + 2), (z.END + 19, n + 2)], float)
        s.f_open = {k: font(k, True) for k in range(14, 42)}
        s.f_hud, s.f_wish, s.f_file = font(16), font(58, True), font(18)
        s.dur = length(z)


# ------------------------------------------------------------------ one frame
ease = lambda x: (lambda c: c * c * (3 - 2 * c))(np.clip(x, 0, 1))

def blurred(arr, rad, size):
    im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).resize((270, size[1] // 4), 2)
    im = im.filter(ImageFilter.GaussianBlur(rad)).resize(size, 2)
    return np.asarray(im, np.float32) / 255

def outro_start(z):
    return (z.END + .7) * z.BAR

def length(z):
    return landings(z)[-1][0] + 3.2

def landings(z):
    """When does each star arrive as a letter? Left to right, as if typed."""
    out = []
    for row, text in enumerate(z.OUTRO):
        at = outro_start(z) + (.95, 1.95)[row]
        for col, c in enumerate(text):
            at += (.034, .030)[row] * (.6 + .8 * ((col * 7 + row * 3) % 5) / 4)
            if c != " ":
                out.append((at, row, col, c))
    return out

def outro(s, img, t):
    """The stars fall out of the sky and turn into the last two lines."""
    where = lambda row, col: (W / 2 + (col - len(s.sc.OUTRO[row]) / 2 + .5) * 24.6, 820 + row * 78)
    lay = Image.new("RGB", (W, H)); d = ImageDraw.Draw(lay)
    inks = (255, 214, 140), (150, 160, 205)
    last = None
    for i, (sx, sy) in enumerate(s.home):
        at, row, col, c = s.keys[i % len(s.keys)]
        x1, y1 = where(row, col)
        if t >= at:                                     # arrived: a small flash, then it stays
            if i < len(s.keys):
                hot = np.exp(-(t - at) * 7)
                d.text((x1, y1), c, tuple(int(v + (255 - v) * hot) for v in inks[row]), s.f_open[41], anchor="mm")
                last = (row, col) if last is None else max(last, (row, col))
            continue
        for ghost in range(5, -1, -1):                  # a short tail behind every letter
            e = np.clip((t - ghost * .022 - s.leave[i]) / (at - s.leave[i]), 0, 1)
            if e <= 0:
                continue
            q = e * e * (3 - 2 * e)
            curl = np.sin(np.pi * q) * s.curl[i]
            x, y = sx + (x1 - sx) * q + curl, sy + (y1 - sy) * q + abs(curl) * .35
            mix = np.array([205, 220, 255]) * (1 - q) + np.array(inks[row]) * q
            d.text((x, y), c, tuple(int(v) for v in mix * (.22 * (1 - ghost / 6) if ghost else 1)),
                   s.f_open[int(16 + 25 * q)], anchor="mm")
    if last and (t < s.keys[-1][0] or t % .7 < .4):     # the cursor
        x, y = where(last[0], last[1] + 1)
        d.rectangle((x - 10, y - 24, x + 11, y + 20), fill=(236, 184, 92))
    a = np.asarray(lay, np.float32) / 255
    img += a + blurred(a, 3, (W, H)) * .8 + blurred(a, 11, (W, H)) * .6

def frame(s, t):
    z, BAR = s.sc, s.BAR
    T = lambda bar: t - bar * BAR                      # seconds since a bar
    theta = np.radians(TAU * 0 + 345 + 360 * t / (z.END * BAR))
    ct, st, cp, sp = np.cos(theta), np.sin(theta), np.cos(PITCH), np.sin(PITCH)
    lift = ease(T(z.HUSH + .3) / 2.2)
    cy, zoom, ty = 690 - 105 * lift, 1 + .02 * ease(t / 12) + .04 * lift, 1.1
    f = F * zoom

    def project(p):
        x = p[:, 0] * ct + p[:, 2] * st
        zz = p[:, 2] * ct - p[:, 0] * st
        yc = p[:, 1] - ty
        d = DIST - (yc * sp + zz * cp)
        return W / 2 + f * x / d, cy - f * (yc * cp - zz * sp) / d, d

    hush = 1 - .62 * ease(T(z.HUSH + .1) / .9) * (T(z.STAR) < 0)
    lit = np.clip(T(z.STAR), 0, None) if T(z.STAR) > 0 else 0
    warm = 1 - np.exp(-lit * 1.4)
    flash = np.exp(-lit * 2.6) if lit else 0.

    rgb = np.zeros((ROWS, COLS, 3), np.float32)        # letter colour
    fill = np.zeros((ROWS, COLS, 3), np.float32)       # colour behind the letter
    ch = np.full((ROWS, COLS), s.id[" "])

    # --- sky
    tw = .55 + .45 * np.sin(s.phase + t * 2.2)
    m = s.milky; rgb[m] = np.array([.42, .46, .72]) * (.55 + .35 * tw[m])[:, None]; ch[m] = s.id["."]
    m = s.stars & (s.gone > t); rgb[m] = np.array([.80, .86, 1.]) * (.35 + .65 * tw[m])[:, None]; ch[m] = s.starch[m]

    # --- snow field: shoot a ray through every cell and see where it lands
    a, b = ((s.gx + .5) * CW - W / 2) / f, (cy - (s.gy + .5) * CH) / f
    den = sp - b * cp
    base = int((cy + 165) // CH)
    ground = (s.gy >= base) & (den > .01)
    d = np.where(ground, (ty + DIST * sp) / np.maximum(den, .01), 1)
    zc = (DIST - d) * cp - b * d * sp
    xw, zw = a * d * ct - zc * st, a * d * st + zc * ct
    r = np.hypot(xw, zw)
    grit = s.tex[(xw * 17).astype(int) % 128, (zw * 9).astype(int) % 128]
    lum = np.where(grit > .5, .10 + .13 * grit, 0) * np.clip((s.gy - base) / 9., .25, 1)
    ring = np.zeros_like(r)
    def wave(cx, cz, age, power, speed=2.6, wide=.10):
        if 0 < age < 1.6:
            q = np.hypot(xw - cx, zw - cz)
            ring[:] += power * np.exp(-((q - speed * age ** .8) / (wide + .16 * age)) ** 2) * np.exp(-2.1 * age)
    wave(0, 0, T(z.GROW), 1.7)
    wave(0, 0, T(z.STAR), 2.6, 2.4, .2)
    for k in range(8):                                  # presents land with a puff
        g = T(0) - z.note(z.GIFTS, k)
        if 0 < g < 1.6:
            c = s.gift[k] if hasattr(s, "gift") else (0, 0)
            wave(c[0], c[1], g, .75, 1.0, .06)
    glow = warm * np.exp(-(r / 1.5) ** 2) * (.45 + .8 * grit)
    snow = np.clip(lum + ring * (.55 + .6 * grit) + glow, 0, 1.25)
    col = (lum + ring * (.5 + .5 * grit))[..., None] * np.array([.66, .72, 1.]) + glow[..., None] * np.array([1.05, .62, .34])
    k = np.clip((snow * (s.rlen[7] - 1)).astype(int), 0, s.rlen[7] - 1)
    rgb[ground] = col[ground]; ch[ground] = s.ramp[7][k][ground]; fill[ground] = col[ground] * .22 * (snow > .3)[ground][:, None]

    # --- forest: pixel silhouettes, with letters for texture
    wood = []
    for layer, speed in enumerate((.6, 1.)):
        h = np.interp((np.arange(W) + theta / TAU * s.pan * speed) % s.pan, np.arange(s.pan), s.forest[layer], period=s.pan)
        up = (base + 2) * CH - np.arange(SH)[:, None]
        wood.append((np.clip(h - up, 0, 1) * (up > 0), np.clip(up / 70, 0, 1)))
        m = (((base + 2) - s.gy - .2) * CH < h[CW // 2::CW]) & (s.gy < base + 2)
        rgb[m] = np.array([[.16, .24, .48], [.09, .14, .30]])[layer] * (.5 + .7 * s.grain[m])[:, None]
        ch[m] = np.where(s.grain < .5, s.id["|"], s.id[":"])[m]; fill[m] = 0

    # --- the tree and all it carries
    age = t - s.B
    seen = (age > 0) | ((s.K == 3) & (age > -.85))
    if seen.any():
        P, N, C, M, K, O, A = s.P[seen], s.N[seen], s.C[seen], s.M[seen], s.K[seen], s.O[seen], age[seen]
        young = A < 1.6
        if young.any():
            P = P.copy(); i = np.flatnonzero(young); a1, k1 = A[i], K[i]
            size = np.ones_like(a1)
            m = k1 == 1; size[m] = 1 - np.exp(-7 * a1[m]) * np.cos(9 * a1[m])
            m = k1 == 2; size[m] = 1 - np.exp(-8 * a1[m]) * np.cos(16 * a1[m])
            P[i] = O[i] + (P[i] - O[i]) * size[:, None]
            m = k1 == 3; j = i[m]; aj = a1[m]
            P[j, 1] = np.where(aj < 0, P[j, 1] + 4.6 * aj ** 2,
                               P[j, 1] * (1 - .28 * np.exp(-7 * np.maximum(aj, 0)) * np.sin(17 * np.maximum(aj, 0))))
        x, y, d = project(P)
        cx, ry = np.floor(x / CW).astype(np.int32), np.floor(y / CH).astype(np.int32)
        ok = (cx >= 0) & (cx < COLS) & (ry >= 0) & (ry < ROWS)
        cell = (ry * COLS + cx)[ok]; d = d[ok].astype(np.float32)
        zb = np.full(ROWS * COLS, 1e9, np.float32); np.minimum.at(zb, cell, d)
        front = np.flatnonzero(d < zb[cell] + .035)      # only what the eye can see
        cell = cell[front]; idx = np.flatnonzero(ok)[front]
        N, C, M, A, src = N[idx], C[idx], M[idx], A[idx], np.flatnonzero(seen)[idx]
        nx = N[:, 0] * ct + N[:, 2] * st; nz = N[:, 2] * ct - N[:, 0] * st; ny = N[:, 1]
        key = np.clip(-.42 * nx + .55 * ny + .72 * nz, 0, 1)
        light = (.30 + .95 * key) * hush
        spec = np.where(M == 2, np.clip(key, 0, 1) ** 14 * .9, 0) * hush
        blink = np.clip((t - s.wake) * 5, 0, 1) * (.72 + .28 * np.sin(t * 3.1 + np.arange(240) * 2.4)) \
            * (1 + 2.2 * np.exp(-np.maximum(t - s.wake, 0) * 4))
        c = C * light[:, None] + spec[:, None]
        c += (s.spill[src] * blink[s.near[src]] * .55)[:, None] * np.array([1., .66, .26]) * (.35 + C)
        c += warm * .10 * C * np.array([1.6, 1., .6])
        bulb = M == 6; c[bulb] = C[bulb] * (1.25 * blink[s.near[src]])[bulb][:, None]
        gold = M == 5; c[gold] = C[gold] * (.55 + .65 * key[gold])[:, None] * (1 + 1.2 * flash)
        hot = np.exp(-np.where(A < 0, 40, A) * np.where(M == 0, 3.6, 5.)) * np.where(M == 0, .55, .5)
        hot[(M == 5) | (M == 6)] = 0
        c = c * (1 - hot[:, None]) + hot[:, None] * np.array([.80, .95, .92])
        n = np.bincount(cell, minlength=ROWS * COLS)
        out = np.stack([np.bincount(cell, c[:, i], ROWS * COLS) for i in range(3)], 1) / np.maximum(n, 1)[:, None]
        votes = np.bincount(cell * len(MATS) + M, np.where(M == 6, 4., 1.), ROWS * COLS * len(MATS)).reshape(-1, len(MATS))
        mat = votes.argmax(1).reshape(ROWS, COLS)
        out = out.reshape(ROWS, COLS, 3).astype(np.float32); hit = (n > 0).reshape(ROWS, COLS)
        leaf = mat == 0                                  # deeper shadows between the branches
        out[leaf] *= np.clip((out[leaf].max(-1) / .26) ** .9, .22, 1.55)[:, None]
        L = out.max(-1) ** .75 * .92 + (s.grain - .5) * .34
        k = np.clip((L * s.rlen[mat]).astype(int), 0, s.rlen[mat] - 1)
        solid = np.array([.13, .22, .50, .50, .30, .34, .6, .2, 0])[mat]
        rgb[hit] = (out * 1.12)[hit]; fill[hit] = (out * solid[..., None])[hit]; ch[hit] = s.ramp[mat, k][hit]
        zb = zb.reshape(ROWS, COLS)
    else:
        zb = np.full((ROWS, COLS), 1e9)

    # --- loose sparks: the comet, then the fireworks
    def sprinkle(p, g, colour, glyph):
        x, y, d = project(p)
        cx, ry = (x // CW).astype(int), (y // CH).astype(int)
        ok = (cx >= 0) & (cx < COLS) & (ry >= 0) & (ry < ROWS) & (g > .03)
        ok[ok] &= d[ok] < zb[ry[ok], cx[ok]] + .4
        e = np.zeros((ROWS, COLS)); np.maximum.at(e, (ry[ok], cx[ok]), g[ok])
        m = e > 0
        rgb[m] = np.maximum(rgb[m] * .3, e[m][:, None] * colour); fill[m] += (e[m] ** 2 * .16)[:, None] * colour
        if glyph is None:
            ch[m] = s.ramp[7][np.clip((e * 8 + 2 + s.grain).astype(int), 2, s.rlen[7] - 1)][m]
        else:
            ch[ry[ok], cx[ok]] = glyph[ok]

    if t < z.GROW * BAR + .7:
        p, g = z.comet(t, np.random.default_rng(3))
        # the comet lives in camera space, so it always falls from the upper left
        p = np.stack([p[:, 0] * ct, p[:, 1] + .12, p[:, 0] * st], 1)
        sprinkle(p, np.clip(g * 1.5, 0, 1.5), np.array([1., .95, .90]), None)
    if 0 < lit < 2.7:
        drag = (1 - np.exp(-2.1 * lit)) / 2.1 * 1.35
        p = z.TIP + s.spark * drag; p[:, 1] -= .16 * lit ** 2
        g = np.clip(1 - lit / s.sparkt, 0, 1) ** .7 * (.6 + .4 * np.sin(lit * 25 + s.sparkt * 40))
        sprinkle(p, g * 1.1, np.array([1., .74, .34]), s.sparkc)
        sx, sy, _ = project(z.TIP[None])                  # rays drawn with / \ | -
        dx, dy = (s.gx + .5) * CW - sx[0], (s.gy + .5) * CH - sy[0]
        rr, an = np.hypot(dx, dy), np.arctan2(-dy, dx) % np.pi
        spoke = np.abs((np.arctan2(dy, dx) / TAU * 20 + .5) % 1 - .5) < .10
        m = spoke & (rr > 85) & (rr < 90 + 260 * min(lit * 3, 1)) & (s.grain > .25) & (zb > 1e8)
        e = np.exp(-3.2 * lit) * 1.5
        if e > .05:
            rgb[m] = np.array([1., .82, .5]) * e
            q8 = (an / np.pi * 4 + .5).astype(int) % 4
            ch[m] = np.array([s.id[c] for c in "-/|\\"])[q8][m]

    letters = int((ch[:ROWS - 1] != s.id[" "]).sum())
    # --- snow gathers on the ledge between picture and code
    e = np.clip((s.pile * .9 + .25 + t / 21), 0, 2)
    for row, need in ((ROWS - 1, .3), (ROWS - 2, 1.05)):
        m = e > need
        ch[row, m] = np.array([s.id[c] for c in "#%&@8$"])[(s.grain[row, m] * 6).astype(int)]
        rgb[row, m] = np.array([.62, .70, 1.]) * (.75 + .3 * s.grain[row, m])[:, None]; fill[row, m] = [.10, .12, .24]

    # --- letters -> pixels
    big = lambda g: np.repeat(np.repeat(g, CH, 0), CW, 1)
    mask = s.atlas[ch].transpose(0, 2, 1, 3).reshape(SH, W, 1)
    img = np.zeros((H, W, 3), np.float32)
    v = np.linspace(0, 1, SH)[:, None]
    hz = (cy + 60) / SH
    night = np.where(v < hz, np.array([.028, .035, .13]) + (v / hz) ** 1.6 * np.array([.035, .075, .24]),
                     np.array([.022, .026, .060]) + np.exp(-(v - hz) * 16) * np.array([.04, .08, .22]))
    night = night[:, None] * np.array([1, 1, 1.]) * (1 - .15 * warm)
    for (a, soft), tone in zip(wood, ([.022, .034, .115], [.012, .019, .062])):
        a = (a * (.25 + .75 * soft))[..., None]
        night = night * (1 - a) + a * np.array(tone)
    night = night * (1 - .82 * big((zb < 1e8).astype(np.float32)))[..., None]   # the tree hides what is behind it
    img[:SH] = night + big(fill) * (1 - .3 * mask) + big(rgb) * mask

    # --- light spills out of the bright letters
    energy = np.clip(fill * 1.0 + rgb * s.atlas.mean((1, 2))[ch][..., None] * 1.7 - .05, 0, 1)
    img[:SH] += blurred(energy, 3.2, (W, SH)) * .55 + blurred(energy, 15, (W, SH)) * .38

    if lit:                                              # the star's own flare
        sx, sy, _ = project(z.TIP[None]); sx, sy = sx[0], sy[0]
        X, Y = np.arange(W) - sx, np.arange(SH)[:, None] - sy
        rr = np.hypot(X, Y)
        g = (.75 * flash) * np.exp(-(rr / 62) ** 1.3) + (.13 + .45 * flash) * np.exp(-rr / 190)
        pulse = .16 + .05 * np.sin(t * 4) + 1.0 * flash
        g += pulse * (np.exp(-np.abs(Y) / 2.) * np.exp(-np.abs(X) / (75 + 260 * flash))
                      + np.exp(-np.abs(X) / 2.) * np.exp(-np.abs(Y) / (110 + 260 * flash)))
        img[:SH] += (g[..., None] * np.array([1., .74, .42])).astype(np.float32)
        haze = np.exp(-(((np.arange(W) - W / 2) / 520) ** 2)) * np.exp(-((np.arange(SH)[:, None] - 1000) / 230.) ** 2)
        img[:SH] += (haze * warm * .11)[..., None] * np.array([1., .55, .28])

    # --- the wish
    found = z.wish(t, np.random.default_rng(int(t * 15)))
    if found:
        lay = Image.new("L", (W, 200)); dr = ImageDraw.Draw(lay)
        for c, i, row, jump, g in found:
            one = Image.new("L", (90, 130)); ImageDraw.Draw(one).text((45, 64), c, 255, s.f_wish, anchor="mm")
            one = one.point(lambda p, g=g: int(p * min(g, 2.6) / 2.6))
            lay.paste(one, (int(W / 2 + i * 37 - 45), int(8 + row * 58 - jump * 60)), one.point(lambda p: 255 * (p > 0)))
        a = np.asarray(lay, np.float32)[..., None] / 255 * 2.6
        halo = blurred(np.repeat(a, 3, 2) * .7, 4.5, (W, 200))
        y0 = 1066
        img[y0:y0 + 200] = img[y0:y0 + 200] * (1 - .75 * np.clip(a, 0, 1)) + (a * .95 + halo * .9) * np.array([1., .80, .50])

    # --- the script, following along
    img[SH:] = np.array([.013, .013, .040])
    img[SH:SH + 60] += (np.linspace(1, 0, 60)[:, None, None] ** 2 * np.array([.06, .08, .20]))
    line = np.interp(t / BAR, s.marks[:, 0], s.marks[:, 1])
    room = H - PANEL
    y0 = int((line - 6) * LINE); strip = np.zeros((room, W, 3), np.float32)
    a0, a1 = max(y0, 0), min(y0 + room, len(s.code)); strip[a0 - y0:a1 - y0] = s.code[a0:a1]
    row = int(round(line)) * LINE - y0
    bar = np.zeros((room, 1, 1), np.float32); bar[max(row, 0):row + LINE] = 1
    yy = np.arange(room)[:, None, None]
    img[PANEL:] += bar * np.array([.045, .065, .17]) + strip * np.clip(yy / 60, 0, 1) * np.clip((room - yy) / 110, 0, 1)

    # --- small print
    ui = Image.new("RGB", (W, SH + 60)); dr = ImageDraw.Draw(ui)
    if z.HANDLE:
        dr.text((24, 1222), z.HANDLE, (215, 220, 240), s.f_hud)
    n = int((t > s.wake).sum())
    dr.text((W - 24, 1222), f"rotation {np.degrees(theta) % 360:06.2f}°   lights {n:3d}   letters {letters:,}",
            (120, 126, 160), s.f_hud, anchor="ra")
    dr.text((24, SH + 22), "christmas_tree.py", (222, 226, 245), s.f_file)
    dr.text((W - 24, SH + 22), f"running · {FPS} fps", INK["gold"], s.f_file, anchor="ra")
    k = .45 + .55 * (np.sin(t * TAU / BAR) > 0)
    dr.ellipse((W - 230, SH + 29, W - 220, SH + 39), tuple(int(c * k) for c in INK["gold"]))
    img[1210:SH + 60] = np.maximum(img[1210:SH + 60], np.asarray(ui, np.float32)[1210:] / 255)

    # --- snow falls in front of everything
    for x, y, v, sway, ph, r in s.flakes:
        x = int((x + sway * np.sin(t * .8 + ph) + v * .12 * t) % (W + 60) - 30)
        y = int((y + v * t) % (H + 60) - 30)
        x0, x1, y0, y1 = max(x - r, 0), min(x + r + 1, W), max(y - r, 0), min(y + r + 1, H)
        if x0 < x1 and y0 < y1:
            spr = s.disc[r][y0 - y + r:y1 - y + r, x0 - x + r:x1 - x + r, None] * (1 if y < SH else .4)
            img[y0:y1, x0:x1] += spr * np.array([.66, .72, .95])

    go = outro_start(z)
    img *= ease(t / .25) * (1 - ease((t - go - .1) / 1.3))
    if t > go:
        outro(s, img, t)
        img *= 1 - ease((t - s.dur + .7) / .6)
    # soft shoulder: bright things glow instead of clipping flat
    img = np.where(img > .75, .75 + .25 * np.tanh((img - .75) / .5), img)
    return (np.clip(img, 0, 1) * 255 + .5).astype(np.uint8)


# ------------------------------------------------------------------ frames -> mp4
stage = None

def setup():
    global stage
    stage = Stage()
    stage.gift = [stage.O[stage.K == 3][stage.B[stage.K == 3] == np.float32(stage.sc.note(stage.sc.GIFTS, k))][0][[0, 2]]
                  for k in range(8)]

def shot(i):
    return frame(stage, i / FPS).tobytes()

def find_ffmpeg():
    """The one on this computer, or else the copy that pip installed."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        sys.exit("FFmpeg not found. Run: pip install -r requirements.txt")

def film(out):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, out))
    ap.add_argument("--still", type=float, nargs="*", help="save single frames at these seconds instead")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    o = ap.parse_args()
    if o.still:
        setup()
        for t in o.still:
            Image.fromarray(frame(stage, t)).save(f"still_{t:05.2f}.png")
        return
    ffmpeg = find_ffmpeg()
    import carol, christmas_tree as z
    dur = length(z)
    wav = carol.write(os.path.join(HERE, "carol.wav"), z, dur)
    total = round(dur * FPS)
    ff = subprocess.Popen(
        [ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-i", wav, "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
         "-movflags", "+faststart", "-shortest", o.out], stdin=subprocess.PIPE)
    with mp.Pool(o.jobs, setup) as pool:
        for i, raw in enumerate(pool.imap(shot, range(total), 2)):
            ff.stdin.write(raw)
            if i % 30 == 0:
                print(f"\r{i}/{total} frames", end="", flush=True)
    ff.stdin.close()
    if ff.wait():
        sys.exit("ffmpeg failed")
    print(f"\r{total} frames -> {o.out}")
