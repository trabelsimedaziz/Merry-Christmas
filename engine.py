"""Plays christmas_tree.py live in the terminal: points -> letters -> coloured text.

Every frame is a pure function of time, so a slow terminal skips frames but never
falls behind the music. Needs only numpy.
"""
import argparse, os, shutil, subprocess, sys, tempfile, threading, time
import numpy as np

TAU = 2 * np.pi
DIST, PITCH, LOOK = 7.0, np.radians(9), 1.1   # the camera
CELL = 0.5                                     # a letter is half as wide as it is tall
FPS = 24


# ------------------------------------------------------- helpers used by the scene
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


RAMPS = {                                      # dark -> bright, per material
    "needle": ".'^<>v{}xyY&8W$#", "tinsel": "-=+oS$0@", "ball": ":co0O@", "wrap": ":;=b8B8B",
    "ribbon": "ixHXNH", "star": "+%$&#@", "light": "*",
}
MATS = list(RAMPS)
KINDS = ["show", "sprout", "pop", "drop"]
SNOW = " .-~=:+*#%#"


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

    def pack(self, keep, rng):
        """A terminal has few cells, so a random share of the points is plenty."""
        out = [np.concatenate(c) for c in zip(*self.rows)]
        pick = np.flatnonzero(rng.random(len(out[0])) < keep)
        return [c[pick] for c in out]


# ------------------------------------------------------- the outro's clock
def outro_start(z):
    return (z.END + .7) * z.BAR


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


def length(z):
    return landings(z)[-1][0] + 3.2


# ------------------------------------------------------- big letters for the wish
FONT = {c: g.split() for c, g in {
    "A": ".###. #...# ##### #...# #...#", "B": "####. #...# ####. #...# ####.", "C": ".#### #.... #.... #.... .####",
    "D": "####. #...# #...# #...# ####.", "E": "##### #.... ####. #.... #####", "F": "##### #.... ####. #.... #....",
    "G": ".#### #.... #..## #...# .####", "H": "#...# #...# ##### #...# #...#", "I": "##### ..#.. ..#.. ..#.. #####",
    "J": "..### ...#. ...#. #..#. .##..", "K": "#...# #..#. ###.. #..#. #...#", "L": "#.... #.... #.... #.... #####",
    "M": "#...# ##.## #.#.# #...# #...#", "N": "#...# ##..# #.#.# #..## #...#", "O": ".###. #...# #...# #...# .###.",
    "P": "####. #...# ####. #.... #....", "Q": ".###. #...# #.#.# #..#. .##.#", "R": "####. #...# ####. #..#. #...#",
    "S": ".#### #.... .###. ....# ####.", "T": "##### ..#.. ..#.. ..#.. ..#..", "U": "#...# #...# #...# #...# .###.",
    "V": "#...# #...# #...# .#.#. ..#..", "W": "#...# #...# #.#.# ##.## #...#", "X": "#...# .#.#. ..#.. .#.#. #...#",
    "Y": "#...# .#.#. ..#.. ..#.. ..#..", "Z": "##### ...#. ..#.. .#... #####", "0": ".###. #..## #.#.# ##..# .###.",
    "1": "..#.. .##.. ..#.. ..#.. .###.", "2": "####. ....# .###. #.... #####", "3": "####. ....# .###. ....# ####.",
    "4": "#...# #...# ##### ....# ....#", "5": "##### #.... ####. ....# ####.", "6": ".###. #.... ####. #...# .###.",
    "7": "##### ....# ...#. ..#.. ..#..", "8": ".###. #...# .###. #...# .###.", "9": ".###. #...# .#### ....# .###.",
    "!": "..#.. ..#.. ..#.. ..... ..#..", ".": "..... ..... ..... ..... ..#..", ",": "..... ..... ..... ..#.. .#...",
    "'": "..#.. ..#.. ..... ..... .....", "-": "..... ..... .###. ..... .....", "&": ".##.. #..#. .##.. #..#. .##.#",
}.items()}


def big(c):
    """5x5 pixels packed two to a cell with half blocks: three rows of text."""
    g = np.array([[p == "#" for p in row] for row in FONT[c]] + [[False] * 5])
    return [["\u2588" if a and b else "\u2580" if a else "\u2584" if b else "" for a, b in zip(g[i], g[i + 1])]
            for i in (0, 2, 4)]


# ------------------------------------------------------- the stage
ease = lambda x: (lambda c: c * c * (3 - 2 * c))(np.clip(x, 0, 1))


def blur(a, times):
    """Soft light: letters are narrow, so blur twice as far sideways."""
    for _ in range(times):
        for axis, reach in ((1, 1), (1, 2), (0, 1)):
            a = .5 * a + .25 * (np.roll(a, reach, axis) + np.roll(a, -reach, axis))
    return a


class Stage:
    def __init__(s, scene, cols, rows):
        s.z = scene
        q, (bulbs, wake) = scene.build()
        s.P, s.N, s.C, s.M, s.B, s.K, s.O = q.pack(np.clip(rows * cols / 26000, .16, .34), np.random.default_rng(1))
        s.wake = wake.astype(np.float32)
        bulbs = bulbs.astype(np.float32)
        s.near, s.spill = np.empty(len(s.P), np.int32), np.empty(len(s.P), np.float32)
        for i in range(0, len(s.P), 20000):    # each point is lit by its nearest fairy light
            p = s.P[i:i + 20000]
            d = (p ** 2).sum(1)[:, None] + (bulbs ** 2).sum(1) - 2 * p @ bulbs.T
            s.near[i:i + 20000] = j = d.argmin(1)
            s.spill[i:i + 20000] = np.exp(-d[np.arange(len(p)), j] / .0045)
        s.rlen = np.array([len(RAMPS[m]) for m in MATS])
        s.ramp = np.full((len(MATS), max(s.rlen)), " ")
        for i, m in enumerate(MATS):
            s.ramp[i, :s.rlen[i]] = list(RAMPS[m])
        s.snow = np.array(list(SNOW))
        s.gift = [s.O[(s.K == 3) & (s.B == np.float32(scene.note(scene.GIFTS, k)))][0][[0, 2]] for k in range(8)]
        rng = np.random.default_rng(7)
        m = 900
        s.spark = unit(rng.normal(0, 1, (m, 3))) * (rng.uniform(.25, 1, m) ** .5 * 2.5)[:, None]
        s.sparkt, s.sparkc = rng.uniform(.8, 2.6, m), rng.choice(list("*+^.*#"), m)
        s.tex = rng.random((128, 128)).astype(np.float32)
        x = np.arange(2400)                    # the forest, in units of 1/100
        s.wood = np.zeros((2, 2400))
        for layer in range(2):
            for _ in range(110 - 30 * layer):
                c, h = rng.random() * 2400, rng.uniform(16, 40 + 10 * layer)
                d = np.abs((x - c + 1200) % 2400 - 1200)
                s.wood[layer] = np.maximum(s.wood[layer], h - d * 2.6 + (d % 4))
        s.keys = landings(scene)
        s.resize(cols, rows)

    def resize(s, cols, rows):
        s.cols, s.rows = cols, rows
        z, rng = s.z, np.random.default_rng(12)
        words = "".join(z.WORDS).replace(" ", "").upper()
        s.big = rows >= 36 and cols >= 6 * max(map(len, z.WORDS)) + 2 and all(c in FONT for c in words)
        s.foot = 7 if s.big else 3             # rows kept free for the wish
        s.unit = min((rows - s.foot - 1) / 2.92, cols * CELL / 2.95)
        s.gx, s.gy = np.meshgrid(np.arange(cols), np.arange(rows))
        s.grain = rng.random((rows, cols)).astype(np.float32)
        s.phase = rng.random((rows, cols)) * TAU
        s.sky = max(int(rows * .5), 3)
        band = np.exp(-(((s.gx / cols - .74) * 1.5 + (s.gy / rows - .25) * .7) / .15) ** 2)
        s.milky = rng.random((rows, cols)) < band * .30
        area = s.sky * cols
        n = min(max(int(area * .014), len(s.keys) + 12), area // 2)
        spot = rng.choice(area, n, replace=False)
        s.home = np.stack([spot % cols, spot // cols], 1)
        s.stars = np.zeros((rows, cols), bool); s.stars[s.home[:, 1], s.home[:, 0]] = True
        s.starch = rng.choice(list("+.*+"), (rows, cols))
        land = np.array([s.keys[i % len(s.keys)][0] for i in range(n)])
        s.leave = land - rng.uniform(.8, .95, n)
        s.curl = rng.uniform(-.13, .13, n) * cols
        s.gone = np.full((rows, cols), np.inf); s.gone[s.home[:, 1], s.home[:, 0]] = s.leave
        n = int(rows * cols / 95)
        s.flakes = [rng.random(n) * cols, rng.random(n) * rows, rng.uniform(.045, .13, n) * rows,
                    rng.random(n) * TAU, rng.choice(list("..'*"), n)]

    # --------------------------------------------------- one frame: letters, ink, paper
    def frame(s, t):
        z, BAR, rows, cols = s.z, s.z.BAR, s.rows, s.cols
        T = lambda bar: t - bar * BAR          # seconds since a bar
        theta = np.radians(345 + 360 * t / (z.END * BAR))
        ct, st, cp, sp = np.cos(theta), np.sin(theta), np.cos(PITCH), np.sin(PITCH)
        lift = ease(T(z.HUSH + .3) / 2.2)
        # first the tree stands low; later we look up, to make room for star and wish
        cy = (rows - s.foot - 1.5 - 1.42 * s.unit) + (1 - lift) * min(s.foot * .55, .2 * s.unit)
        f = s.unit * DIST

        def project(p):
            x = p[:, 0] * ct + p[:, 2] * st
            zz = p[:, 2] * ct - p[:, 0] * st
            yc = p[:, 1] - LOOK
            d = DIST - (yc * sp + zz * cp)
            return cols / 2 + f / CELL * x / d, cy - f * (yc * cp - zz * sp) / d, d

        hush = 1 - .62 * ease(T(z.HUSH + .1) / .9) * (T(z.STAR) < 0)
        lit = max(T(z.STAR), 0)
        warm, flash = 1 - np.exp(-lit * 1.4), np.exp(-lit * 2.6) if lit else 0.
        ch = np.full((rows, cols), " ")
        ink = np.zeros((rows, cols, 3), np.float32)
        paper = np.zeros((rows, cols, 3), np.float32)
        shine = np.zeros((rows, cols, 3), np.float32)

        # --- sky
        tw = .55 + .45 * np.sin(s.phase + t * 2.2)
        m = s.milky; ink[m] = np.array([.40, .45, .72]) * (.45 + .35 * tw[m])[:, None]; ch[m] = "."
        m = s.stars & (s.gone > t); ink[m] = np.array([.80, .86, 1.]) * (.35 + .65 * tw[m])[:, None]; ch[m] = s.starch[m]

        # --- the snow field: where does the ray through each cell land?
        base = int(cy + .30 * s.unit)
        a, b = (s.gx + .5 - cols / 2) * CELL / f, (cy - s.gy - .5) / f
        den = sp - b * cp
        ground = (s.gy >= base) & (den > .01)
        d = np.where(ground, (LOOK + DIST * sp) / np.maximum(den, .01), 1)
        zc = (DIST - d) * cp - b * d * sp
        xw, zw = a * d * ct - zc * st, a * d * st + zc * ct
        r = np.hypot(xw, zw)
        grit = s.tex[(xw * 13).astype(int) % 128, (zw * 7).astype(int) % 128]
        ring = np.zeros_like(r)

        def wave(x, y, age, power, speed, wide):
            if 0 < age < 1.6:
                far = np.hypot(xw - x, zw - y)
                ring[:] += power * np.exp(-((far - speed * age ** .8) / (wide + .16 * age)) ** 2) * np.exp(-2.1 * age)
        wave(0, 0, T(z.GROW), 1.7, 2.6, .12)
        wave(0, 0, T(z.STAR), 2.6, 2.4, .2)
        for k in range(8):
            wave(*s.gift[k], t - z.note(z.GIFTS, k), .75, 1.0, .08)
        lum = np.where(grit > .62, .10 + .13 * grit, 0) + ring * (.55 + .6 * grit)
        glow = warm * np.exp(-(r / 1.5) ** 2) * (.35 + .75 * grit) * 1.15
        col = lum[..., None] * np.array([.70, .76, 1.]) + glow[..., None] * np.array([1.05, .62, .34])
        k = np.clip(((lum + glow) * 10).astype(int), 0, 10)
        ink[ground], ch[ground] = col[ground] * 1.1, s.snow[k][ground]
        paper[ground] = (col * .20 * (lum + glow > .3)[..., None])[ground]

        # --- night sky, and the forest in front of it
        v = np.clip((s.gy[:, :1] + .5) / max(base, 1), 0, 1.4)
        night = np.where(v < 1, np.array([.020, .026, .095]) + v ** 1.6 * np.array([.022, .050, .17]), [.020, .023, .052])
        night = np.repeat(night[:, None], cols, 1).astype(np.float32)
        for layer, (speed, tone, tint) in enumerate([(.6, [.020, .032, .10], [.15, .22, .44]), (1., [.010, .016, .05], [.09, .13, .27])]):
            pos = ((np.arange(cols) - cols / 2) * CELL / s.unit * 100 + theta / TAU * 2400 * speed) % 2400
            h = np.interp(pos, np.arange(2400), s.wood[layer], period=2400) / 100 * s.unit
            m = (base + 1 - s.gy - .5 < h) & (s.gy <= base)
            night[m] = tone; ink[m] = np.array(tint) * (.5 + .7 * s.grain[m])[:, None]
            ch[m] = np.where(s.grain < .5, "|", ":")[m]

        # --- the tree and all it carries
        zb = np.full(rows * cols, 1e9, np.float32)
        age = t - s.B
        seen = np.flatnonzero((age > 0) | ((s.K == 3) & (age > -.85)))
        if len(seen):
            P, A, K = s.P[seen], age[seen], s.K[seen]
            i = np.flatnonzero(A < 1.6)
            if len(i):                         # newcomers sprout, pop, or drop from the sky
                a1, k1 = A[i], K[i]
                size = np.ones_like(a1)
                m = k1 == 1; size[m] = 1 - np.exp(-7 * a1[m]) * np.cos(9 * a1[m])
                m = k1 == 2; size[m] = 1 - np.exp(-8 * a1[m]) * np.cos(16 * a1[m])
                P[i] = s.O[seen[i]] + (P[i] - s.O[seen[i]]) * size[:, None]
                j = i[k1 == 3]; aj = A[j]; up = np.maximum(aj, 0)
                P[j, 1] = np.where(aj < 0, P[j, 1] + 4.6 * aj ** 2, P[j, 1] * (1 - .28 * np.exp(-7 * up) * np.sin(17 * up)))
            x, y, d = project(P)
            cx, ry = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
            ok = np.flatnonzero((cx >= 0) & (cx < cols) & (ry >= 0) & (ry < rows))
            cell, d = ry[ok] * cols + cx[ok], d[ok].astype(np.float32)
            np.minimum.at(zb, cell, d)
            front = np.flatnonzero(d < zb[cell] + .05)   # only what the eye can see
            cell, idx = cell[front], ok[front]
            src = seen[idx]
            N, C, M, A = s.N[src], s.C[src], s.M[src], A[idx]
            key = np.clip(-.42 * (N[:, 0] * ct + N[:, 2] * st) + .55 * N[:, 1] + .72 * (N[:, 2] * ct - N[:, 0] * st), 0, 1)
            blink = np.clip((t - s.wake) * 5, 0, 1) * (.72 + .28 * np.sin(t * 3.1 + np.arange(len(s.wake)) * 2.4)) \
                * (1 + 2.2 * np.exp(-np.maximum(t - s.wake, 0) * 4))
            lamp = blink[s.near[src]]
            c = C * ((.30 + .95 * key) * hush)[:, None] + (np.where(M == 2, key ** 14 * .9, 0) * hush)[:, None]
            c += (s.spill[src] * lamp * .55)[:, None] * np.array([1., .66, .26]) * (.35 + C)
            c += warm * .10 * C * np.array([1.6, 1., .6])
            m = M == 6; c[m] = C[m] * (1.25 * lamp[m])[:, None]
            m = M == 5; c[m] = C[m] * (.55 + .65 * key[m])[:, None] * (1 + 1.2 * flash)
            hot = np.exp(-np.where(A < 0, 40, A) * np.where(M == 0, 3.6, 5.)) * np.where(M == 0, .55, .5) * (M < 5)
            c = c * (1 - hot[:, None]) + hot[:, None] * np.array([.80, .95, .92])
            n = np.bincount(cell, minlength=rows * cols)
            out = np.stack([np.bincount(cell, c[:, i], rows * cols) for i in range(3)], 1) / np.maximum(n, 1)[:, None]
            votes = np.bincount(cell * len(MATS) + M, np.where(M == 6, 4., 1.), rows * cols * len(MATS))
            mat = votes.reshape(-1, len(MATS)).argmax(1).reshape(rows, cols)
            out, hit = out.reshape(rows, cols, 3), (n > 0).reshape(rows, cols)
            leaf = mat == 0                    # deeper shadows between the branches
            out[leaf] *= np.clip((out[leaf].max(-1) / .26) ** .9, .22, 1.55)[:, None]
            L = out.max(-1) ** .75 * .92 + (s.grain - .5) * .34
            k = np.clip((L * s.rlen[mat]).astype(int), 0, s.rlen[mat] - 1)
            solid = np.array([.20, .30, .55, .55, .36, .45, .7])[mat]
            ink[hit], ch[hit] = (out * 1.55)[hit], s.ramp[mat, k][hit]
            paper[hit] = (out * solid[..., None])[hit]; night[hit] *= .2
            shine[hit] = (out * .6)[hit]
        zb = zb.reshape(rows, cols)
        shine += ring[..., None] * ground[..., None] * np.array([.25, .29, .42])

        # --- loose sparks: the comet, then the fireworks
        def sprinkle(p, g, colour, glyph):
            x, y, d = project(p)
            cx, ry = np.floor(x).astype(int), np.floor(y).astype(int)
            ok = (cx >= 0) & (cx < cols) & (ry >= 0) & (ry < rows) & (g > .03)
            ok[ok] &= d[ok] < zb[ry[ok], cx[ok]] + .4
            e = np.zeros((rows, cols)); np.maximum.at(e, (ry[ok], cx[ok]), g[ok])
            m = e > 0
            ink[m] = np.maximum(ink[m] * .3, e[m][:, None] * colour); shine[m] += (e[m] * .45)[:, None] * colour
            if glyph is None:
                ch[m] = s.snow[np.clip((e * 8 + 2 + s.grain).astype(int), 2, 10)][m]
            else:
                ch[ry[ok], cx[ok]] = glyph[ok]

        if t < z.GROW * BAR + .7:              # it always falls from the upper left
            p, g = z.comet(t, np.random.default_rng(3))
            sprinkle(np.stack([p[:, 0] * ct, p[:, 1] + .12, p[:, 0] * st], 1), np.clip(g * 1.5, 0, 1.5), np.array([1., .95, .90]), None)
        if lit:
            sx, sy, _ = project(z.TIP[None])
            X, Y = (s.gx + .5 - sx[0]) * CELL / s.unit, (s.gy + .5 - sy[0]) / s.unit
            far = np.hypot(X, Y)
            if lit < 2.7:
                p = z.TIP + s.spark * (1 - np.exp(-2.1 * lit)) / 2.1 * 1.35; p[:, 1] -= .16 * lit ** 2
                g = np.clip(1 - lit / s.sparkt, 0, 1) ** .7 * (.6 + .4 * np.sin(lit * 25 + s.sparkt * 40))
                sprinkle(p, g * 1.1, np.array([1., .74, .34]), s.sparkc)
                e = np.exp(-3.2 * lit) * 1.5   # rays drawn with / \ | -
                m = (np.abs((np.arctan2(Y, X) / TAU * 20 + .5) % 1 - .5) < .10) & (far > .26) & (far < .3 + .8 * min(lit * 3, 1)) & (zb > 1e8)
                if e > .05:
                    ink[m] = np.array([1., .82, .5]) * e
                    ch[m] = np.array(list("-/|\\"))[(np.arctan2(-Y, X) % np.pi / np.pi * 4 + .5).astype(int) % 4][m]
            g = .75 * flash * np.exp(-(far / .2) ** 1.3) + (.13 + .45 * flash) * np.exp(-far / .5)
            paper += (g[..., None] * np.array([1., .74, .42]) * .8).astype(np.float32)

        # --- snow falls in front of everything
        x, y, v, ph, c = s.flakes
        cx = (x + 1.6 * np.sin(t * .8 + ph) + v * .3 * t).astype(int) % cols
        ry = (y + v * t).astype(int) % rows
        ch[ry, cx] = c; ink[ry, cx] = np.array([.72, .78, 1.])

        paper = paper + night + blur(shine, 2) * .42 + blur(shine, 5) * .22

        # --- the wish
        if t > z.WISH * BAR:
            paper[rows - s.foot:] *= 1 - .6 * ease(T(z.WISH) / .5)
        for c, col, row, jump, glow in z.wish(t, np.random.default_rng(int(t * 15))):
            tone = np.clip(np.array([1., .80, .50]) * min(glow, 1.6), 0, 1)
            top = rows - s.foot + row * (3 if s.big else 1) - int(round(jump * s.unit * .22))
            if s.big:
                left = int(cols / 2 + col * 6 - 2.5)
                shape = big(c if c in FONT else chr(65 + ord(c) % 26))
            else:
                step = 2 if 2 * max(map(len, z.WORDS)) < cols else 1
                left, shape = int(cols / 2 + col * step), [[c]]
            for i, line in enumerate(shape):
                for j, g in enumerate(line):
                    if g and 0 <= top + i < rows and 0 <= left + j < cols:
                        ch[top + i, left + j], ink[top + i, left + j] = g, tone
                        paper[top + i, left + j] *= .35

        # --- fade in; fade out; and the stars come down as letters
        go = outro_start(z)
        dim = ease(t / .25) * (1 - ease((t - go - .1) / 1.3))
        ink *= dim; paper *= dim
        if t > go:
            s.outro(t, ch, ink, paper)
            bye = 1 - ease((t - length(z) + .7) / .6)
            ink *= bye; paper *= bye
        return ch, ink, paper

    def outro(s, t, ch, ink, paper):
        """The stars fall out of the sky and turn into the last two lines."""
        texts, inks = s.z.OUTRO, np.array([[1., .84, .55], [.62, .67, .86]])
        mid = s.rows // 2 - 1

        def put(x, y, c, tone):
            x, y = int(x), int(y)
            if 0 <= x < s.cols and 0 <= y < s.rows:
                ch[y, x], ink[y, x] = c, tone
                paper[y, x] += tone * .10

        where = lambda row, col: ((s.cols - len(texts[row])) // 2 + col, mid + row * 2)
        last = None
        for i, (sx, sy) in enumerate(s.home[:len(s.keys)]):
            at, row, col, c = s.keys[i]
            x1, y1 = where(row, col)
            if t >= at:
                put(x1, y1, c, inks[row] + (1 - inks[row]) * np.exp(-(t - at) * 7))
                last = (row, col) if last is None else max(last, (row, col))
                continue
            for ghost in range(4, -1, -1):     # a short tail behind every letter
                e = np.clip((t - ghost * .03 - s.leave[i]) / (at - s.leave[i]), 0, 1)
                if e > 0:
                    q = e * e * (3 - 2 * e)
                    curl = np.sin(np.pi * q) * s.curl[i]
                    put(sx + (x1 - sx) * q + curl, sy + (y1 - sy) * q + abs(curl) * .15, c if ghost == 0 else ".",
                        (np.array([.8, .86, 1.]) * (1 - q) + inks[row] * q) * (1 if ghost == 0 else .35 * (1 - ghost / 5)))
        if last and (t < s.keys[-1][0] or t % .7 < .4):
            put(*where(last[0], last[1] + 1), "\u2588", np.array([.92, .72, .36]))


# ------------------------------------------------------- letters -> terminal
class Screen:
    """Sends only the cells that changed since the last frame."""
    def __init__(self):
        self.old = None

    def draw(self, ch, ink, paper):
        rows, cols = ch.shape
        fg = (np.clip(ink, 0, 1) * 255 / 12 + .5).astype(np.int64) * 12     # few shades = less to send
        bg = (np.clip(paper, 0, 1) * 255 / 7 + .5).astype(np.int64) * 7
        fg, bg = np.minimum(fg, 255) @ [65536, 256, 1], np.minimum(bg, 255) @ [65536, 256, 1]
        ch = np.where(fg == bg, " ", ch)       # hidden letters are not sent at all
        fg[ch == " "] = 0
        now = (ch, fg, bg)
        out = ["\x1b[?2026h"]
        if self.old is None or self.old[0].shape != ch.shape:
            out.append("\x1b[0m\x1b[2J"); changed = np.ones((rows, cols), bool)
        else:
            changed = (ch != self.old[0]) | (fg != self.old[1]) | (bg != self.old[2])
        self.old = now
        lf = lb = None
        for y in np.flatnonzero(changed.any(1)):
            m, f, b, line = changed[y], fg[y], bg[y], "".join(ch[y])
            # a run is a stretch of changed cells with the same two colours
            cut = np.flatnonzero((m[1:] != m[:-1]) | (f[1:] != f[:-1]) | (b[1:] != b[:-1])) + 1
            starts = [0, *cut.tolist()]; ends = [*cut.tolist(), cols]
            at = -1
            for i, j in zip(starts, ends):
                if not m[i]:
                    continue
                if at != i:
                    out.append(f"\x1b[{y + 1};{i + 1}H")
                if f[i] != lf:
                    lf = int(f[i]); out.append(f"\x1b[38;2;{lf >> 16};{lf >> 8 & 255};{lf & 255}m")
                if b[i] != lb:
                    lb = int(b[i]); out.append(f"\x1b[48;2;{lb >> 16};{lb >> 8 & 255};{lb & 255}m")
                out.append(line[i:j]); at = j
        out.append("\x1b[?2026l")
        return "".join(out)


def prepare_console():
    """Old Windows consoles need to be told about colours and UTF-8."""
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        k.SetConsoleOutputCP(65001)
        k.GetStdHandle.restype = ctypes.c_void_p
        handle, mode = ctypes.c_void_p(k.GetStdHandle(-11)), ctypes.c_uint32()
        if k.GetConsoleMode(handle, ctypes.byref(mode)):
            k.SetConsoleMode(handle, mode.value | 4)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", newline="", write_through=False)


class Music:
    """Plays a wav with whatever the computer already has. No player = silence."""
    def __init__(self, path):
        self.path, self.proc = path, None

    def start(self):
        try:
            if os.name == "nt":
                import winsound
                winsound.PlaySound(self.path, winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
                return
            for cmd in (["afplay"], ["paplay"], ["aplay", "-q"], ["ffplay", "-nodisp", "-autoexit", "-v", "quiet"]):
                if shutil.which(cmd[0]):
                    self.proc = subprocess.Popen(cmd + [self.path], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return
        except (OSError, RuntimeError):
            pass

    def stop(self):
        if os.name == "nt":
            import winsound
            winsound.PlaySound(None, 0)
        elif self.proc:
            self.proc.terminate()


def play():
    ap = argparse.ArgumentParser(description="A Christmas tree made of letters, live in your terminal.")
    ap.add_argument("--mute", action="store_true", help="no music")
    ap.add_argument("--loop", action="store_true", help="play again and again, until Ctrl+C")
    o = ap.parse_args()
    import carol, christmas_tree as z
    prepare_console()
    size = lambda: (max(shutil.get_terminal_size((120, 40)).columns, 40), max(shutil.get_terminal_size((120, 40)).lines, 16))
    print("Waking up the forest...  (tip: a bigger window and a smaller font, Ctrl and -, show more detail)", flush=True)
    song = Music(os.path.join(tempfile.gettempdir(), "merry_christmas_carol.wav"))
    tune = threading.Thread(target=lambda: carol.write(song.path, z, length(z)))
    if not o.mute:
        tune.start()
    stage = Stage(z, *size())
    if not o.mute:
        tune.join()
    sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[?7l"); sys.stdout.flush()
    try:
        while True:
            screen = Screen()
            if not o.mute:
                song.start()
            begin = time.perf_counter()
            while (t := time.perf_counter() - begin) < length(z):
                if size() != (stage.cols, stage.rows):
                    stage.resize(*size())
                sys.stdout.write(screen.draw(*stage.frame(t))); sys.stdout.flush()
                time.sleep(max(0, begin + t + 1 / FPS - time.perf_counter()))
            if not o.loop:
                break
    except KeyboardInterrupt:
        pass
    finally:
        song.stop() if not o.mute else None
        sys.stdout.write("\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l"); sys.stdout.flush()
    print(" ".join(z.WORDS))
