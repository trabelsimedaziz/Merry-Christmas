"""A Christmas tree made of letters. This file is also what you see on screen."""
import numpy as np
from engine import Letters, film, polar, sphere, turned, unit, TAU

HANDLE = ""            # your @name, shown under the tree (empty = hidden)
WORDS = "AZIZ WISHES YOU", "A MERRY CHRISTMAS"
OUTRO = "$ python christmas_tree.py", "# every light you will see is a letter"
BAR = 1.125            # seconds in one bar of the carol

# the score: at which bar does each thing happen?
GROW, GARLAND, BALLS, GIFTS, HUSH, STAR, WISH, END = 1, 5, 7, 9, 11, 12, 13, 18

Y0, Y1 = 0.24, 2.05    # where the branches start and stop
TIP = np.array([0, 2.19, 0])

GREEN = [0.05, 0.50, 0.17]
GOLD, RED = [1.00, 0.72, 0.22], [0.90, 0.06, 0.09]
BLUE, WHITE = [0.13, 0.27, 0.95], [0.86, 0.88, 1.00]
EMERALD, AMBER = [0.02, 0.55, 0.32], [1.00, 0.55, 0.08]


def note(bar, i):
    """The four notes of the carol: long, short, short, long."""
    return BAR * (bar + i // 4 + (0, 1 / 3, 1 / 2, 2 / 3)[i % 4])


def envelope(y):
    u = np.clip((y - Y0) / (Y1 - Y0), 0, 1)
    return 0.86 * (1 - u) ** 0.92 + 0.05


# ------------------------------------------------------------ a star falls
def comet(t, rng):
    """It crosses the sky, touches the snow, and the tree grows there."""
    land = GROW * BAR
    start = np.array([-2.7, 3.3, 0.0])
    late = rng.random(2600) ** 1.6 * 0.60  # the tail: same star, later
    k = (t - late + 0.55) / (land + 0.55)
    fly = start * (1 - np.clip(k, 0, 1)[:, None] ** 1.35)
    fly += rng.normal(0, 1, (2600, 3)) * (0.012 + 0.07 * late[:, None])
    alive = (k > 0) & (k < 1)
    return fly, np.exp(-late * 4.6) * alive


# ------------------------------------------ the tree grows, note by note
def grow(q, rng):
    tips, hooks = [], []
    for i in range(16):
        u = i / 15
        y = Y0 + (Y1 - Y0) * u ** 0.94
        born = note(GROW, i)  # one whorl of branches for every note
        many = round(14 - 8 * u)
        for b in range(many):
            a = TAU * (b + 0.35 * rng.random()) / many + i * 0.83
            size = envelope(y) * (1 if i % 2 == 0 else 0.82)
            size *= rng.uniform(0.93, 1.06)
            branch(q, rng, y, a, size, born)
            for s, w in (0.97, 0), (0.66, 1), (0.66, -1), (0.36, 1):
                tips.append(bend(s, w * 0.8, y, a, size))
            hooks.append(bend(0.95, 0, y, a, size))
    # a dark heart, so nothing shows through the branches
    y = rng.uniform(0.05, Y1, 40000)
    a = rng.random(40000) * TAU
    born = GROW * BAR + np.clip((y - Y0) / (Y1 - Y0), 0, 1) * 4 * BAR
    p = polar(a, 0.45 * envelope(y), y)
    q.add(p, polar(a, 1, 0), [0.01, 0.05, 0.04], "needle", born, "show")
    return np.array(tips), np.array(hooks)


def bend(s, v, y, a, size):
    """A point on a branch: s runs along it, v runs across it."""
    fan = 0.30 * size * np.sin(np.pi * np.clip(s, 0, 1) ** 0.8 * 0.86)
    lift = 0.09 * s - 0.20 * size * s ** 2 - 0.05 * np.abs(v) * s
    side = v * (fan + 0.02)
    return polar(a, s * size, y + lift) + polar(a + TAU / 4, side, 0)


def branch(q, rng, y, a, size, born):
    n = int(1200 + 3600 * size)
    s = rng.random(n) ** 0.6
    v = rng.uniform(-1, 1, n)
    thick = rng.normal(0, 1, n)
    p = bend(s, v, y, a, size)
    p[:, 1] += 0.012 * thick
    normal = polar(a, 0.55, 0.65) + rng.normal(0, 0.30, (n, 3))
    normal[:, 1] += 0.5 * thick
    fresh = 0.35 * s**2 + 0.65 * np.abs(v) * s  # new needles are lighter
    shade = (0.05 + 0.95 * s**2.2) * np.where(thick > -0.3, 1, 0.3)
    colour = np.array(GREEN) * shade[:, None]
    colour += fresh[:, None] * [0.10, 0.26, 0.08]
    home = polar(a, 0.03, y - 0.05)
    q.add(p, unit(normal), colour, "needle", born + 0.16 * s, "sprout", home)


# ------------------------------------------------ gold tinsel climbs around
def garland(q, rng):
    n = 70000
    k = np.sort(rng.random(n))
    y = Y0 + 0.06 + (Y1 - Y0 - 0.16) * k**0.92
    a = TAU * 4.6 * k + 0.6
    swag = 0.055 * np.abs(np.sin(a * 2.5)) * (1 - 0.6 * k)
    line = polar(a, envelope(y) * 0.93 + 0.04, y - 0.04 * envelope(y) - swag)
    fluff = rng.normal(0, 1, (n, 3)) * (0.013 - 0.004 * k[:, None])
    born = BAR * (GARLAND + 2 * k)
    q.add(line + fluff, unit(fluff + polar(a, 0.012, 0.004)),
          [1.0, 0.70, 0.24], "tinsel", born, "show")


# --------------------------------------------------- glass balls, on the notes
def baubles(q, rng, hooks):
    ball = sphere(1500)
    spots = hooks[hooks[:, 1] < 1.75]
    spots = spots[np.argsort(spots[:, 1])][::2]
    paint = RED, AMBER, BLUE, RED, WHITE, RED, BLUE
    for k, c in enumerate(spots):
        r = 0.060 - 0.014 * c[1]
        c = c - [0, r, 0] + polar(np.arctan2(c[2], c[0]), 0.03, 0)
        born = note(BALLS, k * 8 // len(spots)) + 0.05 * rng.random()
        q.add(c + ball * r, ball, paint[k % 7], "ball", born, "pop", c)


# ------------------------------------------------- eight presents, eight notes
def presents(q, rng):
    boxes = [  # angle, distance, width, height, depth, turn, paper, ribbon
        (0.20, 1.00, 0.34, 0.30, 0.34, 0.3, RED, AMBER),
        (2.55, 1.02, 0.34, 0.40, 0.30, 0.9, WHITE, RED),
        (4.75, 1.00, 0.44, 0.30, 0.32, 0.1, BLUE, WHITE),
        (1.35, 1.04, 0.32, 0.25, 0.40, 0.5, AMBER, RED),
        (3.42, 1.05, 0.33, 0.36, 0.33, 0.2, RED, WHITE),
        (5.60, 1.02, 0.32, 0.38, 0.32, 1.1, EMERALD, RED),
        (0.80, 1.06, 0.27, 0.22, 0.27, 0.8, BLUE, AMBER),
        (4.10, 1.06, 0.30, 0.26, 0.30, 0.6, RED, AMBER),
    ]
    for k, (a, far, w, h, d, turn, paper, tie) in enumerate(boxes):
        born, home = note(GIFTS, k), polar(a, far, 0)
        size = np.array([w, h, d]) / 2
        for axis in range(3):
            for side in (-1, 1):
                n = int(42000 * np.delete(size, axis).prod() * 4)
                p = rng.uniform(-1, 1, (n, 3))
                p[:, axis] = side
                lid = p[:, 1] > 0.52
                flat = [0, 2] if axis == 1 else [2 - axis]
                band = np.abs(p[:, flat] * size[flat]).min(1) < 0.032
                edge = np.abs(p[:, 1] - 0.46) < 0.07  # shadow of the lid
                p = p * size * np.where(lid, 1.06, 1)[:, None] + [0, h / 2, 0]
                colour = np.where(band[:, None], tie, paper)
                colour = colour * np.where(edge & ~band, 0.4, 1)[:, None]
                q.add(turned(p, turn) + home,
                      turned(np.eye(3)[[axis]] * side, turn), colour,
                      np.where(band, "ribbon", "wrap"), born, "drop", home)
        for loop in (-1, 1):  # the bow
            b = sphere(900) * [0.080, 0.042, 0.036]
            b[:, 1] += 0.35 * np.abs(b[:, 0])
            b = turned(b + [loop * 0.07, h + 0.045, 0], turn + 0.5) + home
            q.add(b, turned(sphere(900), turn), tie, "ribbon", born, "drop", home)


# --------------------------------- hush... the star wakes, the tree lights up
def star(q, rng):
    a = np.arange(11) * TAU / 10 + TAU / 4
    r = np.where(np.arange(11) % 2 == 0, 0.27, 0.115)
    rim = np.stack([r * np.cos(a), r * np.sin(a), 0 * a], 1)
    for i in range(10):
        for side in (-1, 1):
            tri = np.array([rim[i], rim[i + 1], [0, 0, 0.075 * side]])
            face = unit(np.cross(tri[1] - tri[0], tri[2] - tri[0])) * side
            p = rng.dirichlet([1, 1, 1], 2200) @ tri + TIP
            q.add(p, face, GOLD, "star", STAR * BAR, "pop", TIP)


def lights(q, rng, tips):
    """Fairy lights: they wake up from the star down to the snow."""
    where = tips[rng.permutation(len(tips))[:240]]
    where = where + rng.normal(0, 0.012, (240, 3)) + [0, 0.02, 0]
    wake = BAR * (STAR + 0.05 + 0.85 * (TIP[1] - where[:, 1]) / TIP[1])
    for i, c in enumerate(where):
        q.add(c + sphere(90) * 0.017, sphere(90), [1.0, 0.86, 0.52],
              "light", wake[i], "pop", c)
    return where, wake


# ---------------------------------------------------------- and a wish, in light
def wish(t, rng):
    """Each letter searches the alphabet, then finds itself."""
    out = []
    for i, letter in enumerate("".join(WORDS)):
        age = t - BAR * (WISH + i / 9)
        row = int(i >= len(WORDS[0]))
        col = i - row * len(WORDS[0]) - (len(WORDS[row]) - 1) / 2
        if age < 0 or letter == " ":
            continue
        shown = letter if age > 0.34 else chr(rng.integers(33, 127))
        jump = 0.35 * np.exp(-5 * age) * np.abs(np.sin(11 * age))
        glow = 1 + 1.6 * np.exp(-6 * max(age - 0.34, 0))
        out.append((shown, col, row, jump, glow))
    return out


def build(seed=24):
    rng = np.random.default_rng(seed)
    q = Letters()
    tips, hooks = grow(q, rng)
    garland(q, rng)
    baubles(q, rng, hooks)
    presents(q, rng)
    star(q, rng)
    bulbs = lights(q, rng, tips)
    return q, bulbs


if __name__ == "__main__":
    film("christmas_tree.mp4")
