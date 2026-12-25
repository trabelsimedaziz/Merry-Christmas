"""The soundtrack, synthesised from sine waves: Carol of the Bells (M. Leontovych, 1916)."""
import wave
import numpy as np

SR = 44100
hz = lambda m: 440 * 2 ** ((m - 69) / 12)


def write(path, z, dur):
    rng = np.random.default_rng(5)
    B = z.BAR
    dry = np.zeros((int(dur * SR) + SR * 4, 2))
    wet = np.zeros_like(dry)

    def put(at, x, gain=1., pan=0., send=.35):
        i = int(at * SR)
        x = x[:max(len(dry) - i, 0)] * gain
        st = np.stack([x * np.sqrt((1 - pan) / 2), x * np.sqrt((1 + pan) / 2)], 1)
        dry[i:i + len(x)] += st; wet[i:i + len(x)] += st * send

    def tt(d): return np.arange(int(d * SR)) / SR

    def bell(m, d=1.6, bright=1.):
        t = tt(d); f = hz(m); x = 0
        for r, a, k in ((1, 1, 3), (2.0, .45 * bright, 5), (3.01, .22 * bright, 8), (5.4, .13 * bright, 14), (8.9, .05 * bright, 25)):
            if f * r < 16000: x = x + a * np.sin(2 * np.pi * f * r * t) * np.exp(-k * t)
        return x * np.minimum(t * 700, 1) * np.minimum((d - t) * 20, 1)

    def tube(m, d=3.):
        t = tt(d); f = hz(m)
        return sum(a * np.sin(2 * np.pi * f * r * t) * np.exp(-k * t) for r, a, k in
                   ((.5, .4, .9), (1, 1, 1.2), (1.19, .35, 1.8), (2, .6, 2), (2.74, .3, 3), (4.07, .15, 5))) * np.minimum(t * 300, 1)

    def choir(m, d):
        t = tt(d + .35); x = 0
        for cents in (-7, 0, 6):
            f = hz(m) * 2 ** (cents / 1200); vib = .25 * np.sin(2 * np.pi * 5.1 * t + cents)
            ph = 2 * np.pi * f * t + vib
            x = x + sum(np.sin(k * ph + cents) * np.exp(-((k * f - 620) / 620) ** 2) for k in range(1, 9)) + .5 * np.sin(ph)
        return x * np.minimum(t / .14, 1) * np.clip((d + .35 - t) / .35, 0, 1) / 3

    def boom(f=48, d=1.6):
        t = tt(d)
        return np.sin(2 * np.pi * (f * t + 5 * (1 - np.exp(-t * 18)))) * np.exp(-3 * t) + rng.normal(0, .2, len(t)) * np.exp(-28 * t)

    def jingle(d=.16):
        t = tt(d); x = np.diff(rng.normal(0, 1, len(t) + 1))
        return x * np.exp(-26 * t) + sum(np.sin(2 * np.pi * f * t) for f in (5230, 6480, 7710)) * np.exp(-30 * t) * .25

    beats = (0, 1 / 3, 1 / 2, 2 / 3)
    motif = (84, 83, 84, 81)                              # C B C A
    bass = (57, 55, 53, 52)                               # A G F E, stepping down
    chords = ((69, 72, 76), (67, 71, 76), (69, 72, 77), (68, 71, 76))

    # the falling star: a run down the scale
    run = [98, 96, 95, 93, 91, 89, 88, 86, 84, 83, 81, 79, 77, 76, 74, 72]
    for i, m in enumerate(run):
        put(.04 + (B - .08) * (i / len(run)) ** .92, bell(m, 1.1), .13, i / 8 - 1 if i < 16 else 0, .7)
    put(B * z.GROW, boom(), .75); put(B * z.GROW, tube(57), .22, 0, .6)

    for bar in range(z.GROW, z.END):
        if bar == z.HUSH:                                 # hush: the motif thins out
            for b, m in list(zip(beats, motif))[:2]: put(B * (bar + b), bell(m), .16, .1, .8)
            t = tt(B * .8)                                # breath in before the star
            sw = np.convolve(rng.normal(0, 1, len(t)), np.ones(6) / 6, "same") * (t / t[-1]) ** 3
            put(B * (bar + .2), sw, .16, 0, .5)
            continue
        full, i4 = bar >= z.STAR, bar % 4
        for b, m in zip(beats, motif):
            put(B * (bar + b), bell(m), .27 if full else .23, -.25)
            if bar >= 3: put(B * (bar + b), bell(m - 12, 1.2, .5), .12, .3)
            if full: put(B * (bar + b), bell(m + 12, 1., .7), .08, .45, .6)
        if bar >= z.GARLAND or full:
            put(B * bar, choir(bass[i4], B), .15, 0, .5)
        if bar >= z.BALLS:
            for j, m in enumerate(chords[i4]): put(B * bar, choir(m - (0 if full else 12), B), .085 if full else .07, (j - 1) * .6, .6)
        if bar >= z.GIFTS:
            for b in (0, 2 / 3): put(B * (bar + b), boom(55, .6), .32 if full else .22, 0, .2)
        if full:
            put(B * bar, tube(bass[i4] + 12), .17, -.4, .6)
            for k in range(6): put(B * (bar + k / 6), jingle(), .035 if k % 2 else .065, .35, .3)

    for k in range(8):                                    # presents: soft thumps
        put(z.note(z.GIFTS, k), boom(75, .35), .35, (k % 3 - 1) * .4, .15)
    put(B * z.STAR, boom(42, 2.4), .85); put(B * z.STAR, tube(69, 4), .3, 0, .8)
    for i, m in enumerate((81, 84, 88, 93, 96, 100, 105)): put(B * z.STAR + i * .045, bell(m, 2), .13, i / 4 - .8, .9)
    for i, c in enumerate("".join(z.WORDS)):                       # every letter of the wish
        if c != " ": put(B * (z.WISH + i / 9) + .34, bell(93 + (0, 3, 7, 12)[i % 4], .7), .045, i / 17 - .9, .7)
    # last chord, with a picardy third
    for i, m in enumerate((45, 57, 64, 69, 73, 76, 81, 88, 93)):
        put(B * z.END + i * .03, tube(m, 4) if m < 70 else bell(m, 3), .17, i / 5 - .8, .8)
    put(B * z.END, boom(45, 2), .55)

    # the outro: stars let go, and land as soft keystrokes
    from engine import landings, outro_start
    go = outro_start(z)
    for i in range(24): put(go + i * .04, bell(108 - (0, 3, 5, 8, 12)[i % 5] - 12 * (i // 12), .8), .04, np.sin(i * 2.1) * .8, .9)
    for at, row, col, c in landings(z):
        t = tt(.05); f = 1500 + 260 * ((col * 5 + row) % 4)
        put(at, (rng.normal(0, .5, len(t)) + np.sin(2 * np.pi * f * t)) * np.exp(-110 * t), .10, col / 40 - .4, .12)
    for b, m in zip((0, .5, .75, 1), motif): put(landings(z)[-1][0] + .25 + B * b, bell(m - 12, 2, .4), .10, 0, 1)

    n = int(2.4 * SR); t = np.arange(n) / SR              # a small stone church
    size = 2 ** int(np.ceil(np.log2(len(dry) + n)))
    for c in range(2):
        ir = np.convolve(rng.normal(0, 1, n), np.ones(4) / 4, "same") * np.exp(-2.6 * t); ir /= np.sqrt((ir ** 2).sum())
        dry[:, c] += .55 * np.fft.irfft(np.fft.rfft(wet[:, c], size) * np.fft.rfft(ir, size), size)[:len(dry)]
    x = dry[:int(dur * SR)]
    x = np.tanh(x / np.abs(x).max() * 1.7) * .84
    fade = int(1.0 * SR); x[-fade:] *= np.linspace(1, 0, fade)[:, None] ** 1.5
    with wave.open(path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((x * 32767).astype("<i2").tobytes())
    return path
