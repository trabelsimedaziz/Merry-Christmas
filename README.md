<div align="center">

# 🎄 Merry Christmas

**A Christmas tree made of letters, drawn by the very code you see on screen.**

<img src="media/tree.webp" width="480" alt="A star falls, a Christmas tree made of letters grows from the snow, gets its tinsel, ornaments, presents and star, and the words 'Aziz wishes you a Merry Christmas' appear">

[▶ Watch it with music](media/merry-christmas.mp4)

</div>

## What you are looking at

A star falls into the snow and a tree grows from it, one ring of branches for every note of the carol.
Tinsel climbs around it, ornaments pop on, and eight presents drop on eight notes. Then a hush, and the star wakes up.

- **It is really 3D.** The tree is a cloud of 977,130 points that makes one full turn during the film.
- **It is really letters.** Every frame, the points become a grid of characters: brighter spots get heavier letters.
- **The code on screen is real.** The panel shows [`christmas_tree.py`](christmas_tree.py), the script that builds the scene.
- **The music is code too.** *Carol of the Bells*, synthesised from sine waves and noise. No samples.
- **The ending.** The stars fall out of the sky and become the last two lines.

## Run it

You need Python 3. The first line below installs everything else, FFmpeg included.

```bash
pip install -r requirements.txt
python christmas_tree.py
```

This writes `christmas_tree.mp4` (1080×1920, 30 fps, 27 s). It takes a few minutes on 4 cores.

To preview single frames, give the times in seconds:

```bash
python christmas_tree.py --still 14 20
```

## Make it yours

Everything is at the top of [`christmas_tree.py`](christmas_tree.py):

| Change | What it does |
| --- | --- |
| `WORDS` | The wish under the tree, on two lines |
| `OUTRO` | The two lines at the end |
| `HANDLE` | Your @name in the corner (empty = hidden) |
| `GREEN`, `GOLD`, `RED`, ... | The colours |
| `GROW`, `GARLAND`, `BALLS`, ... | The bar of music where each part starts |

## Files

| File | Job |
| --- | --- |
| `christmas_tree.py` | The scene: comet, branches, tinsel, ornaments, presents, star, wish |
| `engine.py` | The renderer: points → letters → light → video |
| `carol.py` | The soundtrack |
