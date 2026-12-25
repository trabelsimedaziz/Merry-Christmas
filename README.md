<div align="center">

# 🎄 Merry Christmas

**A Christmas tree made of letters, growing live in your terminal.**

<img src="media/tree.webp" width="840" alt="In a terminal, a star falls, a Christmas tree made of letters grows from the snow, gets its tinsel, ornaments, presents and star, and the words 'Aziz wishes you a Merry Christmas' appear">

</div>

## Run it

You need Python 3.

```bash
pip install -r requirements.txt
python christmas_tree.py
```

The animation plays right there in the terminal, with music. Press `Ctrl+C` to stop.

**For the best view:** make the window full screen, then make the text smaller (`Ctrl` and `-`). More letters means more detail.
On Windows, use Windows Terminal.

| Option | What it does |
| --- | --- |
| `--loop` | Plays again and again |
| `--mute` | No music |

## What you are looking at

A star falls into the snow and a tree grows from it, one ring of branches for every note of the carol.
Tinsel climbs around it, ornaments pop on, and eight presents drop on eight notes. Then a hush, and the star wakes up.
At the end, the stars fall out of the sky and become the last two lines.

- **It is not a video.** Every frame is calculated while you watch.
- **It is really 3D.** The tree is a cloud of points that makes one full turn. Brighter spots get heavier letters.
- **The music is code too.** *Carol of the Bells*, synthesised from sine waves and noise.

## Make it yours

Everything is at the top of [`christmas_tree.py`](christmas_tree.py):

| Change | What it does |
| --- | --- |
| `WORDS` | The wish under the tree, on two lines |
| `OUTRO` | The two lines at the end |
| `GREEN`, `GOLD`, `RED`, ... | The colours |
| `GROW`, `GARLAND`, `BALLS`, ... | The bar of music where each part starts |

## Files

| File | Job |
| --- | --- |
| `christmas_tree.py` | The scene: comet, branches, tinsel, ornaments, presents, star, wish |
| `engine.py` | The live renderer: points → letters → terminal |
| `carol.py` | The soundtrack |
