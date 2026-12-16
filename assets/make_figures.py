"""Two figures of README.md, drawn like the charts: `python assets/make_figures.py`.

- `method.png`: the five parts of "How it works", and the map that came after the audit.
- `levels.png`: a frame of each of Grid9's six worlds, as a model gets it.

They need matplotlib, which the package does not: `pip install -e ".[figures]"`. And Arial, as on a Mac.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Polygon
from wmaudit.benchmarks.cleanjepa_grid9.grid9_env import Grid9Env

from etajepa.mazes import TRAINED, world

HERE = Path(__file__).parent
WIDTH, SCALE = 1200, 2  # In design pixels; the files have SCALE times as many.
INK, SOFT, PAPER = "#191919", "#666666", "#ffffff"
MODEL, MAP = "#257de0", "#00b894"  # The colours of the model and of its map in the charts.
BOX, PAD, GAP = (260, 108), 18, 42  # Width and height of a part, the space inside it, and between two parts.
SIDE = 132  # Of the frame.
FONTS = Path("/System/Library/Fonts/Supplemental")
TOP, MIDDLE, BOTTOM = 84, 262, 464  # Where the centres of the three rows of the method are.
# What each world is called in the charts, and what a frame does not say about it.
LEVELS = {
    "l0": ("L0 empty", ["Nothing but", "the agent."]),
    "l1": ("L1 maze", ["Two walls,", "a door in each."]),
    "l2": ("L2 distractors", ["A square drifts,", "the floor flickers."]),
    "l3": ("L3 pushing", ["The goal is a place", "for the block."]),
    "l4": ("L4 random slips", ["Half of all", "moves slip."]),
    "l5": ("L5 hidden wind", ["A gust may follow", "a move."]),
}

for file in ("Arial.ttf", "Arial Bold.ttf"):
    if (FONTS / file).exists():
        font_manager.fontManager.addfont(str(FONTS / file))
plt.rcParams["font.family"] = "Arial"


def page(height: int) -> None:
    """Start a figure that is WIDTH wide, on which y grows downwards."""
    global figure, axes, tall
    tall = height
    figure = plt.figure(figsize=(WIDTH / 100, height / 100), dpi=100 * SCALE, facecolor=PAPER)
    axes = figure.add_axes([0, 0, 1, 1])
    axes.set(xlim=(0, WIDTH), ylim=(height, 0))
    axes.axis("off")


def save(name: str) -> None:
    figure.savefig(HERE / name)
    plt.close(figure)
    print(HERE / name, WIDTH * SCALE, tall * SCALE)


def picture(frame: np.ndarray, x: float, y: float, side: float) -> None:
    """A frame with its centre at (x, y), each of its pixels a square."""
    axes.imshow(
        frame, extent=(x - side / 2, x + side / 2, y + side / 2, y - side / 2), interpolation="nearest", zorder=2
    )
    axes.set(xlim=(0, WIDTH), ylim=(tall, 0))  # Showing an image changes them.


def text(x, y, words, size, color=INK, bold=False, align="left", within=None):
    """Write some words. `within` is the room that they have: more is an error, not a line that runs out of its box."""
    weight = "bold" if bold else "normal"
    written = axes.text(
        x, y, words, fontsize=size * 0.72, color=color, fontweight=weight, ha=align, va="center_baseline"
    )
    wide = written.get_window_extent(figure.canvas.get_renderer()).width / SCALE
    if within is not None and wide > within:
        raise ValueError(f"{words!r} is {wide:.0f} wide, and has room for {within:.0f}")


def part(x, y, number, name, lines, color=MODEL):
    """A box around (x, y) with the number that the part has in the list, its name and what it does."""
    width, height = BOX
    left = x - width / 2
    box = FancyBboxPatch(
        (left, y - height / 2), width, height, boxstyle="round,pad=0,rounding_size=10", facecolor=PAPER,
        edgecolor=color, linewidth=2 * 0.72,
    )  # fmt: skip
    axes.add_patch(box)
    start = left + PAD
    if number:
        axes.add_patch(plt.Circle((start + 13, y - 26), 13, facecolor=color, linewidth=0))
        text(start + 13, y - 25, str(number), 19, PAPER, bold=True, align="center")
        start += 36
    text(start, y - 25, name, 24, bold=True, within=left + width - PAD - start)
    for i, line in enumerate(lines):
        text(left + PAD, y + 6 + 25 * i, line, 20, SOFT, within=width - 2 * PAD)


def arrow(start, end, color=INK, dashed=False):
    """A line from one point to another, along a row or a column, with a head at its end."""
    (x0, y0), (x1, y1) = start, end
    along = np.array([x1 - x0, y1 - y0]) / np.hypot(x1 - x0, y1 - y0)
    across, tip = along[::-1] * 5.5, np.array(end)
    base = tip - 11 * along
    style = (0, (4, 3)) if dashed else "solid"
    axes.plot([x0, base[0]], [y0, base[1]], color=color, linewidth=2 * 0.72, linestyle=style, solid_capstyle="butt")
    axes.add_patch(Polygon([tip, base + across, base - across], closed=True, facecolor=color, linewidth=0))


def method() -> None:
    """The parts of the method, and what goes from one to the other."""
    page(600)
    half_w, half_h = BOX[0] / 2, BOX[1] / 2
    frame = 30 + SIDE / 2
    encoder = frame + SIDE / 2 + GAP + half_w
    state = encoder + BOX[0] + GAP
    planner = state + BOX[0] + GAP
    predictor = (state + planner) / 2
    chart = 30 + half_w  # The map, under the frame.

    env = world("l1", TRAINED, 0)  # The frame, as the model gets it: the maze of L1.
    env.reset(state={"agent": np.array([4, 1])})
    picture(env.render(), frame, MIDDLE, SIDE)
    text(frame, MIDDLE - SIDE / 2 - 20, "Frame", 24, bold=True, align="center")
    text(frame, MIDDLE + SIDE / 2 + 22, "72x72 pixels", 20, SOFT, align="center")

    part(encoder, TOP, 2, "Inverse model", ["Which move was made?", "It trains the encoder."])
    part(encoder, MIDDLE, 1, "Encoder", ["16 detectors report", "where things are."])
    part(state, MIDDLE, 3, "Latent state", ["The 2 to 4 directions", "that tell states apart."])
    part(planner, MIDDLE, 5, "Planner", ["Reads arrival times off", "a graph of the states."])
    part(predictor, BOTTOM, 4, "Predictor", ["6 next states for a move,", "each with its chance."])
    part(chart, BOTTOM, None, "Map of the frame", ["What each patch shows,", "kept in its place."], MAP)

    text(state - half_w, TOP - 13, "It learns from frames and moves:", 22, bold=True)
    text(state - half_w, TOP + 15, "no rewards, no states, no decoder.", 22, SOFT)

    arrow((frame + SIDE / 2 + 6, MIDDLE), (encoder - half_w - 5, MIDDLE))
    arrow((encoder + half_w + 5, MIDDLE), (state - half_w - 5, MIDDLE))
    arrow((state + half_w + 5, MIDDLE), (planner - half_w - 5, MIDDLE))
    arrow((planner + half_w + 5, MIDDLE), (planner + half_w + GAP, MIDDLE))
    text(planner + half_w + GAP + 8, MIDDLE, "Move", 24, bold=True, within=WIDTH - 12 - (planner + half_w + GAP + 8))
    arrow((encoder, TOP + half_h + 5), (encoder, MIDDLE - half_h - 5), dashed=True)

    arrow((predictor - 62, MIDDLE + half_h + 5), (predictor - 62, BOTTOM - half_h - 5))
    arrow((predictor + 62, BOTTOM - half_h - 5), (predictor + 62, MIDDLE + half_h + 5))
    between = (MIDDLE + BOTTOM) / 2
    text(predictor - 76, between, "a state and a move", 20, SOFT, align="right")
    text(predictor + 76, between, "where it may lead", 20, SOFT)

    arrow((frame, MIDDLE + SIDE / 2 + 42), (frame, BOTTOM - half_h - 5), MAP)
    arrow((chart + half_w + 5, BOTTOM), (predictor - half_w - 5, BOTTOM), MAP)
    text((chart + predictor) / 2, BOTTOM - 17, "what is next to the agent", 20, SOFT, align="center")
    note = "The map came after the audit, for mazes that the model was not shown."
    text(chart - half_w, BOTTOM + half_h + 30, note, 20, SOFT)
    save("method.png")


def levels() -> None:
    """The first frame of an episode in each world, with the generator's seed 0."""
    side, gap = 170, 24
    page(side + 132)
    for i, (level, (name, lines)) in enumerate(LEVELS.items()):
        x = 30 + side / 2 + i * (side + gap)
        frame, _ = Grid9Env(level, 0).reset()
        picture(frame, x, 24 + side / 2, side)
        text(x, side + 50, name, 22, bold=True, align="center", within=side + gap - 8)
        for row, line in enumerate(lines):
            text(x, side + 78 + 24 * row, line, 19, SOFT, align="center", within=side + gap - 8)
    save("levels.png")


if __name__ == "__main__":
    method()
    levels()
