"""The two bar charts of README.md: `python assets/make_charts.py`.

- `grid9-memory.png`: the model and a table of its training frames on Grid9's ten benchmarks, from the counts in
  `results/parts`.
- `mazes.png`: the model trained on 60 mazes, the same model with a map in its three training runs, and a table of
  those training frames, on the tasks that lead through a door, from `results/maps.json`.

They need matplotlib, which the package does not: `pip install -e ".[figures]"`. And Arial, as on a Mac.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import PathPatch
from matplotlib.path import Path as Outline

HERE = Path(__file__).parent
RESULTS = HERE.parent / "results"
WIDTH, SCALE = 1200, 2  # In design pixels; the files have SCALE times as many.
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
MODEL, TABLE, MAPPED = "#257de0", "#f47230", "#00b894"  # The same in both charts.
LEFT, ZERO, FULL = 60, 452, 1078  # Where the text starts, and where 0% and 100% are.
BAR, THIN, GAP = 20, 16, 2  # How thick a bar is, how thick one of several of a kind, and what is between two bars.
FONTS = Path("/System/Library/Fonts/Supplemental")


def position(share: float) -> float:
    return ZERO + share * (FULL - ZERO)


class Chart:
    """A page that is WIDTH wide, on which y grows downwards."""

    def __init__(self, height: int):
        for file in ("Arial.ttf", "Arial Bold.ttf"):
            if (FONTS / file).exists():
                font_manager.fontManager.addfont(str(FONTS / file))
        plt.rcParams["font.family"] = "Arial"
        self.height = height
        self.figure = plt.figure(figsize=(WIDTH / 100, height / 100), dpi=100 * SCALE, facecolor="white")
        self.axes = self.figure.add_axes([0, 0, 1, 1])
        self.axes.set(xlim=(0, WIDTH), ylim=(height, 0))
        self.axes.axis("off")

    def text(self, x, y, words, size, color=INK, bold=False, align="left", end=None) -> None:
        """Write some words. They have to stop before `end`: by default the right margin for words that start at the
        left one, and the edge of the page for the others."""
        weight, size = "bold" if bold else "normal", size * 0.72
        written = self.axes.text(
            x, y, words, fontsize=size, color=color, fontweight=weight, ha=align, va="center_baseline"
        )
        wide = written.get_window_extent(self.figure.canvas.get_renderer()).width / SCALE
        end = end or (WIDTH - LEFT if x == LEFT else WIDTH - 8)
        if align == "left" and x + wide > end:
            raise ValueError(f"{words!r} is {wide:.0f} wide, and has room for {end - x:.0f}")

    def bar(self, y: float, share: float, color: str, thick: float = BAR) -> None:
        """A bar from 0 to `share`, with rounded corners at its end."""
        if share == 0:
            return
        end, r = position(share), min(4, position(share) - ZERO)
        points = [
            (ZERO, y),
            (end - r, y),
            (end, y),
            (end, y + r),
            (end, y + thick - r),
            (end, y + thick),
            (end - r, y + thick),
        ]
        points += [(ZERO, y + thick), (ZERO, y)]
        move, line, curve = Outline.MOVETO, Outline.LINETO, Outline.CURVE3
        codes = [move, line, curve, curve, line, curve, curve, line, Outline.CLOSEPOLY]
        self.axes.add_patch(PathPatch(Outline(points, codes), facecolor=color, linewidth=0))

    def tick(self, x: float, top: float, bottom: float) -> None:
        self.axes.plot([x, x], [top, bottom], color=INK, linewidth=3 * 0.72, solid_capstyle="butt")

    def head(self, title: tuple[str, str], subtitle: str, series: list[tuple[str, str]], best: float) -> None:
        """The title, what was measured, and what the colours and the tick stand for. The tick's words start at
        `best`."""
        for y, words in zip((70, 126), title):
            self.text(LEFT, y, words, 46, bold=True)
        self.text(LEFT, 184, subtitle, 27, SOFT)
        for i, (color, words) in enumerate(series):
            self.axes.add_patch(plt.Rectangle((LEFT, 240 + 42 * i - 11), 22, 22, facecolor=color, linewidth=0))
            self.text(LEFT + 34, 240 + 42 * i, words, 27)
        self.tick(best - 18, 226, 254)
        self.text(best, 240, "Best possible score", 27)

    def row(self, y: float, label: str, shares: list[tuple], best: float, digits: int | None) -> None:
        """The bars of one row, and a tick at the best possible score.

        A share may be several of a kind, such as the training runs of one model: each gets a thinner bar. With
        `digits`, each bar has its number: beside the bar, or beside the tick where the bar ends just before it.
        Several of a kind that come to the same number share it.
        """

        def number(top: float, tall: float, share: float, size: int) -> None:
            start = position(share) if best - share > 0.1 else position(best)
            self.text(start + 10, top + tall / 2 + 1, f"{100 * share:.{digits}f}%".replace(".0%", "%"), size)

        top = y
        for share, color in shares:
            several = list(share) if isinstance(share, (list, tuple)) else [share]
            thick = BAR if len(several) == 1 else THIN
            tall = len(several) * (thick + GAP) - GAP
            alike = len({f"{100 * one:.{digits or 0}f}" for one in several}) == 1
            for i, one in enumerate(several):
                self.bar(top + i * (thick + GAP), one, color, thick)
                if digits is not None and not alike:
                    number(top + i * (thick + GAP), thick, one, 19)
            if digits is not None and alike:
                number(top, tall, several[0], 24)
            top += tall + GAP
        self.text(LEFT, (y + top - GAP) / 2, label, 28, end=ZERO - 8)
        self.tick(position(best), y - 5, top - GAP + 5)

    def groups(self, first: float, groups: dict[str, list], pitch: int, digits: list[int | None]) -> None:
        """Groups of rows under a title each, from `first` down, over grid lines and the axis. A row is what `row`
        takes, without its place, and `pitch` is from the top of one row to that of the next."""
        tops, y = [], first
        for rows in groups.values():
            tops.append(y)
            y += 50 + pitch * len(rows) + 30
        bottom = y - 30 + 4
        ends = [top - 34 for top in tops[1:]] + [bottom]
        for share in (0, 0.25, 0.5, 0.75, 1):
            for top, end in zip(tops, ends):
                self.axes.plot([position(share)] * 2, [top + 28, end], color=GRID, linewidth=0.72, zorder=0)
            self.text(position(share), bottom + 24, f"{100 * share:.0f}%", 24, SOFT, align="center")
        for top, (title, rows), numbers in zip(tops, groups.items(), digits):
            self.text(LEFT, top, title, 28, bold=True)
            for i, (label, shares, best) in enumerate(rows):
                self.row(top + 42 + pitch * i, label, shares, best, numbers)

    def save(self, name: str, footer: str) -> None:
        self.text(LEFT, self.height - 42, footer, 23, SOFT)
        self.figure.savefig(HERE / name)
        plt.close(self.figure)
        print(HERE / name)


def grid9() -> None:
    """The model against the table of its training frames, on the ten benchmarks of the audit."""
    keeps_up = {
        "grid9-l0": "L0 empty",
        "grid9-l1": "L1 maze",
        "grid9-l4": "L4 random slips",
        "grid9-l5": "L5 hidden wind",
        "grid9-l0-far": "L0 empty, far goals",
        "grid9-l1-far": "L1 maze, far goals",
        "grid9-l4-far": "L4 random slips, far goals",
    }
    falls_short = {"grid9-l3": "L3 pushing", "grid9-l2": "L2 distractors", "grid9-l2-far": "L2 distractors, far goals"}

    def row(name: str, label: str) -> tuple:
        part = json.loads((RESULTS / "parts" / f"{name}.json").read_text())
        total, solved = part["audit"]["tasks"] * part["audit"]["runs"], part["audit"]["solved"]
        model, table, best = (n / total for n in (solved["ETA-JEPA"], part["table"]["solved"], solved["best possible"]))
        return label, [(model, MODEL), (table, TABLE)], best

    chart = Chart(1250)
    chart.head(
        ("A lookup table matches ETA-JEPA", "on 7 of 10 benchmarks"),
        "Tasks solved on Grid9, CleanJepa's 9x9 grid worlds. 1,000 tasks per benchmark.",
        [
            (MODEL, "ETA-JEPA, a learned world model"),
            (TABLE, "A table of its training frames, with the same planner but no learning"),
        ],
        598,
    )
    groups = {
        "The table keeps up": [row(name, label) for name, label in keeps_up.items()],
        "The table falls short": [row(name, label) for name, label in falls_short.items()],
    }
    chart.groups(342, groups, 64, [None, 1])
    chart.save("grid9-memory.png", "L4's slips move its scores by about a point. Data: github.com/plouis01/ETA-JEPA")


def mazes() -> None:
    """The model of 60 mazes, the same model with a map in each of its three training runs, and the table of its
    training frames, on the tasks that lead through a door. The model without a map is that of the first run."""
    plain, mapped, table = "the model without a map", "the model with a map", "the table"
    series = [
        (MODEL, "ETA-JEPA, trained on 60 mazes"),
        (MAPPED, "The same with a map of the frame, in three training runs"),
        (TABLE, "A table of its training frames, with the same planner but no learning"),
    ]
    places = {
        "Mazes like those of the training: the same walls, doors in other rows": {
            "mazes that it was shown": "60 mazes shown in training",
            "mazes that it was not shown": "21 mazes never shown",
        },
        "Mazes of other shapes, never shown": {
            "walls in columns 2 and 6": "Walls in columns 2 and 6",
            "walls in rows 3 and 5": "Walls in rows 3 and 5",
            "one wall, in column 4": "One wall, in column 4",
        },
    }
    results = json.loads((RESULTS / "maps.json").read_text())
    first = results["played"]["tasks"]
    runs = [first, *(run["tasks"] for run in results["other seeds"].values())]
    if [results["played"]["training seed"], *map(int, results["other seeds"])] != [0, 1, 2]:
        raise ValueError(f"the chart is for training seeds 0, 1 and 2, which {RESULTS / 'maps.json'} does not have")
    sizes = []

    def row(where: str, label: str) -> tuple:
        door = first[where][plain]["through a door"]
        sizes.append(door["tasks"])
        shares = [
            (door["solved"] / door["tasks"], MODEL),
            ([run[where][mapped]["through a door"]["solved"] / door["tasks"] for run in runs], MAPPED),
            (first[where][table]["through a door"]["solved"] / door["tasks"], TABLE),
        ]
        return label, shares, door["can be solved"] / door["tasks"]

    groups = {title: [row(where, label) for where, label in rows.items()] for title, rows in places.items()}
    pitch = 2 * BAR + 3 * THIN + 4 * GAP + 28
    chart = Chart(426 + sum(50 + pitch * len(rows) + 30 for rows in groups.values()) + 110)
    chart.head(
        ("With a map, ETA-JEPA finds doors that moved,", "and solves mazes of other shapes only in part"),
        f"Tasks solved of those that lead through a door, {min(sizes)} to {max(sizes)} per row. 9x9 mazes.",
        series,
        658,
    )
    chart.groups(426, groups, pitch, [0, 0])
    chart.save(
        "mazes.png",
        "Green: training seeds 0, 1 and 2, from the top. Blue: seed 0. Counts: github.com/plouis01/ETA-JEPA",
    )


if __name__ == "__main__":
    grid9()
    mazes()
