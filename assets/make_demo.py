"""The animation in README.md: `python assets/make_demo.py` (half a minute).

One task in a maze that the models of `maps.py` were never shown, played by the model without a map and by the one
with a map: the first task of that list that leads through a door. Both play the whole list, as `python -m
etajepa.maps` does, so the task goes as it went there, and this checks that they solve as many tasks as
`results/maps.json` says. It needs Pillow, which the package does not: `pip install -e ".[figures]"`. And Arial, as
on a Mac.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from wmaudit.benchmarks.cleanjepa_grid9.grid9_env import ACTION_VECS, GRID_SIZE

from etajepa.evaluate import RESULTS
from etajepa.maps import GIVEN, MAPPED, PLAIN, kept
from etajepa.mazes import BUDGET, PLAYED, Tasks, images, lists
from etajepa.policy import Agent, Run
from etajepa.train import load

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "maze.gif"
SCALE = 2  # Pixels of the file for each pixel of the layout below.
INK, SOFT, PAPER, TRAIL = "#191919", "#666666", "#ffffff", "#8fb9f2"
PANEL, LEFT, GAP, TOP = 324, 40, 32, 118  # The side of a maze, and where the first one is.
WIDTH, HEIGHT = 2 * LEFT + 2 * PANEL + GAP, TOP + PANEL + 92
# Who plays: the colour that they have in the chart of the mazes, their model, and their name in the results.
PLAYERS = {"Without a map": ("#257de0", GIVEN, PLAIN), "With a map": ("#00b894", kept(0), MAPPED)}
FONTS = "/System/Library/Fonts/Supplemental/"


def font(size: float, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONTS + ("Arial Bold.ttf" if bold else "Arial.ttf"), round(size * SCALE))


def watch(agent: Agent, tasks: Tasks, task: int, seed: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Play the tasks like `mazes.play`, and keep what one of them shows: its (moves + 1, 72, 72, 3) frames and the
    (moves + 1, 2) cells of the agent. And (B,) bool, the tasks that were solved."""
    run = Run(agent, tasks.goal_frames, np.random.default_rng(seed))
    solved, env = np.zeros(len(tasks.worlds), bool), tasks.worlds[task]
    frames, cells = [env.render()], [env.agent.copy()]
    for left in range(BUDGET, 0, -1):
        active = ~solved
        moves = run.act(images(np.stack([world.render() for world in tasks.worlds])), active, left)
        for other in np.flatnonzero(active):
            world = tasks.worlds[other]
            world.step(int((ACTION_VECS == moves[other]).all(1).argmax()))
            solved[other] = (world.agent == tasks.goals[other]).all()
        if active[task]:
            frames.append(env.render()), cells.append(env.agent.copy())
    return np.stack(frames), np.stack(cells), solved


def panel(frame: np.ndarray, cells: np.ndarray, goal: np.ndarray) -> Image.Image:
    """A frame as the models get it, enlarged, with the cells that the agent has left and a ring around the goal,
    which the frame does not show."""
    side, cell = PANEL * SCALE, PANEL * SCALE / GRID_SIZE
    picture = Image.fromarray(frame).resize((side, side), Image.NEAREST)
    pen = ImageDraw.Draw(picture)

    def circle(where: np.ndarray, radius: float, **style) -> None:
        y, x = (where + 0.5) * cell
        pen.ellipse([x - radius * cell, y - radius * cell, x + radius * cell, y + radius * cell], **style)

    for before in cells[:-1]:
        if (before != cells[-1]).any():
            circle(before, 0.11, fill=TRAIL)
    circle(goal, 0.36, outline=INK, width=2 * SCALE)
    return picture


def picture(step: int, runs: dict, goal: np.ndarray, where: str) -> Image.Image:
    """The two mazes after `step` moves, each under the name of its player and over what the player has done."""
    page = Image.new("RGB", (WIDTH * SCALE, HEIGHT * SCALE), PAPER)
    pen = ImageDraw.Draw(page)

    def text(x: float, y: float, words: str, size: float, color: str = INK, bold: bool = False) -> None:
        pen.text((x * SCALE, y * SCALE), words, font=font(size, bold), fill=color, anchor="ls")

    text(LEFT, 42, "The same task, in a maze that neither model was shown", 22, bold=True)
    text(LEFT, 68, f"{where} Reach the ring within {BUDGET} moves.", 15, SOFT)
    for i, (name, (color, _, _)) in enumerate(PLAYERS.items()):
        frames, cells, solved = runs[name]
        x, at = LEFT + i * (PANEL + GAP), min(step, len(frames) - 1)
        pen.rectangle([x * SCALE, 92 * SCALE, (x + 14) * SCALE, 106 * SCALE], fill=color)
        text(x + 22, 105, name, 16, bold=True)
        page.paste(panel(frames[at], cells[: at + 1], goal), (x * SCALE, TOP * SCALE))
        bumps = int((cells[1 : at + 1] == cells[:at]).all(1).sum())
        into = f"{bumps} into a wall" if bumps else "none into a wall"
        if at < len(frames) - 1:
            words = f"Move {at} of {BUDGET}, {into}"
        elif solved:
            words = f"Solved in {at} moves, {into}"
        else:
            words = f"Not solved: {at} moves, {into}"
        text(x, TOP + PANEL + 26, words, 15)
    legend = (
        "Blue: the agent. Dots: where it has been. Ring: the goal, which the models are shown as a frame of its own."
    )
    text(LEFT, HEIGHT - 22, legend, 13, SOFT)
    return page


def main() -> None:
    drawn = lists(False, 200)[PLAYED[1]]
    tasks = drawn()
    task = int(np.flatnonzero(tasks.through & tasks.solvable)[0])
    goal, walls = tasks.goals[task], tasks.worlds[task].walls
    doors = [int(np.flatnonzero(~walls[:, column])[0]) for column in np.flatnonzero(walls.any(0))]
    where = f"Its doors are in rows {doors[0]} and {doors[1]}."
    recorded = json.loads((RESULTS / "maps.json").read_text())["played"]["tasks"][PLAYED[1]]
    runs = {}
    for name, (_, path, player) in PLAYERS.items():
        frames, cells, solved = watch(Agent(load(path)), drawn(), task)
        if int(solved[tasks.through].sum()) != recorded[player]["through a door"]["solved"]:
            raise ValueError(f"{path} does not play these tasks as {RESULTS / 'maps.json'} says")
        runs[name] = frames, cells, bool(solved[task])
    longest = max(len(frames) for frames, _, _ in runs.values())
    pages = [picture(step, runs, goal, where) for step in range(longest)]
    palette = pages[-1].quantize(64, dither=Image.Dither.NONE)
    pages = [page.quantize(palette=palette, dither=Image.Dither.NONE) for page in pages]
    times = [900, *[260] * (len(pages) - 2), 3200]
    pages[0].save(OUT, save_all=True, append_images=pages[1:], duration=times, loop=0, optimize=False)
    for name, (frames, _, solved) in runs.items():
        print(name, "solved" if solved else "not solved", len(frames) - 1, "moves")
    print(OUT, OUT.stat().st_size, "bytes", f"{WIDTH * SCALE}x{HEIGHT * SCALE}", "task", task, where)


if __name__ == "__main__":
    main()
