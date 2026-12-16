"""What the models know about walls: `python -m etajepa.mazes`, and with `--train` its last part (three minutes).

The maze of L1 and L2 has a wall in column 3 with a door in row 1, and a wall in column 5 with a door in row 7. The
mazes here have the same two walls, with their doors in other rows.

- The audited models of L1 and L2 play in the maze that they were trained in, and with one or both doors moved.
- The encoder is shown mazes that differ in their doors, with the agent in the same cells. A detector scores each
  patch without knowing where it is, and reports the mean position of the patches that it marks. All wall patches look
  alike, so of the walls only their mean position gets through: mazes whose door rows have the same sum give the same
  latent states, whatever the weights.
- With `--train`, the method is trained, unchanged, on episodes that each have a maze of their own, with 60 of the 81
  pairs of doors. It then plays in those mazes and in the other 21.

`maps.py` gives that model a map of the frame, and plays the same tasks. It has files of its own, and writes none of
the files that this writes.

Everything runs on CleanJepa's `Grid9Env`, in wmaudit's copy, with other walls. A task is a start and a goal among the
free cells of its maze, with Grid9's budget of 25 moves. Like `diagnose.py`, this knows where the agent is, to draw the
tasks and to tell when one is solved. The agent sees frames only.
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import torch
from wmaudit.benchmarks.cleanjepa_grid9.grid9_env import ACTION_DELTAS, ACTION_VECS, GRID_SIZE, Grid9Env
from wmaudit.benchmarks.grid9 import EPISODES, FRAMES
from wmaudit.report import table

from etajepa.evaluate import RESULTS
from etajepa.model import Encoder, cut
from etajepa.policy import Agent, Run
from etajepa.table import Table
from etajepa.train import RUNS, learn, load, measure, parse, pick_device, refine, save

COLUMNS = (3, 5)  # Of the two walls.
TRAINED = (1, 7)  # The rows of their doors in L1 and L2.
MOVED = {"as trained": TRAINED, "one door moved by two cells": (3, 7), "both doors moved": (7, 1)}
# Mazes to compare with the trained one. In the first two, the rows of the doors have the same sum as in that one.
OTHERS = {"7 and 1": (7, 1), "3 and 5": (3, 5), "1 and 3": (1, 3), "8 and 8": (8, 8)}
BUDGET = 25  # Moves per task, as in Grid9.
HELD = 21  # Of the 81 pairs of doors, never shown in training.
DEV = 15  # Of the other 60, set aside while the model with a map was developed (see `maps.py`).
PLAYED = ("mazes that it was shown", "mazes that it was not shown")  # By a model trained on many mazes.


def maze(doors: tuple[int, ...], columns: tuple[int, ...] = COLUMNS, turned: bool = False) -> np.ndarray:
    """(9, 9) bool, the walls of the maze that has its doors in these rows.

    The other arguments give mazes of other shapes (see `maps.py`): a wall in each of `columns`, with its door in the
    row given for it. With `turned`, rows and columns swap: the walls lie across the board, and `doors` are columns.
    """
    walls = np.zeros((GRID_SIZE, GRID_SIZE), bool)
    walls[:, columns] = True
    walls[doors, columns] = False
    return walls.T if turned else walls


def world(level: str, doors: tuple[int, ...], seed: int, **shape) -> Grid9Env:
    """A world of the level with another maze (see `maze`). Only L1 and L2 draw their walls."""
    env = Grid9Env(level, seed)
    env.walls = maze(doors, **shape)
    env.free_cells = np.argwhere(~env.walls)
    return env


def moves_to(walls: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """(9, 9) the fewest moves from each cell to the goal, and infinity where there is no way."""
    moves = np.full(walls.shape, np.inf)
    moves[tuple(goal)] = 0
    queue = deque([tuple(goal)])
    while queue:
        cell = queue.popleft()
        for delta in ACTION_DELTAS[1:]:
            row, column = cell[0] + delta[0], cell[1] + delta[1]
            inside = 0 <= row < GRID_SIZE and 0 <= column < GRID_SIZE
            if inside and not walls[row, column] and np.isinf(moves[row, column]):
                moves[row, column] = moves[cell] + 1
                queue.append((row, column))
    return moves


def images(frames: np.ndarray) -> torch.Tensor:
    """(N, 72, 72, 3) frames as the agent takes them: (N, 3, 72, 72)."""
    return torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous()


@dataclass
class Tasks:
    """B tasks, each in a world of its own.

    Attributes:
        worlds: The world of each task, at its start.
        goals: (B, 2) the cell to reach.
        goal_frames: (B, 3, 72, 72) uint8, what the agent is shown of it.
        through: (B,) bool, whether the way leads through a door: the start and the goal are in different rooms, or one
            of them is in a door.
        solvable: (B,) bool, whether the budget is enough.
    """

    worlds: list[Grid9Env]
    goals: np.ndarray
    goal_frames: torch.Tensor
    through: np.ndarray
    solvable: np.ndarray


def draw(
    level: str,
    mazes: list[tuple[int, ...]],
    tasks: int,
    seed: int,
    columns: tuple[int, ...] = COLUMNS,
    turned: bool = False,
) -> Tasks:
    """Draw tasks: for each, a maze from the list of doors, then a start and a goal among its free cells. `columns`
    and `turned` say where the walls are (see `maze`)."""
    rng = np.random.default_rng(seed)
    worlds, goals, frames, through, solvable = [], [], [], [], []
    edges = [edge for column in columns for edge in (column, column + 1)]  # Where a wall begins, and the next room.
    for task in range(tasks):
        doors = mazes[0] if len(mazes) == 1 else mazes[rng.integers(len(mazes))]
        env = world(level, doors, 1000 * seed + task, columns=columns, turned=turned)
        free = env.free_cells
        start = goal = free[0]
        while (start == goal).all():
            start, goal = free[rng.integers(len(free))], free[rng.integers(len(free))]
        env.reset(state={"agent": goal})
        frames.append(env.render())
        env.reset(state={"agent": start})
        rooms = np.digitize([start[1 - turned], goal[1 - turned]], edges)
        worlds.append(env), goals.append(goal), through.append(rooms[0] != rooms[1])
        solvable.append(moves_to(env.walls, goal)[tuple(start)] <= BUDGET)
    return Tasks(worlds, np.array(goals), images(np.stack(frames)), np.array(through), np.array(solvable))


class Recall:
    """A table of training frames on B tasks, called like `policy.Run`. The table asks a benchmark for the frames of
    its tasks, and this stands in for one."""

    def __init__(self, table: Table, goal_frames: torch.Tensor):
        self.table, self.budget, self.tasks, self.goals = table, BUDGET, self, goal_frames
        table.start(self)

    def goal_frames(self) -> torch.Tensor:
        return self.goals

    def render(self) -> torch.Tensor:
        return self.frames

    def act(self, frames: torch.Tensor, active: np.ndarray, steps_left: int) -> np.ndarray:
        self.frames = frames
        return self.table.act(self, active, steps_left)


def play(agent: Agent | Table, tasks: Tasks, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Let the agent play the tasks, whose worlds move with it. Or a table of training frames, in its place.

    Returns:
        (B,) bool, the tasks that it solves within the budget, and (B,) how many of its moves ran into a wall or
        into the edge of the board.
    """
    if isinstance(agent, Table):
        run = Recall(agent, tasks.goal_frames)
    else:
        run = Run(agent, tasks.goal_frames, np.random.default_rng(seed))
    solved, bumps = np.zeros(len(tasks.worlds), bool), np.zeros(len(tasks.worlds), int)
    for left in range(BUDGET, 0, -1):
        active = ~solved
        moves = run.act(images(np.stack([env.render() for env in tasks.worlds])), active, left)
        for task in np.flatnonzero(active):
            env, move = tasks.worlds[task], int((ACTION_VECS == moves[task]).all(1).argmax())
            before = env.agent.copy()
            env.step(move)
            bumps[task] += move != 0 and (env.agent == before).all()
            solved[task] = (env.agent == tasks.goals[task]).all()
    return solved, bumps


def score(agent: Agent | Table, tasks: Tasks, seed: int = 3) -> dict[str, dict[str, float]]:
    """What the agent solves of the tasks that lead through a door, and of those within a room."""
    solved, bumps = play(agent, tasks, seed)
    kinds = {"through a door": tasks.through, "within a room": ~tasks.through}
    return {
        kind: {
            "solved": int(solved[which].sum()),
            "tasks": int(which.sum()),
            "can be solved": int(tasks.solvable[which].sum()),
            "moves into a wall, per task": round(float(bumps[which].mean()), 1) if which.any() else 0.0,
        }
        for kind, which in kinds.items()
    }


def doors_moved(tasks: int) -> dict[str, dict]:
    """The audited models of L1 and L2 in the maze that they know, and with its doors moved."""
    results = {}
    for level in ("l1", "l2"):
        agent = Agent(load(RUNS / f"{level}.pt"))
        results[level] = {title: score(agent, draw(level, [doors], tasks, seed=3)) for title, doors in MOVED.items()}
        print(level, json.dumps(results[level]), flush=True)
    return results


def everywhere(doors: tuple[int, int]) -> torch.Tensor:
    """(63, 3, 72, 72) frames of a maze with the agent in each cell that is not in a column of the walls, row by row."""
    env = world("l1", doors, 0)
    cells = [(row, column) for row in range(GRID_SIZE) for column in range(GRID_SIZE) if column not in COLUMNS]
    return images(np.stack([env.reset(state={"agent": cell})[0] for cell in cells]))


@torch.no_grad()
def apart(encode: Callable[[torch.Tensor], torch.Tensor], doors: tuple[int, int]) -> float:
    """How far apart an encoder puts a maze and the trained one, at most, with the agent in the same cell.

    In steps of the agent: the median distance between its latent states in two cells of the trained maze, one above
    the other.
    """
    trained, other = encode(everywhere(TRAINED)), encode(everywhere(doors))
    rows = trained.unflatten(0, (GRID_SIZE, -1))
    step = (rows[1:] - rows[:-1]).norm(dim=-1).median()
    return float((other - trained).norm(dim=-1).max() / step)


def encoders(seeds: int = 3) -> dict[str, dict[str, float]]:
    """The distance between mazes for the audited model of L1, and for encoders that were never trained."""
    named = {"the audited model of L1": load(RUNS / "l1.pt")}
    for seed in range(seeds):
        torch.manual_seed(seed)
        named[f"an encoder with random weights, seed {seed}"] = Encoder().eval()
    return {name: {rows: apart(encode, doors) for rows, doors in OTHERS.items()} for name, encode in named.items()}


def record(mazes: np.ndarray, rng: np.random.Generator, episodes: int = EPISODES) -> tuple[np.ndarray, np.ndarray]:
    """Episodes like those of L1's training data, each in a maze drawn from the (N, 2) rows of doors.

    Returns:
        (E, T, 72, 72, 3) uint8 frames and (E, T, 2) float32 actions.
    """
    frames = np.empty((episodes, FRAMES, 72, 72, 3), np.uint8)
    actions = np.empty((episodes, FRAMES, 2), np.float32)
    env = Grid9Env("l1", 5)
    for episode, doors in enumerate(rng.choice(mazes, episodes)):
        env.walls = maze(tuple(doors))
        env.free_cells = np.argwhere(~env.walls)
        frame, _ = env.reset()
        for t in range(FRAMES):
            move = env.sample_behavior_action()
            frames[episode, t], actions[episode, t] = frame, ACTION_VECS[move]
            frame, _ = env.step(move)
    return frames, actions


def split(dev: bool) -> tuple[np.ndarray, np.ndarray, np.random.Generator]:
    """The mazes to train on and those to play besides, as (N, 2) and (H, 2) rows of their doors, and the generator
    that drew them, which goes on to draw the episodes.

    With `dev`, the mazes that are never shown are left alone: the last 15 of the others are not shown either, and
    stand in for them. The model with a map was developed that way (see `maps.py`).
    """
    rng = np.random.default_rng(123)
    pairs = np.stack(np.divmod(rng.permutation(GRID_SIZE**2), GRID_SIZE), 1)  # (81, 2) every pair of doors.
    held, shown = pairs[:HELD], pairs[HELD:]
    if dev:
        held, shown = shown[-DEV:], shown[:-DEV]
    return shown, held, rng


def many(dev: bool) -> tuple[np.ndarray, np.ndarray]:
    """1,000 episodes in the mazes to train on (see `split`): (E, T, 72, 72, 3) uint8 frames and (E, T, 2) actions.
    The same every time."""
    shown, _, rng = split(dev)
    return record(shown, rng)


@cache
def tensors(dev: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """The episodes of `many` on the training device: (E, T, patches, pixels) their frames cut into patches, and their
    (E, T, 2) actions. Kept, so that the models of a run train on one copy: a copy takes 1 GB."""
    frames, actions = many(dev)
    device = pick_device()
    return cut(torch.from_numpy(frames).permute(0, 1, 4, 2, 3)).to(device), torch.from_numpy(actions).to(device)


def fit(seed: int, dev: bool, path: Path) -> None:
    """Train the method on the episodes of `many`, with the settings of the audited models, and keep the model."""
    patches, moves = tensors(dev)
    args = parse(["l1", "--seed", str(seed)])
    model = learn(patches, moves, args)
    refine(model, measure(model, patches), moves, args)
    save(model, args, path)


def lists(dev: bool, tasks: int) -> dict[str, Callable[[], Tasks]]:
    """The tasks in the mazes that a model was shown, and in the others. Each list is drawn when it is called, the
    same every time: playing moves its worlds, so every player needs its own."""
    places = zip(PLAYED, split(dev)[:2])
    return {
        title: lambda mazes=mazes: draw("l1", list(map(tuple, mazes.tolist())), tasks, seed=9)
        for title, mazes in places
    }


def many_mazes(seed: int, tasks: int) -> dict:
    """Train the method on many mazes, with the settings of the audited models, and play in mazes that it was shown and
    in others."""
    path = RUNS / f"mazes-{seed}.pt"
    fit(seed, False, path)
    agent = Agent(load(path))
    results = {
        "training seed": seed,
        "mazes shown": len(split(False)[0]),
        "states found": len(agent.model.known),
        "true states": int((~maze(TRAINED)).sum()) * len(split(False)[0]),
    }
    for title, drawn in lists(False, tasks).items():
        results[title] = score(agent, drawn())
        print(title, json.dumps(results[title]), flush=True)
    return results


def cells(counts: dict[str, dict[str, float]]) -> list[str]:
    """The counts of `score` as cells of a table."""
    door, room = counts["through a door"], counts["within a room"]
    return [
        f"{room['solved']} of {room['tasks']}",
        f"{door['solved']} of {door['tasks']}",
        f"{door['can be solved']} of {door['tasks']}",
        f"{door['moves into a wall, per task']:.1f}",
    ]


def summary(results: dict) -> str:
    """The results as Markdown."""
    header = ["Within a room", "Through a door", "Best possible through a door", "Moves into a wall per door task"]
    rows = [
        [level.upper(), title, *cells(counts)]
        for level, mazes in results["doors moved"].items()
        for title, counts in mazes.items()
    ]
    tasks = sum(count["tasks"] for count in next(iter(results["doors moved"]["l1"].values())).values())
    parts = [
        "# What the models know about walls",
        "Written by `python -m etajepa.mazes`. The maze of L1 and L2 has its doors in rows 1 and 7.",
        "## The audited models with the doors moved",
        f"Tasks solved of {tasks} per maze, within the budget of {BUDGET} moves. A task leads through a door if its "
        "start and its goal are in different rooms, or one of them is in a door.",
        table(["Level", "Maze", *header], rows),
        "## What the encoder shows of a maze",
        "The largest distance between the latent states of a maze and of the trained one, with the agent in the same "
        "cell. In steps of the agent: the distance between its latent states in two cells, one above the other. In "
        "the first two mazes, the rows of the doors have the same sum as in the trained one.",
        table(
            ["Encoder", *(f"Doors in rows {rows}" for rows in OTHERS)],
            [
                [name[0].upper() + name[1:], *(f"{d:.6f}" for d in far.values())]
                for name, far in results["encoder"].items()
            ],
        ),
    ]
    if "many mazes" in results:
        many = results["many mazes"]
        parts += [
            f"## Trained on {many['mazes shown']} mazes",
            f"The method with the settings of the audited models, trained from seed {many['training seed']} on "
            f"{EPISODES:,} episodes that each have one of {many['mazes shown']} mazes. It finds "
            f"{many['states found']:,} states, where the mazes have {many['true states']:,}.",
            table(
                ["Tasks in", *header],
                [[title[0].upper() + title[1:], *cells(many[title])] for title in PLAYED],
            ),
        ]
    return "\n\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="The audited models in other mazes, and the method on many mazes.")
    parser.add_argument("--tasks", type=int, default=200, help="tasks per maze (default: 200)")
    parser.add_argument("--train", action="store_true", help="also train on many mazes: three minutes")
    parser.add_argument("--seed", type=int, default=0, help="of that training")
    parser.add_argument("--out", type=Path, default=RESULTS / "mazes.json")
    args = parser.parse_args(argv)
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    results["doors moved"] = doors_moved(args.tasks)
    results["encoder"] = encoders()
    if args.train:
        results["many mazes"] = many_mazes(args.seed, args.tasks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")
    args.out.with_suffix(".md").write_text(summary(results))
    print(summary(results))


if __name__ == "__main__":
    main()
