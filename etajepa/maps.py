"""A model that reads its maze from the frame: `python -m etajepa.maps` (two minutes with the models in `runs/`).

`mazes.py` shows that the method cannot tell where the doors of a maze are. Its encoder passes on where the agent is,
and of the walls only their mean position. This is the model that `mazes.py --train` trains on 60 mazes, with a map of
the frame added. It came after the audit.

- `model.Map` keeps a few learned numbers about each patch of the frame, in the place of the patch.
- The predictor is shown the map around the agent, wherever the agent is (`model.look`, `train.keypoints`). It is
  fitted again on the same episodes (`train.refine`). The encoder and the latent states stay as they are.
- Each task plans with the map of its first frame (`policy.Run`).

It plays the tasks of `mazes.py`, in the 60 mazes that it was shown and in the 21 that it was not, and then in mazes of
other shapes, whose walls are where it was never shown a wall. The model without a map plays them too, and so does a
table of the same training frames, which learns nothing (`table.Table`).

- With `--fit`, the model with a map is fitted again. Without it, the one in `runs/` is played as it is.
- With `--more`, both models are trained again from other seeds, and play the same tasks.
- With `--dev`, both are trained on 45 of the 60 mazes and play in the other 15. The model with a map was developed
  that way. The 21 mazes and the other shapes were played once, at the end.
- With `--states`, nothing is played: it measures what the walls of the tasks do to the latent states of the models.
  That came after the test, to see why one training run of three failed in two of the other shapes.

This writes none of the files of `mazes.py`. Its results are in `results/maps.json` and its models in `runs/maps-*.pt`.
The model without a map of seed 0 is `runs/mazes-0.pt`, which it only reads: `results/mazes.json` has what that one
solves.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from wmaudit.benchmarks.cleanjepa_grid9.grid9_env import GRID_SIZE
from wmaudit.report import table

from etajepa.data import Episodes
from etajepa.evaluate import RESULTS
from etajepa.mazes import (
    COLUMNS,
    DEV,
    HELD,
    MOVED,
    PLAYED,
    Tasks,
    cells,
    draw,
    fit,
    images,
    lists,
    many,
    score,
    split,
    tensors,
    world,
)
from etajepa.model import WorldModel
from etajepa.policy import Agent
from etajepa.table import Table
from etajepa.train import RUNS, encode, load, parse, refine, save

GIVEN = RUNS / "mazes-0.pt"  # The model without a map of seed 0, written by `mazes.py --train`. Never written here.
FEATURES = 4  # What the map learns about a patch.
# Mazes whose walls are where the models were never shown a wall, as options of `mazes.maze`. Chosen before the model
# with a map had played anywhere but in the mazes of its development.
SHAPES = {
    "walls in columns 2 and 6": {"columns": (2, 6)},
    "walls in rows 3 and 5": {"turned": True},
    "one wall, in column 4": {"columns": (4,)},
}
PLAIN, MAPPED, WHOLE, TABLE = "the model without a map", "the model with a map", "with the whole map", "the table"
FURTHEST = "furthest, in steps of the agent"  # Of the latent states that walls move (see `displaced`).


def kept(seed: int, kind: str = "", dev: bool = False) -> Path:
    """Where a model of this file is kept, by its training seed. Its kind is "" with a map, "whole-" with the whole
    map, and "plain-" without one. With `dev`, the model of the development."""
    return RUNS / f"maps-{'dev-' if dev else ''}{kind}{seed}.pt"


def plain(seed: int, dev: bool = False) -> Path:
    """Where the model without a map is, to which the one with a map is fitted. That of seed 0 is the one that
    `mazes.py --train` wrote."""
    return GIVEN if seed == 0 and not dev else kept(seed, "plain-", dev)


def same_encoder(model: WorldModel, other: WorldModel) -> bool:
    """Whether two models give the same latent states: the same encoder, and the same scaling of what it gives."""
    mine, theirs = model.state_dict(), other.state_dict()
    names = [name for name in mine if name.startswith("encoder.") or name in ("centre", "basis", "near", "known")]
    return all(mine[name].shape == theirs[name].shape and torch.equal(mine[name], theirs[name]) for name in names)


def with_map(seed: int, dev: bool = False, whole: bool = False, again: bool = False) -> WorldModel:
    """The model without a map of a training seed, with a map.

    The encoder and the latent states stay as they are. Only the predictor is fitted again, on the same episodes, now
    with a map of the frame to look at (see `train.refine`). A model that is already in `runs/` is taken as it is,
    unless it is to be fitted `again`. With `whole`, the predictor is shown the whole map from the middle of the
    frame, not what is around the agent: a comparison that was made during the development.
    """
    path = kept(seed, "whole-" if whole else "", dev)
    if again or not path.exists():
        patches, moves = tensors(dev)
        model = load(plain(seed, dev), patches.device)
        args = parse(["l1", "--seed", str(seed), "--map", str(FEATURES), *(["--whole"] if whole else [])])
        torch.manual_seed(seed)
        refine(model, encode(model, patches), moves, args, patches)
        save(model, args, path)
    model = load(path)
    if not same_encoder(model, load(plain(seed, dev))):
        raise ValueError(f"{path} was fitted to another model than {plain(seed, dev)}: fit it again, with --fit")
    return model


def remembered() -> Table:
    """A table of the training frames of the models, planned on like their graphs (see `table.Table`)."""
    frames, actions = many(False)
    return Table("l1", Episodes(frames, actions, np.empty(0)))


def everything(tasks: int) -> dict[str, Callable[[], Tasks]]:
    """All lists of tasks, by where they are: in the mazes shown and in the others, in three mazes with the tasks that
    `mazes.doors_moved` gives the audited models, and in mazes of other shapes, with doors anywhere."""
    drawn = lists(False, tasks)
    for doors in MOVED.values():
        drawn[f"the maze with doors in rows {doors[0]} and {doors[1]}"] = lambda doors=doors: draw(
            "l1", [doors], tasks, seed=3
        )
    for title, shape in SHAPES.items():
        doors = list(itertools.product(range(GRID_SIZE), repeat=len(shape.get("columns", COLUMNS))))
        drawn[title] = lambda doors=doors, shape=shape: draw("l1", doors, tasks, seed=11, **shape)
    return drawn


def compare(players: dict[str, WorldModel | Table], drawn: dict[str, Callable[[], Tasks]]) -> dict[str, dict]:
    """What each player solves of each list of tasks: where the tasks are -> player -> the counts of `mazes.score`."""
    players = {name: player if isinstance(player, Table) else Agent(player) for name, player in players.items()}
    results = {}
    for where, tasks in drawn.items():
        results[where] = {name: score(player, tasks()) for name, player in players.items()}
        print(where, json.dumps(results[where]), flush=True)
    return results


def played(seed: int, tasks: int, again: bool = False) -> dict:
    """The models of a training seed, without and with a map, on all lists of tasks. Those of seed 0 next to the
    table, which is the same for every seed."""
    models = {PLAIN: load(plain(seed)), MAPPED: with_map(seed, again=again)}
    if seed == 0:
        models[TABLE] = remembered()
    shown = set(map(tuple, split(False)[0].tolist()))
    return {
        "training seed": seed,
        "mazes shown": len(shown),
        "keypoints": models[MAPPED].settings["points"],
        "shown": [f"the maze with doors in rows {a} and {b}" for a, b in MOVED.values() if (a, b) in shown],
        "tasks": compare(models, everything(tasks)),
    }


def developed(seed: int, tasks: int) -> dict:
    """Both models trained on the mazes of the development, and the one that is shown the whole map, in those mazes
    and in the ones set aside."""
    fit(seed, True, plain(seed, dev=True))
    models = {PLAIN: load(plain(seed, dev=True))}
    models[WHOLE] = with_map(seed, dev=True, whole=True, again=True)
    models[MAPPED] = with_map(seed, dev=True, again=True)
    return {
        "training seed": seed,
        "mazes shown": len(split(True)[0]),
        "keypoints": models[MAPPED].settings["points"],
        "tasks": compare(models, lists(True, tasks)),
    }


@torch.no_grad()
def displaced(seed: int, tasks: int) -> dict[str, dict[str, float]]:
    """What the walls of each list of tasks do to the latent states of a training seed's models, which have the same
    encoder: where the tasks are -> counts over the first frames of the tasks.

    In the mazes that it was shown, a model gives each cell of the agent one latent state, whatever the maze. Walls in
    other places may move it. The counts are how many first frames have a latent state further from that of their cell
    than `near`, beyond which the planner takes two latent states for different ones, and how far the furthest is, in
    steps of the agent. A diagnostic with the true positions: nothing that plans reads it.
    """
    model = load(plain(seed)).eval()
    home: dict[tuple[int, ...], torch.Tensor] = {}  # The latent state of each cell, in the mazes shown.
    for doors in split(False)[0].tolist():
        env = world("l1", tuple(doors), 0)
        cells = env.free_cells.tolist()
        frames = np.stack([env.reset(state={"agent": tuple(cell)})[0] for cell in cells])
        home.update(zip(map(tuple, cells), model(images(frames))))
    below = [(home[row + 1, column] - home[row, column]).norm() for row, column in home if (row + 1, column) in home]
    step = torch.stack(below).median()
    results = {}
    for where, drawn in everything(tasks).items():
        worlds = drawn().worlds
        states = model(images(np.stack([env.render() for env in worlds])))
        far = (states - torch.stack([home[tuple(env.agent.tolist())] for env in worlds])).norm(dim=1)
        results[where] = {
            "tasks": len(far),
            "moved beyond the threshold": int((far > model.near).sum()),
            FURTHEST: round(float(far.max() / step), 2),
        }
    return results


def title(name: str) -> str:
    return name[0].upper() + name[1:]


def rows(run: dict, places: dict[str, str] | list[str], before: tuple[str, ...] = ()) -> list[list[str]]:
    """Rows of a table for some lists of tasks of a run: where, who played, and the counts. A dict of places gives the
    words for where."""
    named = places if isinstance(places, dict) else dict(zip(places, places))
    return [
        [*before, title(words), title(name), *cells(counts)]
        for where, words in named.items()
        for name, counts in run["tasks"][where].items()
    ]


def keypoints(run: dict) -> str:
    return "the keypoint" if run["keypoints"] == 1 else f"the {run['keypoints']} keypoints"


def summary(results: dict) -> str:
    """The results as Markdown. Each part is there if it was run."""
    header = ["Within a room", "Through a door", "Best possible through a door", "Moves into a wall per door task"]
    parts = [
        "# A model that reads its maze from the frame",
        "Written by `python -m etajepa.maps`. The model without a map is the method trained on 60 mazes, each with "
        "the two walls of L1 and its doors in other rows: see [mazes.md](mazes.md). The model with a map has the "
        "same encoder and the same latent states. Its predictor was fitted again on the same episodes, and is shown "
        "a map of the frame around the keypoints that the latent state moves. Each task plans with the map of its "
        "first frame. The table is a table of the same training frames: it learns nothing, and plans in the same "
        "way where it knows the frames.",
        "A task is a start and a goal among the free cells of a maze, with a budget of 25 moves. It leads through a "
        "door if its start and its goal are in different rooms, or one of them is in a door. Best possible is what "
        "the budget allows.",
    ]
    if "played" in results:
        run = results["played"]
        doors = [where for where in run["tasks"] if where.startswith("the maze with doors")]
        parts += [
            "## In the mazes of the training, and in the others",
            f"Training seed {run['training seed']}. The model with a map is shown the map around {keypoints(run)} "
            f"that the latent state moves. {run['mazes shown']} of the {GRID_SIZE**2} pairs of door rows were shown "
            f"in training, and the other {GRID_SIZE**2 - run['mazes shown']} never. Each door row was shown, with "
            "other rows of the other door.",
            table(["Tasks in", "Played by", *header], rows(run, list(PLAYED))),
            "## In three of those mazes",
            "With the tasks that the audited models play in [mazes.md](mazes.md). Among the mazes shown in training: "
            + (", ".join(run["shown"]) or "none")
            + ".",
            table(["Tasks in", "Played by", *header], rows(run, doors)),
            "## In mazes of other shapes",
            "The walls are where no model was shown a wall, with doors anywhere in them. No frame of these mazes is "
            "in the table. The shapes were chosen before the model with a map had played anywhere but in the mazes "
            "of its development, and were played once.",
            table(["Tasks in", "Played by", *header], rows(run, list(SHAPES))),
        ]
    if "other seeds" in results:
        again = results["other seeds"]
        parts += [
            "## Other training seeds",
            "Both models trained again from other seeds, on the same episodes, and the same tasks. The model with a "
            "map is shown the map around "
            + ", ".join(f"{keypoints(run)} (seed {seed})" for seed, run in again.items())
            + ".",
            table(
                ["Training seed", "Tasks in", "Played by", *header],
                [row for seed, run in again.items() for row in rows(run, [*PLAYED, *SHAPES], (seed,))],
            ),
        ]
    if "latent states" in results:
        parts += [
            "## What walls in other places do to the latent states",
            "In the mazes that it was shown, a model gives each cell of the agent one latent state, whatever the "
            "maze. This is the latent state of the first frame of each task, next to that of its cell: how many are "
            "further from it than the threshold beyond which the planner takes two latent states for different "
            "ones, and how far the furthest is, in steps of the agent. Both models of a training seed have the same "
            "encoder. A diagnostic with the true positions, made after the tasks were played.",
            table(
                ["Training seed", "Tasks in", "First frames", "Moved beyond the threshold", "Furthest, in steps"],
                [
                    [seed, title(where), *map(str, list(moved[where].values())[:2]), f"{moved[where][FURTHEST]:.2f}"]
                    for seed, moved in results["latent states"].items()
                    for where in [*PLAYED, *SHAPES]
                ],
            ),
        ]
    if "development" in results:
        runs = results["development"]
        shown = next(iter(runs.values()))["mazes shown"]
        places = dict(zip(PLAYED, (f"the {shown} mazes that it was shown", f"the {DEV} mazes set aside")))
        parts += [
            "## Development",
            f"The model with a map was developed without the {HELD} mazes that are never shown. Both models were "
            f"trained on {shown} of the other {GRID_SIZE**2 - HELD} mazes, and played in those and in the {DEV} set "
            "aside. With the whole map, the predictor is shown all of the map from the middle of the frame, not "
            "what is around the keypoints."
            + " The development was the run of seed 0. Other seeds repeat it."
            * (set(runs) != {"0"}),
            table(
                ["Training seed", "Tasks in", "Played by", *header],
                [row for seed, run in runs.items() for row in rows(run, places, (seed,))],
            ),
        ]
    return "\n\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="A model with a map of the frame, in mazes that it was not shown.")
    parser.add_argument("--tasks", type=int, default=200, help="tasks per list (default: 200)")
    parser.add_argument("--fit", action="store_true", help="fit the model with a map again: four minutes")
    parser.add_argument(
        "--more", type=int, nargs="+", default=[], metavar="SEED", help="only train both models again, from other seeds"
    )
    parser.add_argument(
        "--dev", type=int, nargs="+", default=[], metavar="SEED", help="only the development, from these training seeds"
    )
    parser.add_argument(
        "--states",
        type=int,
        nargs="+",
        default=[],
        metavar="SEED",
        help="only measure what the walls of the tasks do to the latent states, for the models of these training seeds",
    )
    parser.add_argument("--out", type=Path, default=RESULTS / "maps.json")
    args = parser.parse_args(argv)
    only = args.more or args.dev or args.states
    if 0 in args.more:
        parser.error(f"the model without a map of seed 0 is {GIVEN}, which `mazes.py --train` trains")
    if not GIVEN.exists() and (0 in args.states or not only):
        parser.error(f"{GIVEN} is missing: `python -m etajepa.mazes --train` trains it")
    for seed in args.states:
        if seed and not plain(seed).exists():
            parser.error(f"{plain(seed)} is missing: `--more {seed}` trains it")
    results = json.loads(args.out.read_text()) if args.out.exists() else {}

    def keep() -> None:
        """Write what there is, after each part, so that none is lost if a later one fails."""
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1) + "\n")
        args.out.with_suffix(".md").write_text(summary(results))

    if not only:
        results["played"] = played(0, args.tasks, again=args.fit)
        keep()
    for seed in args.more:
        fit(seed, False, plain(seed))
        results["other seeds"] = {**results.get("other seeds", {}), str(seed): played(seed, args.tasks, again=True)}
        keep()
    for seed in args.dev:
        results["development"] = {**results.get("development", {}), str(seed): developed(seed, args.tasks)}
        keep()
    for seed in args.states:
        results["latent states"] = {**results.get("latent states", {}), str(seed): displaced(seed, args.tasks)}
        keep()
    print(summary(results))


if __name__ == "__main__":
    main()
