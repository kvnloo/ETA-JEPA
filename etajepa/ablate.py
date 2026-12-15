"""What each part contributes, and whether another training run does as well: `python -m etajepa.ablate`.

Each variant drops one part of the method, on the levels where that part should matter, and plays fresh tasks of
development seeds, next to the full method on the same tasks. Two rows are references that learn nothing: a table of
the training frames, and the best possible policy. The variants need the trained runs of `etajepa.train`.
"""

from __future__ import annotations

import argparse
import copy
import functools
import itertools
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import nn
from wmaudit import rollout
from wmaudit.benchmarks.grid9 import Grid9
from wmaudit.policies import Best
from wmaudit.report import table, title

from etajepa.data import MOVES, episodes
from etajepa.diagnose import DEV_SEEDS
from etajepa.evaluate import BENCHMARKS, RESULTS
from etajepa.model import Encoder, Predictor, WorldModel, cut, rollout_loss, sigreg
from etajepa.policy import Agent, Planner
from etajepa.table import Table
from etajepa.train import (
    RUNS,
    known_states,
    learn,
    load,
    measure,
    parse,
    pick_device,
    refine,
    same_state_distance,
    train,
)

SIGREG_WEIGHT = 0.1  # LeWM's.
# States in one plan, at most. The method allows 20,000 and stays below 1,500 on these tasks. A variant whose latent
# states do not merge would take hours to fill plans of that size, and it has failed long before.
LARGEST = 2000
# A variant is not played if it finds more distinct states than this in the training data, or if its graph has more
# than this one move from them: a plan of the method holds no more (`plan.LARGEST`), so it could not see two moves
# ahead, and each of its plans would take minutes.
STATES = 20_000


class Unusable(Exception):
    """A variant that gives nothing to plan with."""


def planner(model: WorldModel) -> Callable[[int], object]:
    """The agent of a model, as a function that makes its policy from a seed."""
    known = len(model.known)
    if known > STATES:
        raise Unusable(f"{known:,} distinct states among the 60,000 training frames")
    agent = Agent(model.cpu())
    agent.graph.largest = LARGEST
    print(f"the graph has {agent.graph.count} states; closed: {agent.closed}", flush=True)
    if agent.graph.count > STATES:
        raise Unusable(f"{agent.graph.count:,} states in the graph one move from the {known:,} of the training data")
    return lambda seed: Planner(agent, seed)


def finish(model: WorldModel, patches: torch.Tensor, actions: torch.Tensor, args: argparse.Namespace):
    """From a trained encoder to an agent, like `train.main`: scale the latent space, then fit the predictor."""
    states = measure(model, patches)
    if len(model.known) > STATES:
        raise Unusable(f"{len(model.known):,} distinct states among the 60,000 training frames")
    refine(model, states, actions, args)
    return planner(model)


def training_data(level: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """(E, T, patches, pixels) the training frames of a level cut into patches, and their (E, T, A) actions."""
    data = episodes(level)
    patches = cut(torch.from_numpy(data.frames).permute(0, 1, 4, 2, 3)).to(device)
    return patches, torch.from_numpy(data.actions).to(device)


def full(level: str, args: argparse.Namespace) -> Callable[[int], object]:
    """The method as it is."""
    return planner(load(RUNS / f"{level}.pt"))


def again(seed: int, patient: bool = True) -> Callable[[str, argparse.Namespace], Callable[[int], object]]:
    """The method as it is, trained from scratch with another seed, like `train.main`. If not `patient`, the first
    run is kept even if its encoder has found nothing, to see what such a run is worth."""

    def build(level: str, args: argparse.Namespace) -> Callable[[int], object]:
        patches, actions = training_data(level, pick_device(args.device))
        args.seed = seed
        if patient:
            model = learn(patches, actions, args)
        else:
            torch.manual_seed(seed)
            model = WorldModel(torch.from_numpy(MOVES), args.dim, args.hypotheses, args.lags).to(patches.device)
            train(model, patches, actions, args)
        return finish(model, patches, actions, args)

    return build


class Flat(Encoder):
    """An encoder without keypoints: the same detectors, but the latent state is a linear map of every detector's
    score at every patch, not of the position where each score stands out."""

    def __init__(self, dim: int = 16, points: int = 16, patch: int = 8, size: int = 72):
        super().__init__(dim, points, patch=patch, size=size)
        self.mix = nn.Linear((size // patch) ** 2 * points, dim, bias=False)

    def locate(self, patches: torch.Tensor) -> torch.Tensor:
        pixels = patches.flatten(0, 1).float() / 127.5 - 1
        scores = torch.cat([self.detect(rows) for rows in pixels.split(self.ROWS)]).unflatten(0, patches.shape[:2])
        return self.scale(self.mix(scores.flatten(1)))


def flat(level: str, args: argparse.Namespace) -> Callable[[int], object]:
    """The encoder `Flat` in place of the one with keypoints, and everything else as it is."""
    device = pick_device(args.device)
    patches, actions = training_data(level, device)
    model = WorldModel(torch.from_numpy(MOVES), args.dim, args.hypotheses, args.lags)
    model.encoder = Flat(args.dim)
    train(model.to(device), patches, actions, args)
    return finish(model, patches, actions, args)


def unscaled(level: str, args: argparse.Namespace) -> Callable[[int], object]:
    """Without `train.directions`: the latent states are what the encoder gives, and two of them are the same state
    below half the smallest distance between two states of the training data, as before. The predictor is fitted to
    them in the same way."""
    device = pick_device(args.device)
    model = load(RUNS / f"{level}.pt", device)
    patches, actions = training_data(level, device)
    model.centre.zero_()
    model.basis.copy_(torch.eye(len(model.basis)))
    with torch.no_grad():
        raw = torch.cat([model.encode(part) for part in patches.flatten(0, 1).split(2000)]).unflatten(
            0, patches.shape[:2]
        )
    model.near.fill_(same_state_distance(raw))
    known = known_states(raw.flatten(0, 1).cpu().numpy(), model.near.item())
    model.known = torch.from_numpy(known).float().to(device)
    refine(model, raw, actions, args)
    return planner(model)


def sigreg_loss(model: WorldModel, patches, actions, noise: float, blur: float, width: float):
    """LeWM's loss: predict the next latent states, and keep the latent states close to a Gaussian. No inverse model."""
    states = model.encoder.locate(patches.flatten(0, 1)).unflatten(0, patches.shape[:2])
    error, surprise = rollout_loss(model.predictor, states, actions, blur, width)
    gaussian = sigreg(states.flatten(0, 1))
    parts = {"error": error.item(), "surprise": surprise.item(), "sigreg": gaussian.item()}
    return error + surprise + SIGREG_WEIGHT * gaussian, parts


def with_sigreg(level: str, args: argparse.Namespace) -> Callable[[int], object]:
    """The encoder trained with SIGReg in place of the inverse model, and everything else as it is."""
    device = pick_device(args.device)
    patches, actions = training_data(level, device)
    model = WorldModel(torch.from_numpy(MOVES), args.dim, args.hypotheses, args.lags).to(device)
    train(model, patches, actions, args, sigreg_loss)
    return finish(model, patches, actions, args)


def single(level: str, args: argparse.Namespace) -> Callable[[int], object]:
    """A predictor with one hypothesis: it says where a move leads on average."""
    device = pick_device(args.device)
    model = load(RUNS / f"{level}.pt", device)
    patches, actions = training_data(level, device)
    model.settings["hypotheses"] = 1
    model.predictor = Predictor(model.settings["dim"], 1, action_dim=actions.shape[-1])
    with torch.no_grad():
        states = torch.cat([model.encode(part) for part in patches.flatten(0, 1).split(2000)])
    refine(model, states.unflatten(0, patches.shape[:2]), actions, args)
    return planner(model)


def unanchored(level: str, args: argparse.Namespace) -> Callable[[int], object]:
    """A graph that does not start with the latent states of the training frames: a plan is a chain of states that
    the predictor imagined from the current frame."""
    model = load(RUNS / f"{level}.pt")
    model.known = model.known[:0]
    return planner(model)


class Shooting:
    """Plan like LeWM and DINO-WM: roll the predictor out over sequences of moves, and take the first move of the
    sequence that ends closest to the goal in the latent space. Every sequence of `horizon` moves is tried, so no
    optimiser is to blame, and each rollout follows the most likely hypothesis.

    Once the goal is within the horizon, the sequences that go there now end as close as those that wait or wander
    first, so the distance at the end gives no reason to move. With `along`, the cost is the distance to the goal
    summed over the rollout, which is lowest for the sequence that arrives soonest."""

    def __init__(self, model: WorldModel, horizon: int = 5, along: bool = False):
        self.model, self.along = model, along
        moves = range(len(model.moves))
        self.sequences = torch.tensor(list(itertools.product(moves, repeat=horizon)), device=model.moves.device)

    def start(self, bench) -> None:
        self.goals = self.model(bench.tasks.goal_frames().to(self.model.moves.device))

    @torch.no_grad()
    def act(self, bench, active: np.ndarray, steps_left: int) -> np.ndarray:
        tasks, count = len(self.goals), len(self.sequences)
        state = self.model(bench.tasks.render().to(self.model.moves.device)).repeat_interleave(count, 0)
        cost = 0
        for moves in self.sequences.T:
            after, log_probability = self.model.predictor(state, self.model.moves[moves].repeat(tasks, 1))
            state = after[torch.arange(len(state)), log_probability.argmax(1)]
            distance = (state.unflatten(0, (tasks, count)) - self.goals[:, None]).norm(dim=-1)
            cost = cost + distance if self.along else distance
        return self.model.moves[self.sequences[cost.argmin(1), 0]].cpu().numpy()


def shooting(along: bool) -> Callable[[str, argparse.Namespace], Callable[[int], object]]:
    """The same world model, with `Shooting` in place of the graph."""

    def build(level: str, args: argparse.Namespace) -> Callable[[int], object]:
        policy = Shooting(load(RUNS / f"{level}.pt", pick_device(args.device)), along=along)
        return lambda seed: policy

    return build


def tabular(level: str, args: argparse.Namespace) -> Callable[[int], object]:
    """`Table` in place of the world model."""
    policy = Table(level)
    print(f"{len(policy.known):,} distinct frames among the training frames", flush=True)
    return lambda seed: policy


def best(level: str, args: argparse.Namespace) -> Callable[[int], object]:
    """Not a variant: wmaudit's best possible policy, which knows the rules, to see what the tasks allow."""
    return lambda seed: Best()


SHOT = ["grid9-l0", "grid9-l0-far", "grid9-l1", "grid9-l1-far", "grid9-l3", "grid9-l4-far"]
DISTRACTED = ["grid9-l2", "grid9-l2-far"]
VARIANTS = {
    "full": (full, list(BENCHMARKS)),
    "an encoder without keypoints": (flat, ["grid9-l0", "grid9-l0-far", "grid9-l2", "grid9-l3"]),
    "no rescaling of the latent space": (unscaled, ["grid9-l3", "grid9-l0"]),
    "SIGReg in place of the inverse model": (with_sigreg, ["grid9-l2", "grid9-l0"]),
    "one hypothesis": (single, ["grid9-l4", "grid9-l4-far", "grid9-l5"]),
    "graph without the states of the training data": (unanchored, ["grid9-l0-far", "grid9-l4-far", "grid9-l3"]),
    "shooting, by the distance at the end": (shooting(False), SHOT),
    "shooting, by the distance along the way": (shooting(True), SHOT),
    "no world model: a table of the training frames": (tabular, list(BENCHMARKS)),
    "trained again, from seed 1": (again(1), list(BENCHMARKS)),
    "trained again, from seed 2": (again(2), list(BENCHMARKS)),
    "seed 1, kept though its encoder found nothing": (again(1, patient=False), DISTRACTED),
    "seed 2, kept though its encoder found nothing": (again(2, patient=False), DISTRACTED),
    "the best possible policy, which knows the rules": (best, list(BENCHMARKS)),
}


@functools.cache
def tasks(level: str, seed: int, far: bool) -> Grid9:
    """The tasks of a development seed. Kept, because distant goals in the maze take minutes to draw."""
    return Grid9(level, seed, far=far)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Play development tasks with variants of the method.")
    parser.add_argument("variants", nargs="*", default=list(VARIANTS))
    parser.add_argument("--seeds", type=int, default=len(DEV_SEEDS), help="draws of 50 tasks (default: 4)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, default=RESULTS / "ablations.json")
    args = parser.parse_args(argv)
    solved = json.loads(args.out.read_text()) if args.out.exists() else {}
    built: dict[tuple[str, str], Callable[[int], object] | str] = {}  # One model per variant and level.
    for variant in args.variants:
        build, benchmarks = VARIANTS[variant]
        for benchmark in benchmarks:
            if benchmark in solved.get(variant, {}):
                continue
            level, far = BENCHMARKS[benchmark]
            started = time.time()
            if (variant, level) not in built:
                torch.manual_seed(0)
                try:
                    built[variant, level] = build(level, copy.copy(parse([level, "--device", args.device])))
                except Unusable as reason:
                    built[variant, level] = f"not played: {reason}"
            policy = built[variant, level]
            if isinstance(policy, str):
                count = policy
            else:
                count = sum(
                    int(rollout(tasks(level, seed, far), policy(seed)).sum()) for seed in DEV_SEEDS[: args.seeds]
                )
            solved.setdefault(variant, {})[benchmark] = count
            score = f"{count} of {50 * args.seeds}" if isinstance(count, int) else count
            print(f"{variant}, {benchmark}: {score} ({time.time() - started:.0f} s)", flush=True)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(solved, indent=1) + "\n")
    text = summary(solved, 50 * args.seeds)
    args.out.with_suffix(".md").write_text(text + "\n")
    print(text)


def summary(solved: dict[str, dict[str, int | str]], total: int) -> str:
    """The counts as a Markdown table, with a row for each variant and a column for each benchmark. A variant that
    could not be played has a number in brackets there, and its reason below the table."""
    reasons, rows = [], []
    for variant in VARIANTS:
        cells = []
        for benchmark in BENCHMARKS:
            count = solved.get(variant, {}).get(benchmark, "")
            if isinstance(count, str) and count:
                reason = count.removeprefix("not played: ")
                if reason not in reasons:
                    reasons.append(reason)
                count = f"({reasons.index(reason) + 1})"
            cells.append(str(count))
        if any(cells):
            rows.append(["the method as it is" if variant == "full" else variant, *cells])
    names = [name.removeprefix("grid9-").replace("-far", ", far").upper().replace("FAR", "far") for name in BENCHMARKS]
    text = (
        f"Tasks solved of {total} fresh ones per benchmark (development seeds). An empty cell: not run there.\n\n"
        + table(["", *names], [[title(row[0]), *row[1:]] for row in rows])
    )
    notes = [f"({i + 1}) Not played: {reason}." for i, reason in enumerate(reasons)]
    return text + ("\n\n" + "\n".join(f"- {note}" for note in notes) if notes else "")


if __name__ == "__main__":
    main()
