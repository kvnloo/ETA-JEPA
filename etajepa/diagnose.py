"""Checks of a trained world model against the true state of the worlds: `python -m etajepa.diagnose l1`.

Everything here is privileged. It reads the states that the training data records next to its frames, and the exact
solution of the level. It is for finding out why an agent fails, and nothing in it trains a model or plans for one.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from wmaudit import rollout
from wmaudit.benchmarks import GRID9_FAR
from wmaudit.benchmarks.grid9 import Grid9

from etajepa.data import LEVELS, episodes
from etajepa.model import WorldModel, cut
from etajepa.plan import FLOOR, Graph
from etajepa.policy import Agent, Planner, Run
from etajepa.train import RUNS, encode, load

DEV_SEEDS = [1_000_000 + 1000 * run for run in range(4)]  # Far from the seeds of the audit and of published results.


def labels(level: str, states: np.ndarray) -> np.ndarray:
    """(...,) the true joint state of each frame, numbered as in `wmaudit.benchmarks.grid9.dynamics`.

    Without L5's wind, which a frame does not show.
    """
    agent = (states[..., 0] * 9 + states[..., 1]).astype(int)
    return agent * 81 + (states[..., 2] * 9 + states[..., 3]).astype(int) if level == "l3" else agent


def separation(latent: torch.Tensor, label: np.ndarray, near: float) -> dict[str, float]:
    """How well latent states tell true states apart: the spread within a state against the gap between states."""
    known, index = np.unique(label, return_inverse=True)
    index = torch.from_numpy(index).to(latent.device)
    centres = torch.zeros(len(known), latent.shape[1], device=latent.device).index_add_(0, index, latent)
    centres /= torch.bincount(index, minlength=len(known))[:, None]
    spread = (latent - centres[index]).norm(dim=1)
    gaps = torch.cdist(centres, centres)
    gaps.fill_diagonal_(float("inf"))
    return {
        "states": len(known),
        "std of a dimension": latent.std(0).mean().item(),
        "largest spread": spread.max().item(),
        "mean spread": spread.mean().item(),
        "share of frames farther than `near` from their state": (spread >= near).float().mean().item(),
        "smallest gap": gaps.min().item(),
        "median nearest gap": gaps.min(1).values.median().item(),
        "pairs of states closer than twice `near`": int((gaps < 2 * near).sum().item() // 2),
    }


@torch.no_grad()
def prediction(model: WorldModel, latent: torch.Tensor, actions: torch.Tensor) -> dict[str, float]:
    """How far the predictor's hypotheses are from the recorded next states: (E, T, D) latents, (E, T, A) actions."""
    now, after = latent[:, :-1].flatten(0, 1), latent[:, 1:].flatten(0, 1)
    hypotheses, log_probability = model.predictor(now, actions[:, :-1].flatten(0, 1))
    errors = (hypotheses - after[:, None]).norm(dim=-1)  # (N, M)
    closest = errors.min(1)
    likely = (log_probability.exp() * (errors < model.near)).sum(1)  # The probability given to what happened.
    return {
        "median error of the closest hypothesis": closest.values.median().item(),
        "99th percentile": closest.values.quantile(0.99).item(),
        "largest": closest.values.max().item(),
        "share within `near`": (closest.values < model.near).float().mean().item(),
        "mean probability given to what happened": likely.mean().item(),
        "share of steps given under 5%": (likely < 0.05).float().mean().item(),
    }


def fit(model: WorldModel, latent: torch.Tensor, actions: torch.Tensor, enough: int = 20) -> dict[str, float]:
    """What the planner's graph says about the states of the training data, against what the data shows.

    This one needs no true states: it compares the model with the frames that it was trained on.

    Args:
        latent: (E, T, D) the latent states of the training frames.
        actions: (E, T, A) the actions taken at them.
        enough: A state and move seen this often should have shown each of its outcomes.
    """
    graph = Graph(model)
    known = graph.count
    graph.ask(np.arange(known))
    imagined = graph.count - known
    node = graph.find(latent.flatten(0, 1).cpu().numpy()).reshape(latent.shape[:2])
    move = (actions[:, :, None].cpu() - model.moves.cpu()).square().sum(-1).argmin(-1).numpy()
    before, taken, after = node[:, :-1].ravel(), move[:, :-1].ravel(), node[:, 1:].ravel()
    given = (graph.chance[before, taken] * (graph.after[before, taken] == after[:, None])).sum(1)
    pair = before * len(model.moves) + taken
    often = np.bincount(pair, minlength=known * len(model.moves)).reshape(known, -1) >= enough
    said = graph.after[:known] * (known * len(model.moves)) + np.arange(known * len(model.moves)).reshape(known, -1, 1)
    happened = np.isin(said, after * (known * len(model.moves)) + pair)
    invented = (graph.chance[:known] * ~happened * (graph.after[:known] >= 0)).sum(-1)  # (K, N)
    return {
        "states that the predictor imagines next to those of the training data": imagined,
        "share of moves that lead to one": (graph.after[:known] >= known).any(-1).mean(),
        "mean probability given to what happened": given.mean(),
        "share of steps given none": (given == 0).mean(),
        "mean probability given to what never happened, for moves seen often": invented[often].mean(),
        "share of those moves where it is above the floor": (invented[often] > FLOOR).mean(),
    }


def belief(agent: Agent, level: str, far: bool, seed: int = DEV_SEEDS[0], tasks: int = 50) -> dict[str, float]:
    """The chance of success that the planner expects at the start of each task, against the exact one."""
    bench = Grid9(level, seed, tasks, far)
    bench.reset()
    run = Run(agent, bench.tasks.goal_frames(), np.random.default_rng(0))
    starts = [run.node(task, state) for task, state in enumerate(agent.encode(bench.tasks.render()))]
    plans = [graph.plan(start, goal, bench.budget) for graph, start, goal in zip(run.graphs, starts, run.goals)]
    expected = np.array([plan.within[-1, 0] for plan in plans])
    exact = bench.exact(best=True)
    return {
        "expected": expected.mean(),
        "exact": exact.mean(),
        "mean difference": np.abs(expected - exact).mean(),
        "largest": np.abs(expected - exact).max(),
        "states in the largest plan": max(len(plan.nodes) for plan in plans),
    }


def success(agent: Agent, level: str, far: bool, seeds: list[int] = DEV_SEEDS, tasks: int = 50) -> tuple[int, int]:
    """Tasks solved and tasks tried on fresh tasks of the development seeds."""
    solved = [rollout(Grid9(level, seed, tasks, far), Planner(agent, seed)).sum() for seed in seeds]
    return int(sum(solved)), tasks * len(seeds)


def show(title: str, numbers: dict[str, float]) -> None:
    print(title + ": " + ", ".join(f"{name} {value:.4g}" for name, value in numbers.items()), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Check a trained world model against the true state of its level.")
    parser.add_argument("level", choices=LEVELS)
    parser.add_argument("--name", default=None)
    parser.add_argument("--skip-tasks", action="store_true")
    args = parser.parse_args(argv)
    model = load(RUNS / f"{args.name or args.level}.pt")
    data = episodes(args.level)
    latent = encode(model, cut(torch.from_numpy(data.frames).permute(0, 1, 4, 2, 3)))
    print(f"near {model.near.item():.4g}, {len(model.known)} states in the training data")
    show("separation", separation(latent.flatten(0, 1), labels(args.level, data.states).ravel(), model.near.item()))
    show("prediction", prediction(model, latent, torch.from_numpy(data.actions)))
    show("fit", fit(model, latent, torch.from_numpy(data.actions)))
    if args.skip_tasks:
        return
    agent = Agent(model)
    imagined = agent.graph.count - len(model.known)
    print(f"the graph has {agent.graph.count} states, {imagined} of them imagined; closed: {agent.closed}", flush=True)
    for far in (False, True) if args.level in GRID9_FAR else (False,):
        goals = "distant goals" if far else "default goals"
        show(f"{goals}, belief", belief(agent, args.level, far))
        started = time.time()
        solved, tried = success(agent, args.level, far)
        print(f"{goals}: {solved} of {tried} ({time.time() - started:.0f} s)")


if __name__ == "__main__":
    main()
