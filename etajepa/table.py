"""A reference that learns nothing: a table of the training frames, planned on like the agent's graph.

wmaudit's first lookups copy recorded pieces of episodes. This remembers more: which frame each recorded move led to,
from every frame. Where the frames of a level repeat exactly, that is a complete model of the level, and dynamic
programming on it needs no encoder and no predictor. So what the table does not solve is what a world model has to
learn.

Since its version 0.3.0, wmaudit has a lookup of this kind too (`wmaudit.PlanningLookup`, "lookup with planning" in its
reports), and `evaluate.py` sets the two side by side. The table stays: it picks its moves as the agent does, and it
also remembers the mazes of `mazes.py`, which are no benchmark of wmaudit's.
"""

from __future__ import annotations

import numpy as np
import torch

from etajepa.data import MOVES, Episodes, episodes
from etajepa.plan import SURE, Plan


class Table:
    """No learning at all: the distinct frames of the training data are the states, and the moves recorded between
    them say where each move leads and how often. The moves are chosen as the agent chooses them, by the chance to
    arrive in time. A task gets random moves while its frame or its goal is not among the training frames.

    This is what memory can do with the planner's dynamic programming. Where frames repeat exactly it needs no encoder
    and no predictor, so what it does not solve is what the world model had to learn.

    Args:
        level: The level whose training data to remember.
        data: Other episodes to remember instead (see `mazes.py`).
    """

    def __init__(self, level: str, data: Episodes | None = None):
        data = data or episodes(level)
        self.rng = np.random.default_rng(4)
        self.weights = np.random.default_rng(0).integers(1, 2**62, data.frames[0, 0].size, dtype=np.uint64)
        self.known, state = np.unique(self.code(data.frames.reshape(-1, *data.frames.shape[2:])), return_inverse=True)
        state = state.reshape(data.actions.shape[:2])
        move = (data.actions[:, :, None] == MOVES).all(-1).argmax(-1)  # (E, T)
        steps = np.stack([state[:, :-1].ravel(), move[:, :-1].ravel(), state[:, 1:].ravel()], 1)
        outcome, count = np.unique(steps, axis=0, return_counts=True)  # Sorted by state, then move, then next state.
        pair = outcome[:, 0] * len(MOVES) + outcome[:, 1]
        rank = np.arange(len(pair)) - np.searchsorted(pair, pair)  # Among the outcomes of the same state and move.
        self.after = np.full((len(self.known), len(MOVES), rank.max() + 1), -1)
        self.chance = np.zeros(self.after.shape, np.float32)
        self.after[outcome[:, 0], outcome[:, 1], rank] = outcome[:, 2]
        self.chance[outcome[:, 0], outcome[:, 1], rank] = count / np.bincount(pair, count)[pair]

    def code(self, frames: np.ndarray) -> np.ndarray:
        """(N, H, W, 3) uint8 -> (N,) a number for each frame, the same for the same pixels."""
        parts = np.array_split(frames, max(1, len(frames) // 1000))  # A frame takes 124 KB as 64-bit numbers.
        return np.concatenate([(part.reshape(len(part), -1).astype(np.uint64) * self.weights).sum(1) for part in parts])

    def state(self, frames: torch.Tensor) -> np.ndarray:
        """(B, 3, H, W) uint8 frames -> (B,) the state of each, or -1 if it is not among the training frames."""
        codes = self.code(frames.permute(0, 2, 3, 1).numpy())
        index = np.searchsorted(self.known, codes).clip(max=len(self.known) - 1)
        return np.where(self.known[index] == codes, index, -1)

    def start(self, bench) -> None:
        self.plans = [
            None if goal < 0 else self.solve(goal, bench.budget) for goal in self.state(bench.tasks.goal_frames())
        ]

    def solve(self, goal: int, horizon: int) -> Plan:
        """The chance to arrive at a state within k steps from every state, as in `plan.Graph.solve`."""
        nodes = np.arange(len(self.known))
        within = np.zeros((horizon + 1, len(nodes)), np.float32)
        within[0] = nodes == goal
        for k in range(1, horizon + 1):
            ahead = (self.chance * np.where(self.after >= 0, within[k - 1][self.after], 0)).sum(-1)  # (S, N)
            within[k] = np.maximum(within[0], ahead.max(1))
        return Plan(nodes, nodes, self.after, self.chance, within)

    def act(self, bench, active: np.ndarray, steps_left: int) -> np.ndarray:
        states = self.state(bench.tasks.render())
        actions = MOVES[self.rng.integers(len(MOVES), size=len(states))]
        for task in np.flatnonzero(active & (states >= 0)):
            if self.plans[task] is not None:
                chances = self.plans[task].moves(states[task], steps_left)  # (k, N)
                sooner = np.where(chances[-1] >= chances[-1].max() - SURE, chances.sum(0), -np.inf)
                actions[task] = MOVES[self.rng.choice(np.flatnonzero(sooner >= sooner.max() - SURE))]
        return actions
