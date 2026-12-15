"""Grid9's published training data, rebuilt with CleanJepa's generator and seeds, frames included.

wmaudit's adapter rebuilds the same episodes but keeps only a thumbnail of each frame. A model that learns from pixels
needs the frames, so this keeps them: 933 MB per level in memory, 30 to 100 MB compressed in `CACHE`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from wmaudit.benchmarks.cleanjepa_grid9.grid9_env import ACTION_VECS, Grid9Env
from wmaudit.benchmarks.grid9 import DATA_SEEDS, EPISODES, FRAMES

CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "etajepa"
LEVELS = tuple(DATA_SEEDS)
MOVES = ACTION_VECS  # (5, 2) the distinct actions in the data: stay, up, down, left, right as (rows, columns).


@dataclass(frozen=True)
class Episodes:
    """E recorded episodes of T frames each.

    Attributes:
        frames: (E, T, 72, 72, 3) uint8.
        actions: (E, T, 2) float32, the action taken at each frame. The last one of an episode was never carried out.
        states: (E, T, 6) float32, the true state. For diagnostics only: no model may train on it or plan with it.
    """

    frames: np.ndarray
    actions: np.ndarray
    states: np.ndarray


def episodes(level: str) -> Episodes:
    """The training data of a level, from the cache or from the generator (a minute per level)."""
    path = CACHE / f"grid9-{level}.npz"
    if not path.exists():
        generated = generate(level)
        CACHE.mkdir(parents=True, exist_ok=True)
        unfinished = path.with_name("unfinished-" + path.name)
        np.savez_compressed(unfinished, frames=generated.frames, actions=generated.actions, states=generated.states)
        unfinished.replace(path)
    with np.load(path) as data:
        return Episodes(data["frames"], data["actions"], data["states"])


def generate(level: str) -> Episodes:
    """The loop of CleanJepa's `gen_grid9_datasets.py`, as in `wmaudit.benchmarks.grid9.training_data`."""
    env = Grid9Env(level, DATA_SEEDS[level])
    frames = np.empty((EPISODES, FRAMES, 72, 72, 3), np.uint8)
    actions = np.empty((EPISODES, FRAMES, 2), np.float32)
    states = np.empty((EPISODES, FRAMES, 6), np.float32)
    for episode in range(EPISODES):
        frame, state = env.reset()
        for t in range(FRAMES):
            move = env.sample_behavior_action()
            frames[episode, t], actions[episode, t], states[episode, t] = frame, ACTION_VECS[move], state
            if t + 1 < FRAMES:
                frame, state = env.step(move)
    return Episodes(frames, actions, states)
