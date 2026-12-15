"""Training end to end, on a small recording of the empty board: the agent then solves every task."""

import argparse
import math

import numpy as np
import pytest
import torch
from wmaudit import rollout
from wmaudit.benchmarks.cleanjepa_grid9.grid9_env import ACTION_VECS, Grid9Env
from wmaudit.benchmarks.grid9 import Grid9

from etajepa.model import WorldModel, cut
from etajepa.policy import Agent, Planner
from etajepa.train import LOST, TRIES, learn, measure, parse, refine, train


def recording(episodes: int = 150, frames: int = 40, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """(E, T, 3, 72, 72) uint8 frames of L0 and the (E, T, 2) actions taken at them."""
    env = Grid9Env("l0", seed)
    images = np.empty((episodes, frames, 72, 72, 3), np.uint8)
    actions = np.empty((episodes, frames, 2), np.float32)
    for episode in range(episodes):
        frame, _ = env.reset()
        for t in range(frames):
            move = env.sample_behavior_action()
            images[episode, t], actions[episode, t] = frame, ACTION_VECS[move]
            frame, _ = env.step(move)
    return torch.from_numpy(images).permute(0, 1, 4, 2, 3), torch.from_numpy(actions)


def settings(**changes) -> argparse.Namespace:
    args = parse(["l0"])
    for name, value in changes.items():
        setattr(args, name, value)
    return args


def test_an_agent_trained_on_frames_solves_the_empty_board():
    torch.manual_seed(0)
    frames, actions = recording()
    patches = cut(frames)
    args = settings(steps=300, batch=64, refine=1500, refine_batch=256)
    model = WorldModel(torch.from_numpy(ACTION_VECS))
    confusion = train(model, patches, actions, args)["confusion"]
    assert confusion < LOST * math.log(len(ACTION_VECS))  # The inverse model no longer guesses: `learn` keeps the run.
    states = measure(model, patches)
    assert len(model.known) == 81  # One latent state for each cell, without being told that there are cells.
    assert (model.basis != 0).any(0).sum() == 2  # And two directions: its row and its column.
    refine(model, states, actions, args)
    agent = Agent(model)
    bench = Grid9("l0", seed=11, tasks=40)
    assert rollout(bench, Planner(agent)).all()
    assert agent.graph.count == 81  # The predictor imagined no state that is not a cell.


def test_a_run_whose_inverse_model_still_guesses_is_started_over(monkeypatch):
    """`learn` goes by the loss of the inverse model alone. Here the first two runs end at the loss of guessing."""
    guessing, seeds = math.log(len(ACTION_VECS)), []

    def run(model, patches, actions, args) -> dict[str, float]:
        seeds.append(torch.initial_seed())  # The seed that the weights of this run were drawn with.
        return {"confusion": guessing if len(seeds) < 3 else 0.7 * guessing}

    monkeypatch.setattr("etajepa.train.train", run)
    frames, actions = recording(episodes=2, frames=6)
    model = learn(cut(frames), actions, settings(seed=5))
    assert isinstance(model, WorldModel) and seeds == [5, 1005, 2005]


def test_training_gives_up_when_no_run_finds_what_the_actions_move(monkeypatch):
    runs = []
    monkeypatch.setattr("etajepa.train.train", lambda *inputs: runs.append(1) or {"confusion": math.log(5)})
    frames, actions = recording(episodes=2, frames=6)
    with pytest.raises(RuntimeError, match="found nothing"):
        learn(cut(frames), actions, settings())
    assert len(runs) == TRIES
