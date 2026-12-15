"""The table of the training frames, on levels whose rules are known: it holds every state and what each move does."""

import numpy as np
import pytest
import torch
from wmaudit import rollout
from wmaudit.benchmarks.grid9 import Grid9, dynamics

from etajepa.data import MOVES, episodes
from etajepa.table import Table

SEED = 1_000_000  # Tasks of a development seed.


@pytest.fixture(scope="module")
def empty() -> Table:
    return Table("l0")


def test_every_cell_of_the_empty_board_is_a_state(empty):
    assert len(empty.known) == 81
    assert empty.after.shape == (81, len(MOVES), 1)  # Nothing is random there: one outcome per move.
    assert (empty.after >= 0).all() and (empty.chance == 1).all()


def test_the_recorded_moves_are_the_rules_of_the_empty_board(empty):
    data = episodes("l0")
    frames = torch.from_numpy(data.frames[0]).permute(0, 3, 1, 2)
    cell = (data.states[0, :, :2] @ np.array([9, 1])).astype(int)  # The true cell of each frame, to check with.
    state = empty.state(frames)
    of_cell = np.full(81, -1)
    of_cell[cell] = state
    assert (of_cell[cell] == state).all()  # Frames of the same cell are the same state.
    seen = np.flatnonzero(of_cell >= 0)
    _, ((_, rules),) = dynamics("l0")  # (81, 5) the cell that each move leads to.
    for move in range(len(MOVES)):
        after = empty.after[of_cell[seen], move, 0]
        known = of_cell[rules[seen, move]] >= 0  # Only cells that this episode visits have a known state here.
        assert (after[known] == of_cell[rules[seen, move]][known]).all()


def test_a_frame_that_was_never_recorded_has_no_state(empty):
    frames = torch.from_numpy(episodes("l0").frames[0, :2]).permute(0, 3, 1, 2).clone()
    frames[1, :, 0, 0] += 1  # One pixel differs.
    assert empty.state(frames).tolist() == [empty.state(frames[:1])[0], -1]


@pytest.mark.parametrize("level", ["l0", "l4"])
def test_chances_of_arriving_are_close_to_the_exact_ones(level):
    """With slips, the table has counted how often each move went where, so its chances are estimates."""
    table, bench = Table(level), Grid9(level, SEED, tasks=20)
    exact = bench.exact(best=True)
    table.start(bench)
    start = table.state(bench.tasks.render())
    assert (start >= 0).all() and all(plan is not None for plan in table.plans)
    chance = np.array([plan.within[bench.budget, state] for plan, state in zip(table.plans, start)])
    assert np.abs(chance - exact).max() < (1e-6 if level == "l0" else 0.02)
    if level == "l0":
        assert rollout(bench, table).all()


def test_frames_that_never_repeat_leave_nothing_to_plan_on():
    """In L2 the background flickers, so no frame of a task is among the training frames."""
    table, bench = Table("l2"), Grid9("l2", SEED, tasks=5)
    assert len(table.known) == 60_000
    bench.reset()
    table.start(bench)
    assert table.plans == [None] * 5 and (table.state(bench.tasks.render()) == -1).all()
