"""Mazes with their doors in other rows: what no encoder of this kind can show of them, and what the audited model of
L1 does when its doors have moved."""

import pytest
import torch
from wmaudit.benchmarks.cleanjepa_grid9.grid9_env import L1_WALLS

from etajepa.mazes import MOVED, TRAINED, apart, draw, maze, moves_to, score
from etajepa.model import Encoder
from etajepa.policy import Agent
from etajepa.train import RUNS, load


def test_the_trained_maze_is_that_of_l1():
    assert (maze(TRAINED) == L1_WALLS).all()
    assert maze((7, 1)).sum() == L1_WALLS.sum() and not (maze((7, 1)) == L1_WALLS).all()


def test_the_way_to_the_other_side_leads_through_both_doors():
    # From the top left corner to the top right one: 4 moves to the first door, 8 to the second, 10 to the corner.
    assert moves_to(maze(TRAINED), (0, 8))[0, 0] == 22
    assert moves_to(maze((7, 1)), (0, 8))[0, 0] == 22  # 10 moves, then 8, then 4.
    assert moves_to(maze(TRAINED), (0, 8))[8, 0] == 28  # From the bottom left corner: 10, 8 and 10.
    assert moves_to(maze(TRAINED), (1, 7))[8, 0] == 26  # 10, 8 and 8: one more than Grid9's budget.
    walls = maze(TRAINED)
    walls[1, 3] = True  # Without the first door there is no way.
    assert moves_to(walls, (0, 8))[0, 0] == float("inf")


def test_tasks_through_a_door_are_those_that_change_rooms():
    tasks = draw("l1", [TRAINED], 50, seed=1)
    starts = [tuple(env.agent) for env in tasks.worlds]
    for (_, start), (_, goal), through in zip(starts, tasks.goals, tasks.through):
        same_room = any(low <= start <= high and low <= goal <= high for low, high in ((0, 2), (4, 4), (6, 8)))
        assert through == (not same_room)
    assert tasks.solvable[~tasks.through].all()  # No two cells of a room are more than 10 moves apart.
    assert tasks.solvable.sum() >= 45 and tasks.goal_frames.shape == (50, 3, 72, 72)


@pytest.mark.parametrize("seed", range(3))
def test_no_weights_tell_mazes_apart_whose_door_rows_have_the_same_sum(seed):
    torch.manual_seed(seed)
    encoder = Encoder().eval()
    # A detector reports a mean position, and the wall patches of these mazes have the same one.
    assert apart(encoder, (7, 1)) < 1e-4 and apart(encoder, (3, 5)) < 1e-4 and apart(encoder, (0, 8)) < 1e-4
    assert apart(encoder, (1, 3)) > 0.01  # Another sum moves the mean, and with it every latent state.
    assert apart(encoder, (8, 8)) == pytest.approx(2 * apart(encoder, (1, 3)), rel=1e-3)  # Twice as far.


def test_the_audited_model_of_l1_walks_into_the_wall_where_its_door_was():
    agent = Agent(load(RUNS / "l1.pt"))
    known = score(agent, draw("l1", [TRAINED], 60, seed=3))
    assert all(count["solved"] == count["tasks"] for count in known.values())
    moved = score(agent, draw("l1", [MOVED["both doors moved"]], 60, seed=3))
    room, door = moved["within a room"], moved["through a door"]
    assert room["solved"] == room["tasks"] > 10
    assert door["can be solved"] == door["tasks"] > 30 and door["solved"] <= door["tasks"] // 10
    assert door["moves into a wall, per task"] > 5
