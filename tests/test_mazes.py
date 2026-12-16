"""Mazes with their doors in other rows: what no encoder of this kind can show of them, and what the audited model of
L1 does when its doors have moved."""

import json

import numpy as np
import pytest
import torch
from wmaudit.benchmarks.cleanjepa_grid9.grid9_env import L1_WALLS

from etajepa.data import Episodes
from etajepa.evaluate import RESULTS
from etajepa.mazes import (
    DEV,
    HELD,
    MOVED,
    OTHERS,
    PLAYED,
    TRAINED,
    apart,
    draw,
    lists,
    maze,
    moves_to,
    record,
    score,
    split,
    summary,
)
from etajepa.model import Encoder
from etajepa.policy import Agent
from etajepa.table import Table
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


def test_tasks_in_a_turned_maze_change_rooms_from_row_to_row():
    tasks = draw("l1", [(1, 7)], 50, seed=1, turned=True)
    assert all((env.walls == maze(TRAINED).T).all() for env in tasks.worlds)
    starts = [tuple(env.agent) for env in tasks.worlds]
    for (start, _), (goal, _), through in zip(starts, tasks.goals, tasks.through):
        same_room = any(low <= start <= high and low <= goal <= high for low, high in ((0, 2), (4, 4), (6, 8)))
        assert through == (not same_room)


def test_a_table_of_training_frames_plays_in_the_maze_that_it_remembers_and_in_no_other():
    frames, actions = record(np.array([TRAINED]), np.random.default_rng(0), episodes=150)
    table = Table("l1", Episodes(frames, actions, np.empty(0)))
    assert len(table.known) == 65  # The agent was in every free cell of the maze, and nothing else changes.
    known = score(table, draw("l1", [TRAINED], 60, seed=3))
    assert all(count["solved"] == count["tasks"] for count in known.values())
    moved = draw("l1", [(3, 7)], 60, seed=3)
    assert (table.state(moved.goal_frames) == -1).all()  # No frame of another maze is in the table.
    door = score(table, moved)["through a door"]
    assert door["solved"] < door["tasks"] // 4  # It moves at random.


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


def counts(door: int, room: int = 10) -> dict:
    """Counts as `score` gives them: this many of 20 tasks through a door solved, and of 10 within a room."""
    best = {"can be solved": 19, "moves into a wall, per task": 20 - door}
    return {"through a door": {"solved": door, "tasks": 20, **best}, "within a room": {"solved": room, "tasks": 10}}


def test_the_summary_has_a_table_for_each_part_that_was_run():
    results = {
        "doors moved": {"l1": {title: counts(1) for title in MOVED}},
        "encoder": {"an encoder": {rows: 0.25 for rows in OTHERS}},
    }
    assert summary(results).count("\n## ") == 2  # The part that takes training is left out.
    plain = {PLAYED[0]: counts(2), PLAYED[1]: counts(3)}
    results["many mazes"] = {"training seed": 0, "mazes shown": 60, "states found": 81, "true states": 3900, **plain}
    text = summary(results)
    assert text.count("\n## ") == 3
    assert "| L1 | both doors moved | 10 of 10 | 1 of 20 | 19 of 20 | 19.0 |" in text
    assert "| An encoder | 0.250000 | 0.250000 | 0.250000 | 0.250000 |" in text
    assert "It finds 81 states, where the mazes have 3,900." in text
    assert "| Mazes that it was not shown | 10 of 10 | 3 of 20 | 19 of 20 | 17.0 |" in text


def test_the_recorded_summary_is_that_of_the_recorded_results():
    results = json.loads((RESULTS / "mazes.json").read_text())
    assert (RESULTS / "mazes.md").read_text() == summary(results)


def test_the_mazes_set_aside_are_none_of_those_never_shown():
    shown, held, _ = split(False)
    assert (len(shown), len(held)) == (81 - HELD, HELD)
    assert len({*map(tuple, shown.tolist()), *map(tuple, held.tolist())}) == 81  # Every pair of door rows, once.
    # The mazes never shown are new pairs of door rows. Each row of either door was shown with other rows of the other.
    assert all(set(shown[:, wall].tolist()) == set(range(9)) for wall in (0, 1))
    trained_on, aside, _ = split(True)
    assert (trained_on == shown[:-DEV]).all() and (aside == shown[-DEV:]).all()
    assert all(set(trained_on[:, wall].tolist()) == set(range(9)) for wall in (0, 1))


def test_every_player_gets_the_same_tasks_in_worlds_of_its_own():
    drawn = lists(True, 12)
    assert list(drawn) == list(PLAYED)
    shown, aside, _ = split(True)
    for mazes, tasks in zip((shown, aside), drawn.values()):
        first, again = tasks(), tasks()
        assert (first.goals == again.goals).all() and (first.through == again.through).all()
        assert all(
            (a.agent == b.agent).all() and (a.walls == b.walls).all() for a, b in zip(first.worlds, again.worlds)
        )
        assert not {id(env) for env in first.worlds} & {id(env) for env in again.worlds}
        allowed = [maze(tuple(doors)) for doors in mazes.tolist()]
        assert all(any((env.walls == walls).all() for walls in allowed) for env in first.worlds)
