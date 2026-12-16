"""The model with a map: what a map shows of a maze, which files the model has, and which tasks it is given."""

import json

import numpy as np
import pytest
import torch

from etajepa.data import Episodes
from etajepa.evaluate import RESULTS
from etajepa.maps import (
    FURTHEST,
    GIVEN,
    MAPPED,
    PLAIN,
    SHAPES,
    TABLE,
    WHOLE,
    compare,
    displaced,
    everything,
    kept,
    main,
    plain,
    remembered,
    same_encoder,
    summary,
)
from etajepa.mazes import BUDGET, MOVED, PLAYED, TRAINED, draw, everywhere, images, lists, maze, record, split, world
from etajepa.model import Map, cut
from etajepa.table import Table
from etajepa.train import RUNS, load


def test_mazes_of_other_shapes_have_their_walls_elsewhere():
    apart = maze((1, 7), **SHAPES["walls in columns 2 and 6"])
    assert apart[:, 2].tolist() == [True, False] + [True] * 7 and apart[:, 6].tolist() == [True] * 7 + [False, True]
    assert apart.sum() == 16  # Nothing else is a wall.
    turned = maze((1, 7), **SHAPES["walls in rows 3 and 5"])
    assert (turned == maze(TRAINED).T).all() and turned[3].tolist() == [True, False] + [True] * 7
    one = maze((2,), **SHAPES["one wall, in column 4"])
    assert one.sum() == 8 and one[:, 4].tolist() == [True, True, False] + [True] * 6


@pytest.mark.parametrize("seed", range(3))
def test_any_map_tells_those_mazes_apart_where_their_doors_are(seed):
    torch.manual_seed(seed)
    describe = Map().eval()
    with torch.no_grad():
        trained, swapped = (describe(cut(everywhere(doors))) for doors in (TRAINED, (7, 1)))
    assert trained.shape == (63, 81, 5) and (trained[..., -1] == 1).all()
    differ = (trained - swapped).abs().amax(-1)  # (63, 81) for the agent in each cell, at each patch.
    doors = torch.zeros(81, dtype=torch.bool)
    doors[[9 * 1 + 3, 9 * 7 + 5, 9 * 7 + 3, 9 * 1 + 5]] = True  # A door in one maze, a wall in the other.
    assert differ[:, doors].min() > 1e-3 and differ[:, ~doors].max() < 1e-5


def test_a_model_with_another_encoder_is_told_apart():
    model, other = load(RUNS / "l1.pt"), load(RUNS / "l1.pt")
    assert same_encoder(model, other)
    with torch.no_grad():
        other.predictor.carry.weight += 1  # The predictor may differ: a model with a map has another one.
    assert same_encoder(model, other)
    with torch.no_grad():
        other.basis[0, 0] += 1e-3
    assert not same_encoder(model, other)
    assert not same_encoder(model, load(RUNS / "l2.pt"))


def test_its_models_are_kept_apart_from_those_of_the_other_scripts():
    assert plain(0) == GIVEN == RUNS / "mazes-0.pt"  # The model that `mazes.py --train` wrote, which this only reads.
    written = [kept(0), kept(3), kept(0, "whole-", dev=True), kept(0, dev=True), plain(0, dev=True), plain(3)]
    assert len(set(written)) == len(written)
    assert all(path.parent == RUNS and path.name.startswith("maps-") for path in written)


def test_the_command_does_not_train_the_model_of_the_other_script_again(capsys):
    with pytest.raises(SystemExit):
        main(["--more", "0"])
    assert "mazes-0.pt" in capsys.readouterr().err


def test_the_command_measures_only_models_that_are_there(capsys):
    with pytest.raises(SystemExit):
        main(["--states", "77"])
    assert "maps-plain-77.pt is missing" in capsys.readouterr().err


def test_the_lists_of_tasks_are_those_of_the_other_script_and_mazes_of_other_shapes():
    drawn = everything(15)
    doors = [f"the maze with doors in rows {a} and {b}" for a, b in MOVED.values()]
    assert list(drawn) == [*PLAYED, *doors, *SHAPES]
    theirs, mine = draw("l1", [MOVED["both doors moved"]], 15, seed=3), drawn[doors[2]]()  # As `mazes.doors_moved`.
    assert (theirs.goals == mine.goals).all() and (theirs.goal_frames == mine.goal_frames).all()
    assert all((a.agent == b.agent).all() and (a.walls == b.walls).all() for a, b in zip(theirs.worlds, mine.worlds))
    for title, columns in (("walls in columns 2 and 6", [2, 6]), ("one wall, in column 4", [4])):
        for env in drawn[title]().worlds:
            assert (env.walls.sum(0) == np.where(np.isin(np.arange(9), columns), 8, 0)).all()  # A door in each wall.
    turned = drawn["walls in rows 3 and 5"]()
    assert all((env.walls.sum(1) == np.where(np.isin(np.arange(9), [3, 5]), 8, 0)).all() for env in turned.worlds)
    assert len({env.walls.tobytes() for env in turned.worlds}) > 10  # With doors anywhere.


def test_a_table_and_a_model_play_the_same_tasks():
    frames, actions = record(np.array([TRAINED]), np.random.default_rng(0), episodes=150)
    players = {PLAIN: load(RUNS / "l1.pt"), TABLE: Table("l1", Episodes(frames, actions, np.empty(0)))}
    drawn = {"known": lambda: draw("l1", [TRAINED], 40, seed=3), "moved": lambda: draw("l1", [(7, 1)], 40, seed=3)}
    results = compare(players, drawn)
    assert list(results) == ["known", "moved"] and all(list(counts) == [PLAIN, TABLE] for counts in results.values())
    for name in players:  # Both know the maze of L1 and no other. The second player starts where the first did.
        assert all(count["solved"] == count["tasks"] for count in results["known"][name].values())
        door = results["moved"][name]["through a door"]
        assert door["solved"] < door["tasks"] // 4 and door["can be solved"] == door["tasks"] > 20
    for counts in results.values():
        assert all(counts[PLAIN][kind]["tasks"] == counts[TABLE][kind]["tasks"] for kind in counts[PLAIN])


def counts(door: int, room: int = 10) -> dict:
    """Counts as `mazes.score` gives them: this many of 20 tasks through a door solved, and of 10 within a room."""
    best = {"can be solved": 19, "moves into a wall, per task": 20 - door}
    return {"through a door": {"solved": door, "tasks": 20, **best}, "within a room": {"solved": room, "tasks": 10}}


def run(places: list[str], players: dict[str, int], keypoints: int = 1) -> dict:
    """A run as `maps.played` gives it, in which each player solves this many of 20 tasks through a door."""
    tasks = {where: {name: counts(door) for name, door in players.items()} for where in places}
    return {
        "training seed": 0,
        "mazes shown": 60,
        "keypoints": keypoints,
        "shown": ["the maze of a test"],
        "tasks": tasks,
    }


def test_the_summary_has_a_table_for_each_part_that_was_run():
    doors = [f"the maze with doors in rows {a} and {b}" for a, b in MOVED.values()]
    development = {"development": {"2": run(list(PLAYED), {PLAIN: 2, WHOLE: 3, MAPPED: 18}) | {"mazes shown": 45}}}
    text = summary(development)
    assert text.count("\n## ") == 1 and "## Development" in text  # A part that was not run is left out.
    assert "trained on 45 of the other 60 mazes, and played in those and in the 15 set aside" in text
    assert "| 2 | The 15 mazes set aside | The model with a map | 10 of 10 | 18 of 20 | 19 of 20 | 2.0 |" in text
    assert "| 2 | The 45 mazes that it was shown | With the whole map | 10 of 10 | 3 of 20 | 19 of 20 | 17.0 |" in text
    moved = {"tasks": 30, "moved beyond the threshold": 4, FURTHEST: 0.5}
    results = {
        "played": run([*PLAYED, *doors, *SHAPES], {PLAIN: 2, MAPPED: 18, TABLE: 5}),
        "other seeds": {"7": run([*PLAYED, *doors, *SHAPES], {PLAIN: 1, MAPPED: 17}, keypoints=2)},
        "latent states": {"7": {where: moved for where in [*PLAYED, *doors, *SHAPES]}},
        **development,
    }
    text = summary(results)
    assert text.count("\n## ") == 6
    assert "| 7 | Walls in rows 3 and 5 | 30 | 4 | 0.50 |" in text and "| 7 | The maze with doors" not in text
    assert "the map around the keypoint that the latent state moves. 60 of the 81 pairs" in text
    assert "and the other 21 never" in text
    assert "| Mazes that it was not shown | The model without a map | 10 of 10 | 2 of 20 | 19 of 20 | 18.0 |" in text
    assert "| Mazes that it was not shown | The model with a map | 10 of 10 | 18 of 20 | 19 of 20 | 2.0 |" in text
    assert "| Mazes that it was not shown | The table | 10 of 10 | 5 of 20 | 19 of 20 | 15.0 |" in text
    assert "Among the mazes shown in training: the maze of a test." in text
    assert (
        "| The maze with doors in rows 7 and 1 | The model with a map | 10 of 10 | 18 of 20 | 19 of 20 | 2.0 |" in text
    )
    assert "| One wall, in column 4 | The table | 10 of 10 | 5 of 20 | 19 of 20 | 15.0 |" in text
    assert "the map around the 2 keypoints (seed 7)." in text
    assert "| 7 | Walls in rows 3 and 5 | The model with a map | 10 of 10 | 17 of 20 | 19 of 20 | 3.0 |" in text
    assert "| 7 | The maze with doors" not in text  # The other seeds have a row for each kind of maze only.


RECORDED = RESULTS / "maps.json"
both_models = pytest.mark.skipif(not (GIVEN.exists() and kept(0).exists()), reason="needs the models of 60 mazes")


def test_the_recorded_summary_is_that_of_the_recorded_results():
    assert (RESULTS / "maps.md").read_text() == summary(json.loads(RECORDED.read_text()))


def test_the_model_without_a_map_solved_what_the_other_script_recorded():
    mine = json.loads(RECORDED.read_text())["played"]["tasks"]
    theirs = json.loads((RESULTS / "mazes.json").read_text())
    for where in PLAYED:  # The same model on the same tasks, played again from its file.
        assert mine[where][PLAIN] == theirs["many mazes"][where]
    for title, (a, b) in MOVED.items():  # The tasks of the audited models: as many of each kind, as many to solve.
        audited, played = theirs["doors moved"]["l1"][title], mine[f"the maze with doors in rows {a} and {b}"]
        for name in played:
            for kind in audited:
                assert all(played[name][kind][key] == audited[kind][key] for key in ("tasks", "can be solved"))


def test_every_seed_played_the_same_tasks():
    recorded = json.loads(RECORDED.read_text())
    first = recorded["played"]["tasks"]
    for again in recorded["other seeds"].values():
        assert list(again["tasks"]) == list(first)
        for where, players in again["tasks"].items():
            assert list(players) == [PLAIN, MAPPED]
            for name in players:
                for kind in ("through a door", "within a room"):
                    theirs, mine = first[where][name][kind], players[name][kind]
                    assert all(mine[key] == theirs[key] for key in ("tasks", "can be solved"))


@both_models
def test_the_model_with_a_map_has_the_encoder_of_the_model_without():
    without, mapped = load(GIVEN), load(kept(0))
    assert same_encoder(mapped, without)
    assert "points" not in without.settings and mapped.settings["points"] == 1  # It looks around the agent.


@pytest.mark.skipif(not GIVEN.exists(), reason="needs the model of 60 mazes")
def test_walls_in_other_places_move_the_latent_states_and_doors_in_other_rows_do_not():
    moved = displaced(0, 60)
    assert list(moved) == list(everything(1))
    for where, counts in moved.items():  # With L1's walls, whatever their doors, and with walls in other columns.
        if where not in ("walls in rows 3 and 5", "one wall, in column 4"):
            assert counts == {"tasks": 60, "moved beyond the threshold": 0, FURTHEST: 0.0}
    across, one = moved["walls in rows 3 and 5"], moved["one wall, in column 4"]
    assert across["moved beyond the threshold"] > 0 and across[FURTHEST] > 0.5  # Beyond half a step, another state.
    assert one["moved beyond the threshold"] == 0 and 0.01 < one[FURTHEST] < 0.5
    recorded = json.loads(RECORDED.read_text())["latent states"]["0"]  # With the 200 tasks that were played.
    assert recorded["walls in rows 3 and 5"] == {"tasks": 200, "moved beyond the threshold": 9, FURTHEST: 0.59}


@both_models
def test_the_keypoint_of_the_model_with_a_map_is_where_the_agent_is():
    model = load(kept(0)).eval()
    back = model.predictor.back  # Reads the place of the keypoint off a latent state (see `train.keypoints`).
    for doors in split(False)[0].tolist():  # The 60 mazes that it was shown.
        env = world("l1", tuple(doors), 0)
        frames = np.stack([env.reset(state={"agent": tuple(cell)})[0] for cell in env.free_cells.tolist()])
        with torch.no_grad():
            places = model(images(frames)) @ back[:-1] + back[-1]  # (N, 2) a row and a column from -1 to 1.
        cells = torch.from_numpy(env.free_cells) / 4 - 1  # The patches are a quarter apart.
        assert places.shape == cells.shape and (places - cells).abs().max() < 1e-4 / 4  # A ten-thousandth of a patch.


def test_the_table_knows_the_mazes_that_it_was_shown_but_not_every_way_through_their_doors():
    table, known = remembered(), {}
    for where, drawn in lists(False, 200).items():
        tasks = drawn()
        start = table.state(images(np.stack([env.render() for env in tasks.worlds])))
        goal = table.state(tasks.goal_frames)
        both = (start >= 0) & (goal >= 0)  # Whether the first frame and the goal are among the training frames.
        linked = [task for task in np.flatnonzero(both) if table.solve(goal[task], BUDGET).within[-1, start[task]] > 0]
        door = tasks.through
        known[where] = int(door.sum()), int(both[door].sum()), int(door[linked].sum()), int(both[~door].sum())
    # Of the 118 tasks through a door: both frames of 113, and recorded moves from one to the other in time for 55.
    assert known[PLAYED[0]] == (118, 113, 55, 78)
    assert known[PLAYED[1]] == (117, 0, 0, 0)  # No frame of a maze that it was not shown.


@both_models
def test_the_model_with_a_map_finds_the_doors_of_a_maze_that_it_was_never_shown():
    doors = MOVED["one door moved by two cells"]
    assert list(doors) in split(False)[1].tolist()  # One of the 21 mazes.
    players = {PLAIN: load(GIVEN), MAPPED: load(kept(0))}
    played = compare(players, {"there": lambda: draw("l1", [doors], 60, seed=3)})["there"]
    without, mapped = played[PLAIN]["through a door"], played[MAPPED]["through a door"]
    assert mapped["can be solved"] == mapped["tasks"] > 30 and mapped["solved"] >= mapped["tasks"] - 1
    assert mapped["moves into a wall, per task"] < 1 and without["solved"] < without["tasks"] // 4
    assert all(counts["within a room"]["solved"] == counts["within a room"]["tasks"] for counts in played.values())
