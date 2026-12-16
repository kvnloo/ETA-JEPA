"""The planner with a model that knows the rules: its chances are then the exact ones, and it solves what can be
solved, by a shortest way."""

import numpy as np
import pytest
import torch
from wmaudit import rollout
from wmaudit.benchmarks.cleanjepa_grid9.grid9_env import ACTION_VECS
from wmaudit.benchmarks.grid9 import Grid9, dynamics, solve

from etajepa.policy import Agent, CleanJepaPolicy, Planner, Run

GRID = torch.tensor([9, 1])
BLUE = torch.tensor([38, 110, 235], dtype=torch.uint8)  # The agent.


class Exact:
    """A world model that knows a level of Grid9 whose state is the agent's cell: L0, L1 or L4.

    Its latent state is that cell, as (row, column), and its predictor applies the level's rules.
    """

    def __init__(self, level: str, hypotheses: int = 4):
        _, self.outcomes = dynamics(level)
        self.moves = torch.from_numpy(ACTION_VECS)
        self.near = torch.tensor(0.5)
        self.known = torch.cartesian_prod(torch.arange(9.0), torch.arange(9.0))
        self.settings = {"dim": 2, "hypotheses": hypotheses}

    def eval(self):
        return self

    def __call__(self, frames: torch.Tensor) -> torch.Tensor:
        """(B, 3, 72, 72) frames -> (B, 2) the cell of the only blue thing."""
        blue = (frames.permute(0, 2, 3, 1) == BLUE).all(-1)
        return torch.stack([blue.any(2).float().argmax(1) // 8, blue.any(1).float().argmax(1) // 8], 1)

    def predictor(self, states: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cell = states.round().long() @ GRID
        move = (actions[:, None] - self.moves).abs().sum(-1).argmin(1)
        after = torch.zeros(len(states), self.settings["hypotheses"], 2)
        chance = torch.zeros(len(states), self.settings["hypotheses"])
        for i, (probability, table) in enumerate(self.outcomes):
            landed = torch.from_numpy(table)[cell, move]
            after[:, i] = torch.stack([landed // 9, landed % 9], 1)
            chance[:, i] = probability
        after[:, len(self.outcomes) :] = after[:, :1]  # The other hypotheses repeat the first, with no chance.
        return after, chance.log()


@pytest.mark.parametrize("level", ["l0", "l1", "l4"])
@pytest.mark.parametrize("far", [False, True])
def test_chances_of_arriving_are_the_exact_ones(level, far):
    bench = Grid9(level, seed=3, tasks=4 if far else 30, far=far)
    bench.reset()
    agent = Agent(Exact(level))
    run = Run(agent, bench.tasks.goal_frames(), np.random.default_rng(0))
    starts = [run.node(task, state) for task, state in enumerate(agent.encode(bench.tasks.render()))]
    chances = [agent.graph.plan(start, goal, bench.budget).within[-1, 0] for start, goal in zip(starts, run.goals)]
    np.testing.assert_allclose(chances, bench.exact(best=True), atol=1e-5)
    assert agent.graph.count == 81  # The model imagines no state that is not a cell.


def test_shortest_way_on_the_empty_board():
    agent = Agent(Exact("l0"))
    start, goal = agent.graph.find(np.array([[0, 0], [2, 3]], np.float32), seen=True)
    plan = agent.graph.plan(start, goal, horizon=25)
    assert plan.sure
    assert plan.within[:, 0].tolist() == [0, 0, 0, 0, 0, 1]  # Five moves away, so the search stopped there.
    # Arriving within five moves takes a first move down or right. The moves are stay, up, down, left and right.
    assert plan.moves(0, steps_left=25)[-1].tolist() == [0, 0, 1, 0, 1]


def test_no_way_within_the_budget():
    agent = Agent(Exact("l0"))
    start, goal = agent.graph.find(np.array([[0, 0], [8, 8]], np.float32), seen=True)
    plan = agent.graph.plan(start, goal, horizon=15)
    assert not plan.sure
    assert plan.within[:, 0].max() == 0
    assert agent.graph.plan(start, goal, horizon=16).within[-1, 0] == 1


@pytest.mark.parametrize("level", ["l0", "l1"])
def test_solves_what_can_be_solved_by_a_shortest_way(level):
    """Through both loops: wmaudit's and CleanJepa's, which also counts the steps."""
    bench = Grid9(level, seed=5, tasks=30)
    agent = Agent(Exact(level))
    solved = rollout(bench, Planner(agent, seed=0))
    assert solved.all()
    theirs = bench.tasks.rollout(CleanJepaPolicy(agent, bench.budget), bench.budget)
    assert theirs["success"].all()
    bench.reset()
    within = solve(level, best=True)[:, bench._goal_index(), bench._state_index()]  # (budget + 1, B)
    np.testing.assert_array_equal(theirs["steps"].numpy(), (within < 1).sum(0))


def test_with_slips_the_planner_does_as_well_as_the_exact_solver():
    """On L4 a move slips half the time, so success is a matter of chance: compare the rates over many tasks."""
    bench = Grid9("l4", seed=7, tasks=400)
    solved = rollout(bench, Planner(Agent(Exact("l4")), seed=0))
    exact = bench.exact(best=True)
    assert abs(solved.mean() - exact.mean()) < 3 * np.sqrt((exact * (1 - exact)).sum()) / len(exact) + 1e-9
    assert not solved[exact == 0].any()


def test_a_state_that_was_seen_replaces_one_that_was_imagined():
    agent = Agent(Exact("l0"))
    graph = agent.graph
    (imagined,) = graph.find(np.array([[20.0, 20.3]], np.float32))  # What a predictor might say: no cell.
    assert not graph.seen[imagined]
    graph.asked[imagined] = True
    (seen,) = graph.find(np.array([[20.0, 20.0]], np.float32), seen=True)
    assert seen == imagined and graph.seen[seen] and not graph.asked[seen]
    np.testing.assert_array_equal(graph.states[seen], [20, 20])


def frames(cells: list[tuple[int, int]]) -> torch.Tensor:
    """(N, 3, 72, 72) frames of a white board with the agent in each of these cells."""
    images = torch.full((len(cells), 3, 72, 72), 255, dtype=torch.uint8)
    for image, (row, column) in zip(images, cells):
        image[:, 8 * row : 8 * row + 8, 8 * column : 8 * column + 8] = BLUE[:, None, None]
    return images


def test_no_task_learns_from_the_frames_of_another():
    model = Exact("l0")
    model.known = model.known[:9]  # The training data showed the top row only.
    agent = Agent(model)
    assert not agent.closed and agent.graph.count == 18  # The predictor imagined the row below.
    before = agent.graph.copy()
    run = Run(agent, frames([(0, 4), (0, 5)]), np.random.default_rng(0))
    moves = run.act(frames([(4, 4), (0, 0)]), np.array([True, True]), steps_left=25)
    assert moves.tolist() == [[-1, 0], [0, 1]]  # Up from the middle, and right along the top row.
    mine, other = run.graphs
    assert mine.count > 18 and mine.seen[: mine.count].sum() == 10  # The first task saw the middle, and imagined on.
    assert other.seen[: other.count].sum() == 9 and other is not mine
    assert agent.graph.count == 18 and (agent.graph.states[:18] == before.states[:18]).all()
    assert (agent.graph.asked == before.asked).all() and (agent.graph.seen == before.seen).all()


def test_tasks_share_the_graph_while_nothing_is_new():
    agent = Agent(Exact("l0"))
    assert agent.closed and agent.graph.count == 81
    run = Run(agent, frames([(0, 4), (0, 5)]), np.random.default_rng(0))
    run.act(frames([(4, 4), (0, 0)]), np.array([True, True]), steps_left=25)
    assert run.graphs[0] is agent.graph and run.graphs[1] is agent.graph and agent.graph.count == 81


BLACK = torch.zeros(3, dtype=torch.uint8)


class Reader(Exact):
    """A world model that knows the rules of the empty board and reads the walls from a map of the frame, where a
    black patch is a wall: a move into one leaves the agent where it is."""

    def __init__(self):
        super().__init__("l0")
        self.encoder = type("Encoder", (), {"patch": 8})

    def map(self, patches: torch.Tensor) -> torch.Tensor:
        """(B, 81, 192) uint8 -> (B, 81, 1) whether each patch is black."""
        return (patches == 0).all(-1, keepdim=True).float()

    def predictor(self, states: torch.Tensor, actions: torch.Tensor, maps: torch.Tensor):
        after, log_chance = super().predictor(states, actions)
        wall = maps[torch.arange(len(states)), after[:, 0].round().long() @ GRID, 0] > 0
        after[wall] = states[wall, None]
        return after, log_chance


def walled(doors: tuple[int, int], cells: list[tuple[int, int]]) -> torch.Tensor:
    """(N, 3, 72, 72) frames of a board with black walls in columns 3 and 5, a door in each, and the agent."""
    images = frames(cells)
    for column, door in zip((3, 5), doors):
        for row in set(range(9)) - {door}:
            images[:, :, 8 * row : 8 * row + 8, 8 * column : 8 * column + 8] = BLACK[:, None, None]
    return images


def test_each_task_plans_in_the_maze_that_its_own_frame_shows():
    """Two tasks from the top left corner to the top right one, in mazes whose doors are in other rows. Each takes 22
    moves (see `test_mazes.py`), and with the map of the other maze neither way exists."""
    agent = Agent(Reader())
    assert agent.reads and not agent.closed and not agent.graph.asked.any()  # Nothing to plan with before a frame.
    mazes = [(1, 7), (7, 1)]
    run = Run(agent, torch.cat([walled(doors, [(0, 8)]) for doors in mazes]), np.random.default_rng(0))
    cells, took = [(0, 0), (0, 0)], [0, 0]
    for left in range(25, 0, -1):
        active = np.array([cell != (0, 8) for cell in cells])
        moves = run.act(torch.cat([walled(doors, [cell]) for doors, cell in zip(mazes, cells)]), active, left)
        for task in np.flatnonzero(active):
            row, column = cells[task][0] + int(moves[task, 0]), cells[task][1] + int(moves[task, 1])
            free = 0 <= row < 9 and 0 <= column < 9 and (column not in (3, 5) or row == mazes[task][column == 5])
            assert free  # No move runs into a wall.
            cells[task], took[task] = (row, column), took[task] + 1
    assert cells == [(0, 8), (0, 8)] and took == [22, 22]
    mine, other = run.graphs
    assert mine is not other and mine is not agent.graph and not torch.equal(mine.maps, other.maps)
    assert not agent.graph.asked.any() and agent.graph.maps is None  # The agent's graph is as it was.
