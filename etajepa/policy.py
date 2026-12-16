"""The agent: a trained world model that plans, and the two ways to run it on tasks."""

from __future__ import annotations

import numpy as np
import torch

from etajepa.model import WorldModel, cut
from etajepa.plan import SURE, Graph, Plan


class Agent:
    """A trained world model with the graph of its latent states: those of the training frames, and where the
    predictor says that each move leads from them. It sees frames only, never the state of a task."""

    def __init__(self, model: WorldModel):
        self.model, self.graph = model.eval(), Graph(model)
        # Whether the predictor is shown a map of the frame. It then says nothing before a task shows its frame.
        self.reads = getattr(model, "map", None) is not None
        if not self.reads:
            self.graph.ask(np.arange(self.graph.count))
        # Whether every move leads from a state of the training frames to another. Planning then changes nothing.
        self.closed = not self.reads and bool(self.graph.asked[: self.graph.count].all())
        self.moves = model.moves.cpu().numpy()

    @torch.no_grad()
    def encode(self, frames: torch.Tensor) -> np.ndarray:
        """(B, 3, H, W) uint8 frames -> (B, D) latent states."""
        return self.model(frames.to(self.model.moves.device)).cpu().numpy()

    @torch.no_grad()
    def look(self, frames: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) uint8 frames -> (B, patches, C) their maps, if the model has a map."""
        return self.model.map(cut(frames.to(self.model.moves.device), self.model.encoder.patch))


class Run:
    """The agent on B tasks side by side. No task learns from another.

    A frame may show a state that the agent's graph lacks, or one that the predictor only imagined. The task then gets
    its own copy of the graph, where the state that it saw becomes a node, and plans again. If the predictor imagines
    states beyond those of the training frames, every task gets a copy from the start, because planning then asks it
    about them. The agent's graph stays as it was, so what a task meets or imagines changes nothing for the other
    tasks, or for those of a later run.

    If the model has a map, every task also gets a copy from the start, and its predictor is shown the map of the
    task's first frame for as long as the task lasts. So each task plans in the world that its own frame shows.

    Args:
        goal_frames: (B, 3, H, W) uint8, the goal of each task.
        rng: Chooses between moves that are equally good.
    """

    def __init__(self, agent: Agent, goal_frames: torch.Tensor, rng: np.random.Generator):
        self.agent, self.rng = agent, rng
        tasks = range(len(goal_frames))
        self.graphs = [agent.graph if agent.closed else agent.graph.copy() for _ in tasks]
        self.plans: list[Plan | None] = [None for _ in tasks]
        self.goals = [self.node(task, state) for task, state in enumerate(agent.encode(goal_frames))]

    def node(self, task: int, state: np.ndarray) -> int:
        """The node of a (D,) latent state that a task has seen, in the task's graph."""
        graph = self.graphs[task]
        (node,) = graph.match(state[None])
        if node < 0 or not graph.seen[node]:
            if graph is self.agent.graph:
                graph = self.graphs[task] = graph.copy()
            (node,) = graph.find(state[None], seen=True)
            self.plans[task] = None
        return int(node)

    def act(self, frames: torch.Tensor, active: np.ndarray, steps_left: int) -> np.ndarray:
        """(B, A) a move for each active task, from its (3, H, W) frame. Other rows are zero.

        The move most likely to arrive within the steps left, and among those the one expected to arrive soonest. What
        is still equal is drawn at random. A task keeps its plan until it meets a state that the plan does not cover.
        """
        states, moves = self.agent.encode(frames), self.agent.moves
        actions = np.zeros((len(states), moves.shape[1]), np.float32)
        if self.agent.reads and self.graphs[0].maps is None:  # These are the first frames.
            for graph, maps in zip(self.graphs, self.agent.look(frames)):
                graph.maps = maps[None]
        for task in np.flatnonzero(active):
            node = self.node(task, states[task])
            plan = self.plans[task]
            index = None if plan is None else plan.index(node)
            lost = (
                index is not None
                and plan.sure
                and plan.within[min(steps_left, len(plan.within) - 1), index] <= 1 - SURE
            )
            if index is None or lost:
                plan, index = self.graphs[task].plan(node, self.goals[task], steps_left), 0
                self.plans[task] = plan
            chances = plan.moves(index, steps_left)  # (k, N)
            sooner = np.where(chances[-1] >= chances[-1].max() - SURE, chances.sum(0), -np.inf)
            actions[task] = moves[self.rng.choice(np.flatnonzero(sooner >= sooner.max() - SURE))]
        return actions


class Planner:
    """The agent as a policy for wmaudit's `rollout` and `audit`."""

    def __init__(self, agent: Agent, seed: int = 0):
        self.agent, self.rng = agent, np.random.default_rng([seed, 3])

    def start(self, bench) -> None:
        self.run = Run(self.agent, bench.tasks.goal_frames(), self.rng)

    def act(self, bench, active: np.ndarray, steps_left: int) -> np.ndarray:
        return self.run.act(bench.tasks.render(), active, steps_left)


class CleanJepaPolicy:
    """The agent as a policy for CleanJepa's `PlanningWorld.rollout`, the loop of its `eval_plan.py`."""

    def __init__(self, agent: Agent, budget: int, seed: int = 0):
        self.agent, self.budget, self.rng = agent, budget, np.random.default_rng([seed, 3])

    def set_goal(self, goal_frames: torch.Tensor) -> None:
        self.run, self.left = Run(self.agent, goal_frames, self.rng), self.budget

    def act(self, frames: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        actions = self.run.act(frames, active.numpy(), self.left)
        self.left -= 1
        return torch.from_numpy(actions)

    def record(self, executed: torch.Tensor) -> None:
        pass
