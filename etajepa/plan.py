"""Planning with the world model: its latent states as a graph, and dynamic programming on that graph.

The predictor says where each move may lead from a latent state, and how likely. Latent states closer than the model's
`near` are the same state, so the states that can be reached from the current frame form a graph, and a small one. On
that graph, the chance to arrive at the goal within k steps follows exactly from the chance within k - 1 steps at the
states one move further. The planner takes the move that is most likely to arrive in time, and among equals the one
that is expected to arrive soonest.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch

from etajepa.model import WorldModel

FLOOR = 0.02  # Outcomes that the predictor gives a lower probability are dropped.
SURE = 1e-4  # Chances this close are equal: to 1, or to one another.
LARGEST = 20_000  # States in one plan, at most. A model whose states do not merge would never stop finding new ones.


@dataclass
class Plan:
    """The chance to arrive at a goal from the states around a start.

    Attributes:
        nodes: (S,) the nodes of the graph that the plan covers, the start first.
        order: (S,) the indices that sort `nodes`.
        after: (S, N, M) where each outcome of each move leads, as an index into `nodes`, or -1.
        chance: (S, N, M) the probability of each outcome.
        within: (K + 1, S) the chance to arrive at the goal within k steps, for k from 0.
        sure: Whether the search stopped early because arriving was certain. If so, states off the way to the goal may
            lack their moves, and their chances are lower bounds.
    """

    nodes: np.ndarray
    order: np.ndarray
    after: np.ndarray
    chance: np.ndarray
    within: np.ndarray
    sure: bool = False

    def index(self, node: int) -> int | None:
        """Where a node of the graph is in this plan, if it is."""
        rank = min(np.searchsorted(self.nodes, node, sorter=self.order), len(self.nodes) - 1)
        return int(self.order[rank]) if self.nodes[self.order[rank]] == node else None

    def moves(self, index: int, steps_left: int) -> np.ndarray:
        """(k, N) the chance to arrive within 1 to k steps if each move comes first, k being the steps left."""
        steps = max(1, min(steps_left, len(self.within) - 1))
        after, chance = self.after[index], self.chance[index]
        ahead = np.where(after >= 0, self.within[:steps][:, after], 0)  # (k, N, M)
        return (chance * ahead).sum(-1)


class Graph:
    """The latent states that the model has seen or imagined, and where it expects each move to lead from them.

    Two latent states closer than `model.near` are the same node. The graph starts with the states of the training
    frames, and the frames of a task add theirs to the task's copy of it (see `policy.Run`). So what the predictor says
    is corrected to a state that the encoder has given wherever there is one, and errors do not add up along a plan.
    What the predictor says elsewhere becomes a node that it imagined. All nodes are kept: the graph is a memo of the
    predictor, and each state is asked about once.

    A predictor that is shown a map of the frame (see `model.Map`) is shown `maps`. Where a move leads then depends on
    the frame that the map is of, so such a graph belongs to one task.
    """

    def __init__(self, model: WorldModel):
        self.model, self.near, self.largest = model, float(model.near), LARGEST
        self.maps: torch.Tensor | None = None  # (1, patches, C) the map to show the predictor, if it takes one.
        moves, hypotheses = len(model.moves), model.settings["hypotheses"]
        self.count = 0
        self.states = np.zeros((1024, model.settings["dim"]), np.float32)
        self.after = np.full((1024, moves, hypotheses), -1)  # The node that each outcome of each move leads to.
        self.chance = np.zeros((1024, moves, hypotheses), np.float32)
        self.asked = np.zeros(1024, bool)  # Whether the predictor was asked about a node.
        self.seen = np.zeros(1024, bool)  # Whether the encoder gave a node's state. If not, the predictor imagined it.
        self.find(model.known.cpu().numpy(), seen=True)

    def copy(self) -> Graph:
        """A graph with the same nodes that can change without changing this one."""
        other = copy.copy(self)
        other.states, other.after, other.chance = self.states.copy(), self.after.copy(), self.chance.copy()
        other.asked, other.seen = self.asked.copy(), self.seen.copy()
        return other

    def match(self, latent: np.ndarray) -> np.ndarray:
        """(N,) the node of each of (N, D) latent states: the closest one within `near`, or -1."""
        nodes = np.full(len(latent), -1)
        for start in range(0, len(latent) if self.count else 0, 4096):
            part = latent[start : start + 4096]
            known = self.states[: self.count]
            squared = (part**2).sum(1)[:, None] - 2 * part @ known.T + (known**2).sum(1)
            closest = squared.argmin(1)
            hit = squared[np.arange(len(part)), closest] < self.near**2
            nodes[start : start + 4096][hit] = closest[hit]
        return nodes

    def find(self, latent: np.ndarray, seen: bool = False) -> np.ndarray:
        """(N,) the node of each of (N, D) latent states (see `match`). States that are no node yet become one.

        With `seen`, the states come from the encoder. A node that the predictor imagined then takes the state that was
        seen, and the predictor is asked about it again.
        """
        nodes = self.match(latent)
        if seen:
            for row in np.flatnonzero(nodes >= 0):
                if not self.seen[nodes[row]]:
                    self.states[nodes[row]], self.seen[nodes[row]], self.asked[nodes[row]] = latent[row], True, False
        new = np.flatnonzero(nodes < 0)
        while len(new):
            same = np.linalg.norm(latent[new] - latent[new[0]], axis=1) < self.near
            nodes[new[same]] = self.add(latent[new[0]], seen)
            new = new[~same]
        return nodes

    def add(self, latent: np.ndarray, seen: bool) -> int:
        if self.count == len(self.states):
            self.states = np.concatenate([self.states, np.zeros_like(self.states)])
            self.after = np.concatenate([self.after, np.full_like(self.after, -1)])
            self.chance = np.concatenate([self.chance, np.zeros_like(self.chance)])
            self.asked = np.concatenate([self.asked, np.zeros_like(self.asked)])
            self.seen = np.concatenate([self.seen, np.zeros_like(self.seen)])
        self.states[self.count], self.seen[self.count] = latent, seen
        self.count += 1
        return self.count - 1

    @torch.no_grad()
    def ask(self, nodes: np.ndarray) -> None:
        """Ask the predictor where every move leads from these nodes, unless it was asked before."""
        nodes = nodes[~self.asked[nodes]]
        if not len(nodes):
            return
        moves = self.model.moves
        states = torch.from_numpy(self.states[nodes]).to(moves.device)
        shown = () if self.maps is None else (self.maps.expand(len(nodes) * len(moves), -1, -1),)
        outcomes, log_probability = self.model.predictor(
            states.repeat_interleave(len(moves), 0), moves.repeat(len(nodes), 1), *shown
        )
        outcomes = outcomes.unflatten(0, (len(nodes), len(moves))).cpu().numpy()  # (n, N, M, D)
        chance = log_probability.exp().unflatten(0, (len(nodes), len(moves))).cpu().numpy()  # (n, N, M)
        # Hypotheses of one move that are the same state count as one outcome: the first of them.
        gaps = np.linalg.norm(outcomes[:, :, :, None] - outcomes[:, :, None], axis=-1)  # (n, N, M, M)
        first = (gaps < self.near).argmax(-1)
        chance = np.stack([(chance * (first == m)).sum(-1) for m in range(chance.shape[-1])], -1)
        chance[chance < FLOOR] = 0
        chance /= chance.sum(-1, keepdims=True)
        after = np.full(chance.shape, -1)
        after[chance > 0] = self.find(outcomes[chance > 0])
        self.after[nodes], self.chance[nodes], self.asked[nodes] = after, chance, True

    def plan(self, start: int, goal: int, horizon: int) -> Plan:
        """The chance to arrive at the node `goal` within `horizon` steps, from the node `start` and those around it.

        Searches outward from the start, one step at a time. It stops when no state is new, when the horizon is
        reached, or when arriving in the steps searched so far is certain: then a shortest way is known.
        """
        nodes = frontier = np.array([start])
        sure, steps = False, 0
        while steps < horizon and len(frontier) and len(nodes) < self.largest:
            self.ask(frontier)
            steps += 1
            reached = np.unique(self.after[frontier])
            frontier = reached[(reached >= 0) & ~np.isin(reached, nodes)]
            nodes = np.concatenate([nodes, frontier])
            if goal in frontier and self.solve(nodes, goal, steps).within[steps, 0] > 1 - SURE:
                sure = True
                break
        plan = self.solve(nodes, goal, steps if sure else horizon)
        plan.sure = sure
        return plan

    def solve(self, nodes: np.ndarray, goal: int, horizon: int) -> Plan:
        """Dynamic programming on some nodes of the graph. Moves that lead out of them count as lost."""
        order = np.argsort(nodes)
        after = self.after[nodes]
        index = order[np.searchsorted(nodes, after, sorter=order).clip(max=len(nodes) - 1)]
        after = np.where(nodes[index] == after, index, -1)  # Now an index into `nodes`.
        chance = self.chance[nodes]
        arrived = nodes == goal
        within = np.zeros((horizon + 1, len(nodes)), np.float32)
        within[0] = arrived
        for k in range(1, horizon + 1):
            ahead = (chance * np.where(after >= 0, within[k - 1][after], 0)).sum(-1)  # (S, N)
            within[k] = np.maximum(arrived, ahead.max(1))
        return Plan(nodes, order, after, chance, within)
