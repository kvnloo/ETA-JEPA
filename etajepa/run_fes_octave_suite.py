#!/usr/bin/env python3
"""FES-JEPA vs ETA-JEPA Unseen-Maze OOD + Extreme Topology + Grid9 + OctaveEngine Certification Suite.

Preregistered Arms:
  - B0_ETAJEPABase:      Upstream ETA-JEPA trained on 60 mazes (Spatial Softmax global centroid).
  - A1_FES_Equiv:        Full FES-JEPA (DynamicKeypointEncoder no-BN + StaticSceneEncoder conf-pool +
                         lambda_static=0.2 + purely Equivariant 3x3 ScenePredictor + per-task FESGraph).
  - A2_FES_NoStaticLoss: Ablation with lambda_static=0.0 (tests cross-frame static invariance on L2 mazes).
  - A3_FES_AbsState:     Ablation feeding absolute `state` to ScenePredictor (tests equivariance on novel topologies).
  - A4_FES_GlobalPool:   Ablation replacing local 3x3 grid_sample with global mean pool of M_scene.
  - NC_ShuffledMap:      Negative control evaluating A1_FES_Equiv with cyclically mismatched maze maps (MUST collapse).

Benchmarks:
  1. Pierre-Louis's exact `mazes.py` protocol (L1): 60 seen mazes + 21 unseen mazes (seed 9, 200 tasks each)
     + 1,000-task unseen confirmation (5 seeds x 200 tasks).
  2. Multi-Maze + L2 Exogenous Distractors & Flicker: 60 seen L2 mazes + 21 unseen L2 mazes (200 + 1,000 tasks).
  3. Zero-Shot Extreme Structural OOD (evaluated using models trained ONLY on vertical walls in columns (3, 5)!):
       - cols_2_6:        shifted vertical wall columns (2, 6)
       - horiz_3_5:       horizontal walls in rows (3, 5) (90-deg rotated!)
       - four_room_cross: vertical col 4 + horizontal row 4 with 4 doors
       - random_14_walls: 14 random connected obstacles
  4. Multi-seed confirmation for A1_FES_Equiv (seeds 0, 1, 2 on L1 and L2 60-maze training).
  5. Full 10-benchmark Grid9 regression check (L0..L5 + L0/L1/L2/L4-far, 200 tasks each) for A1_FES_Equiv.
  6. Real `octave.OctaveEngine` certification (ABBA paired holdout + fail-closed hard guards + SHA-256 ledger).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import deque
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from wmaudit.benchmarks.cleanjepa_grid9.grid9_env import ACTION_DELTAS, ACTION_VECS, GRID_SIZE, Grid9Env
from wmaudit.benchmarks.grid9 import EPISODES, FRAMES, Grid9

from etajepa.data import CACHE as GRID9_CACHE, episodes as grid9_episodes, generate as grid9_generate
from etajepa.fes_jepa import (
    FESAgent,
    FESPlanner,
    FESRun,
    FESWorldModel,
    learn_fes,
    load_fes,
    refine_fes,
    save_fes,
    settle_fes,
)
from etajepa.mazes import BUDGET, COLUMNS, HELD, PLAYED, TRAINED, Tasks, draw, images, maze, moves_to, score
from etajepa.model import cut
from etajepa.policy import Agent, Run
from etajepa.train import learn as learn_eta, load as load_eta, measure as measure_eta, parse as parse_eta, refine as refine_eta, save as save_eta


# ---------------------------------------------------------------------------
# Multi-maze data generation (supports both L1 and L2!) + Extreme OOD topologies
# ---------------------------------------------------------------------------


def maze_split() -> tuple[np.ndarray, np.ndarray]:
    """Exact same 60 shown / 21 held-out door-pair split as `etajepa/mazes.py`."""
    rng = np.random.default_rng(123)
    pairs = np.stack(np.divmod(rng.permutation(GRID_SIZE**2), GRID_SIZE), 1)
    return pairs[HELD:], pairs[:HELD]  # (shown: 60, held: 21)


def record_multimaze(
    level: str,
    mazes: np.ndarray,
    seed: int = 123,
    n_episodes: int = EPISODES,
    n_frames: int = FRAMES,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate `n_episodes` episodes of `n_frames` across random mazes in `level` ('l1' or 'l2')."""
    rng = np.random.default_rng(seed)
    frames = np.empty((n_episodes, n_frames, 72, 72, 3), np.uint8)
    actions = np.empty((n_episodes, n_frames, 2), np.float32)
    env = Grid9Env(level, 5)
    for ep, doors in enumerate(rng.choice(mazes, n_episodes)):
        env.walls = maze(tuple(doors))
        env.free_cells = np.argwhere(~env.walls)
        frame, _ = env.reset()
        for t in range(n_frames):
            move = env.sample_behavior_action()
            frames[ep, t], actions[ep, t] = frame, ACTION_VECS[move]
            frame, _ = env.step(move)
    return frames, actions


def _is_connected(walls: np.ndarray) -> bool:
    free = np.argwhere(~walls)
    if len(free) == 0:
        return False
    d = moves_to(walls, free[0])
    return bool(np.isfinite(d[~walls]).all())


def make_extreme_topology_walls(kind: str, rng: np.random.Generator) -> np.ndarray:
    """Build novel wall layouts NEVER seen in 60-maze training (which only has vertical walls in cols 3 & 5)."""
    walls = np.zeros((GRID_SIZE, GRID_SIZE), bool)
    if kind == "cols_2_6":
        walls[:, (2, 6)] = True
        d0, d1 = int(rng.integers(GRID_SIZE)), int(rng.integers(GRID_SIZE))
        walls[d0, 2] = False
        walls[d1, 6] = False
        return walls
    if kind == "horiz_3_5":
        walls[(3, 5), :] = True
        d0, d1 = int(rng.integers(GRID_SIZE)), int(rng.integers(GRID_SIZE))
        walls[3, d0] = False
        walls[5, d1] = False
        return walls
    if kind == "four_room_cross":
        walls[:, 4] = True
        walls[4, :] = True
        # Four doors, one in each wall arm
        walls[int(rng.integers(0, 4)), 4] = False
        walls[int(rng.integers(5, 9)), 4] = False
        walls[4, int(rng.integers(0, 4))] = False
        walls[4, int(rng.integers(5, 9))] = False
        return walls
    if kind == "random_14_walls":
        for _ in range(200):
            cand = np.zeros((GRID_SIZE, GRID_SIZE), bool)
            idx = rng.choice(GRID_SIZE * GRID_SIZE, size=14, replace=False)
            cand.reshape(-1)[idx] = True
            if _is_connected(cand):
                return cand
        raise RuntimeError("Failed to sample connected random_14_walls")
    raise ValueError(f"Unknown extreme topology: {kind}")


def draw_extreme_tasks(level: str, kind: str, n_tasks: int, seed: int) -> Tasks:
    """Draw tasks on extreme novel wall topologies; marks tasks requiring detour around walls as `through`."""
    rng = np.random.default_rng(seed)
    worlds, goals, frames, through, solvable = [], [], [], [], []
    for task in range(n_tasks):
        walls = make_extreme_topology_walls(kind, rng)
        env = Grid9Env(level, 1000 * seed + task)
        env.walls = walls
        env.free_cells = np.argwhere(~walls)
        free = env.free_cells
        start = goal = free[0]
        while (start == goal).all():
            start, goal = free[rng.integers(len(free))], free[rng.integers(len(free))]
        env.reset(state={"agent": goal})
        frames.append(env.render())
        env.reset(state={"agent": start})
        bfs_dist = moves_to(walls, goal)[tuple(start)]
        manhattan = int(abs(start[0] - goal[0]) + abs(start[1] - goal[1]))
        # Mark as wall-detour task if shortest path strictly exceeds Manhattan OR crosses a wall line
        detour = bool(bfs_dist > manhattan)
        if kind == "cols_2_6":
            r0, r1 = np.digitize([start[1], goal[1]], [2, 3, 6, 7])
            detour = bool(r0 != r1)
        elif kind == "horiz_3_5":
            r0, r1 = np.digitize([start[0], goal[0]], [3, 4, 5, 6])
            detour = bool(r0 != r1)
        elif kind == "four_room_cross":
            q0 = (start[0] >= 4, start[1] >= 4)
            q1 = (goal[0] >= 4, goal[1] >= 4)
            detour = bool(q0 != q1 or start[0] == 4 or start[1] == 4 or goal[0] == 4 or goal[1] == 4)
        worlds.append(env)
        goals.append(goal)
        through.append(detour)
        solvable.append(bool(bfs_dist <= BUDGET))
    return Tasks(worlds, np.array(goals), images(np.stack(frames)), np.array(through), np.array(solvable))


def play_fes(agent: FESAgent, tasks: Tasks, seed: int) -> tuple[np.ndarray, np.ndarray]:
    run = FESRun(agent, tasks.goal_frames, np.random.default_rng(seed))
    solved = np.zeros(len(tasks.worlds), bool)
    bumps = np.zeros(len(tasks.worlds), int)
    for left in range(BUDGET, 0, -1):
        active = ~solved
        if not active.any():
            break
        cur = images(np.stack([env.render() for env in tasks.worlds]))
        moves = run.act(cur, active, left)
        for task in np.flatnonzero(active):
            env = tasks.worlds[task]
            move = int((ACTION_VECS == moves[task]).all(1).argmax())
            before = env.agent.copy()
            env.step(move)
            bumps[task] += int(move != 0 and (env.agent == before).all())
            solved[task] = bool((env.agent == tasks.goals[task]).all())
    return solved, bumps


def score_fes(agent: FESAgent, tasks: Tasks, seed: int = 3) -> dict[str, Any]:
    solved, bumps = play_fes(agent, tasks, seed)
    kinds = {"through a door": tasks.through, "within a room": ~tasks.through}
    out: dict[str, Any] = {
        "overall_solved": int(solved.sum()),
        "overall_tasks": int(len(solved)),
        "overall_solvable": int(tasks.solvable.sum()),
        "outcomes": "".join("1" if s else "0" for s in solved),
        "through_outcomes": "".join("1" if s else "0" for s in solved[tasks.through]),
    }
    for kind, which in kinds.items():
        out[kind] = {
            "solved": int(solved[which].sum()),
            "tasks": int(which.sum()),
            "can be solved": int(tasks.solvable[which].sum()),
            "moves into a wall, per task": round(float(bumps[which].mean()), 2) if which.any() else 0.0,
        }
    return out


def score_eta_with_outcomes(agent: Agent, tasks: Tasks, seed: int = 3) -> dict[str, Any]:
    run = Run(agent, tasks.goal_frames, np.random.default_rng(seed))
    solved = np.zeros(len(tasks.worlds), bool)
    bumps = np.zeros(len(tasks.worlds), int)
    for left in range(BUDGET, 0, -1):
        active = ~solved
        if not active.any():
            break
        cur = images(np.stack([env.render() for env in tasks.worlds]))
        moves = run.act(cur, active, left)
        for task in np.flatnonzero(active):
            env = tasks.worlds[task]
            move = int((ACTION_VECS == moves[task]).all(1).argmax())
            before = env.agent.copy()
            env.step(move)
            bumps[task] += int(move != 0 and (env.agent == before).all())
            solved[task] = bool((env.agent == tasks.goals[task]).all())
    kinds = {"through a door": tasks.through, "within a room": ~tasks.through}
    out: dict[str, Any] = {
        "overall_solved": int(solved.sum()),
        "overall_tasks": int(len(solved)),
        "overall_solvable": int(tasks.solvable.sum()),
        "outcomes": "".join("1" if s else "0" for s in solved),
        "through_outcomes": "".join("1" if s else "0" for s in solved[tasks.through]),
    }
    for kind, which in kinds.items():
        out[kind] = {
            "solved": int(solved[which].sum()),
            "tasks": int(which.sum()),
            "can be solved": int(tasks.solvable[which].sum()),
            "moves into a wall, per task": round(float(bumps[which].mean()), 2) if which.any() else 0.0,
        }
    return out


def record_wmaudit_multimaze(
    level: str,
    n_episodes: int = EPISODES,
    n_frames: int = FRAMES,
) -> tuple[np.ndarray, np.ndarray]:
    """Record episodes using the EXACT RNG loop of `wmaudit.benchmarks.grid9_multimaze.training_data`."""
    rng = np.random.default_rng(123)
    pairs = np.stack(np.divmod(rng.permutation(GRID_SIZE**2), GRID_SIZE), 1)
    shown = pairs[HELD:]
    frames = np.empty((n_episodes, n_frames, 72, 72, 3), np.uint8)
    actions = np.empty((n_episodes, n_frames, 2), np.float32)
    env = Grid9Env(level, 5)
    for ep, doors in enumerate(rng.choice(shown, n_episodes)):
        env.walls = maze(tuple(int(v) for v in doors))
        env.free_cells = np.argwhere(~env.walls)
        frame, _ = env.reset()
        for t in range(n_frames):
            move = env.sample_behavior_action()
            frames[ep, t], actions[ep, t] = frame, ACTION_VECS[move]
            frame, _ = env.step(move)
    return frames, actions


def _load_grid9_fast(level: str):
    """Load cached Grid9 dataset if present, else generate in memory (avoids slow zlib compression on ephemeral VMs)."""
    if (GRID9_CACHE / f"grid9-{level}.npz").exists():
        return grid9_episodes(level)
    return grid9_generate(level)


def _bench_frames_to_tensor(frames: Any) -> torch.Tensor:
    """Normalize `(B, 3, H, W)` torch tensor or `(B, H, W, 3)` numpy array into `(B, 3, H, W)` uint8 tensor."""
    if isinstance(frames, torch.Tensor):
        if frames.ndim == 4 and frames.shape[-1] == 3 and frames.shape[1] != 3:
            return frames.permute(0, 3, 1, 2).contiguous()
        return frames
    arr = np.asarray(frames)
    if arr.ndim == 4 and arr.shape[-1] == 3:
        return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
    return torch.from_numpy(arr).contiguous()


class WMAuditFESPolicy:
    """`wmaudit` Policy adapter for `FESAgent` supporting both `Grid9` and `Grid9MultiMazeOOD`."""

    def __init__(self, agent: FESAgent, seed: int = 0):
        self.agent = agent
        self.seed = seed
        self.run: FESRun | None = None
        self._call_idx = 0

    def start(self, bench: Any) -> None:
        rng = np.random.default_rng([self.seed, self._call_idx, 7])
        self._call_idx += 1
        raw_goals = bench.tasks.goal_frames() if hasattr(bench, "tasks") else bench.goal_frames()
        self.run = FESRun(self.agent, _bench_frames_to_tensor(raw_goals), rng)

    def act(self, bench: Any, active: np.ndarray, steps_left: int) -> np.ndarray:
        assert self.run is not None
        raw_cur = bench.tasks.render() if hasattr(bench, "tasks") else bench.render()
        return self.run.act(_bench_frames_to_tensor(raw_cur), active, steps_left)


class WMAuditETAPolicy:
    """`wmaudit` Policy adapter for upstream ETA-JEPA `Agent` supporting both `Grid9` and `Grid9MultiMazeOOD`."""

    def __init__(self, agent: Agent, seed: int = 0):
        self.agent = agent
        self.seed = seed
        self.run: Run | None = None
        self._call_idx = 0

    def start(self, bench: Any) -> None:
        rng = np.random.default_rng([self.seed, self._call_idx, 3])
        self._call_idx += 1
        raw_goals = bench.tasks.goal_frames() if hasattr(bench, "tasks") else bench.goal_frames()
        self.run = Run(self.agent, _bench_frames_to_tensor(raw_goals), rng)

    def act(self, bench: Any, active: np.ndarray, steps_left: int) -> np.ndarray:
        assert self.run is not None
        raw_cur = bench.tasks.render() if hasattr(bench, "tasks") else bench.render()
        return self.run.act(_bench_frames_to_tensor(raw_cur), active, steps_left)


def eval_grid9_level(
    model: FESWorldModel,
    level: str,
    far: bool = False,
    seeds: tuple[int, ...] = (101, 102, 103, 104),
    tasks_per_seed: int = 50,
) -> dict[str, Any]:
    """Evaluate FESWorldModel on a standard Grid9 level (default 4x50 = 200 fresh tasks) + exact oracle."""
    from wmaudit import rollout, stats as wmaudit_stats
    from wmaudit.policies import Best

    t0 = time.time()
    agent = FESAgent(model, online_scene_refine=(level == "l2"), seed_known=False)
    sol_all: list[bool] = []
    best_all: list[bool] = []
    for s in seeds:
        bench = Grid9(level, seed=s, tasks=tasks_per_seed, far=far)
        sol = rollout(bench, FESPlanner(agent, seed=s))
        bst = rollout(bench, Best())
        sol_all.extend(bool(x) for x in sol)
        best_all.extend(bool(x) for x in bst)
    tot_tasks = len(sol_all)
    tot_solved = sum(sol_all)
    tot_best = sum(best_all)
    ci_lo, ci_hi = wmaudit_stats.wilson(tot_solved, tot_tasks)
    sr = tot_solved / tot_tasks
    best_sr = tot_best / tot_tasks
    oracle_gap = best_sr - sr
    return {
        "benchmark": f"grid9-{level}-far" if far else f"grid9-{level}",
        "level": level,
        "far": bool(far),
        "solved": tot_solved,
        "best": tot_best,
        "tasks": tot_tasks,
        "sr": round(sr, 4),
        "best_sr": round(best_sr, 4),
        "oracle_gap": round(oracle_gap, 4),
        "within_2pp_of_best": bool(oracle_gap <= 0.02 + 1e-12),
        "wilson_95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "mcnemar_p_vs_best": float(wmaudit_stats.mcnemar(sol_all, best_all)),
        "seeds": list(seeds),
        "elapsed_s": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Real OctaveEngine Certification Adapter (evaluates pre-trained arms on fresh paired seeds)
# ---------------------------------------------------------------------------


def run_octave_certification(
    arms: dict[str, Any],
    shown: np.ndarray,
    held: np.ndarray,
    level: str,
    octave_dir: Path,
    n_tasks_per_seed: int = 50,
    tier_b_seeds: int = 12,
    octave_repo: Path | None = None,
    mode: str = "unseen_21",
) -> dict[str, Any]:
    """Run real `octave.OctaveEngine` ABBA certification comparing ETA-JEPA baseline vs FES-JEPA & ablations.

    mode:
      - "unseen_21": Pierre-Louis's exact 21 held-out door-pair mazes (minimizing door failure rate).
      - "extreme_ood": Zero-shot novel topologies (cols_2_6, horiz_3_5, four_room_cross, random_14_walls).
    """
    cand_paths = [
        octave_repo,
        Path(os.environ.get("OCTAVE_REPO", "")),
        Path("/opt/fes_jepa/octave"),
        Path("/Users/kvn/workspace/repos/octave"),
    ]
    for p in cand_paths:
        if p and str(p) and p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import enum
    if not hasattr(enum, "StrEnum"):
        class _StrEnum(str, enum.Enum):
            def __str__(self) -> str:
                return str(self.value)
        enum.StrEnum = _StrEnum  # type: ignore[attr-defined]

    from octave import (
        Axis,
        BuildResult,
        ConstraintSpec,
        FunnelConfig,
        Inspection,
        Measurement,
        OctaveEngine,
    )

    held_list = [tuple(d) for d in held.tolist()]
    topos = ("cols_2_6", "horiz_3_5", "four_room_cross", "random_14_walls")

    def _eval_arm(arm_name: str, seed: int) -> Measurement:
        entry = arms[arm_name]
        agent = entry["agent"]
        is_eta = entry["is_eta"]
        s_int = int(seed) % 10_000_000
        if mode == "unseen_21":
            tasks = draw(level, held_list, n_tasks_per_seed, seed=s_int)
            res = score_eta_with_outcomes(agent, tasks, seed=s_int) if is_eta else score_fes(agent, tasks, seed=s_int)
            door = res["through a door"]
            room = res["within a room"]
            door_sr = door["solved"] / max(1, door["can be solved"])
            room_sr = room["solved"] / max(1, room["tasks"])
            bumps = float(door["moves into a wall, per task"])
        else:
            d_sol, d_can, r_sol, r_tot, b_list = 0, 0, 0, 0, []
            per_topo = max(8, n_tasks_per_seed // len(topos))
            for ti, topo in enumerate(topos):
                tasks = draw_extreme_tasks(level, topo, per_topo, seed=s_int + 17 * ti)
                res = score_eta_with_outcomes(agent, tasks, seed=s_int + 17 * ti) if is_eta else score_fes(agent, tasks, seed=s_int + 17 * ti)
                d_sol += res["through a door"]["solved"]
                d_can += res["through a door"]["can be solved"]
                r_sol += res["within a room"]["solved"]
                r_tot += res["within a room"]["tasks"]
                b_list.append(res["through a door"]["moves into a wall, per task"])
            door_sr = d_sol / max(1, d_can)
            room_sr = r_sol / max(1, r_tot)
            bumps = float(np.mean(b_list))

        fail_rate = float(1.0 - door_sr)
        return Measurement(
            ok=True,
            value=fail_rate,
            descriptor={"door_sr": float(door_sr), "wall_bumps": bumps},
            metrics={
                "door_sr": float(door_sr),
                "room_sr": float(room_sr),
                "door_fail_rate": fail_rate,
                "wall_bumps": bumps,
                "is_negative_control": 1.0 if arm_name.startswith("NC_") else 0.0,
            },
        )

    class MultiMazeAdapter:
        name = f"fes-jepa-{level}-{mode}"
        metric = f"{mode}_door_fail_rate"
        lower_is_better = True
        axes = (
            Axis.numeric("door_sr", (0.2, 0.5, 0.8, 0.95)),
            Axis.numeric("wall_bumps", (0.5, 2.0, 5.0, 10.0)),
        )

        def inspect_source(self, source: bytes) -> Inspection:
            return Inspection(text=source.decode("utf-8"), flags=())

        def build(self, source: bytes) -> BuildResult:
            cfg = json.loads(source.decode("utf-8"))
            if cfg.get("arm") not in arms:
                return BuildResult(ok=False, log=f"unknown arm {cfg.get('arm')}")
            return BuildResult(ok=True, artifact=source)

        def eval_tier_s(self, artifact: bytes) -> Measurement:
            cfg = json.loads(artifact.decode("utf-8"))
            return _eval_arm(cfg["arm"], seed=999)

        def eval_tier_b(self, artifact: bytes, seed: int) -> Measurement:
            cfg = json.loads(artifact.decode("utf-8"))
            return _eval_arm(cfg["arm"], seed=seed)

        def descriptor(self, artifact: bytes, tier_s: Measurement) -> dict[str, Any]:
            return dict(tier_s.descriptor)

    constraints = [
        ConstraintSpec(name="room_sr_tier_b", metric="room_sr", op=">=", bound=0.90, split="tier_b", agg="mean", hard=True),
        ConstraintSpec(name="not_negative_control_s", metric="is_negative_control", op="<=", bound=0.0, split="tier_s", agg="worst", hard=True),
        ConstraintSpec(name="not_negative_control_b", metric="is_negative_control", op="<=", bound=0.0, split="tier_b", agg="worst", hard=True),
    ]
    funnel = FunnelConfig(
        scheme="ABBA",
        n_blocks=tier_b_seeds,
        alpha=0.005,
        min_effect=0.05,
        relative=False,  # absolute failure-rate reduction (avoids div-by-0 when champion reaches 0.000!)
        screen_gain=0.0,
        master_seed=20261215 if mode == "unseen_21" else 20261216,
    )

    if octave_dir.exists():
        import shutil
        shutil.rmtree(octave_dir)
    octave_dir.mkdir(parents=True, exist_ok=True)
    engine = OctaveEngine(
        adapter=MultiMazeAdapter(),
        workdir=octave_dir,
        funnel=funnel,
        constraints=constraints,
        tuning_seeds=(9, 77, 999),
    )

    b0_src = json.dumps({"arm": "B0_ETAJEPABase", "level": level, "mode": mode}, sort_keys=True).encode("utf-8")
    b0_sha = engine.start(b0_src)
    steps_summary = [
        {
            "arm": "B0_ETAJEPABase",
            "verdict": "BASELINE",
            "stage": "start",
            "sha256": b0_sha[:12],
            "door_fail_rate": float(engine._champ_s) if engine._champ_s is not None else None,
        }
    ]
    # Ordered progression: global ablation -> full equivariant -> no-static ablation -> abs-state -> negative control
    # A1_FES_Equiv precedes A2_FES_NoStaticLoss so OctaveEngine retains A1_FES_Equiv on 100.0% ties.
    ordered = [a for a in ("A4_FES_GlobalPool", "A1_FES_Equiv", "A2_FES_NoStaticLoss", "A3_FES_AbsState", "NC_ShuffledMap") if a in arms]
    for arm_name in ordered:
        src = json.dumps({"arm": arm_name, "level": level, "mode": mode}, sort_keys=True).encode("utf-8")
        sr = engine.step(src)
        dec = sr.decision or {}
        steps_summary.append(
            {
                "arm": arm_name,
                "verdict": str(sr.verdict),
                "stage": str(sr.stage),
                "promoted": bool(sr.promoted),
                "sha256": (sr.candidate_sha256 or "")[:12],
                "mean_diff": float(dec["mean"]) if "mean" in dec and dec["mean"] is not None else None,
                "p_value": float(dec["p_value"]) if "p_value" in dec and dec["p_value"] is not None else None,
                "ci": [dec.get("ci_low"), dec.get("ci_high")] if "ci_low" in dec else None,
                "reason": str(sr.reason),
            }
        )
    champ_cfg = json.loads(engine.champion_source().decode("utf-8"))
    engine.close()
    return {
        "level": level,
        "mode": mode,
        "champion": champ_cfg["arm"],
        "champion_sha256": engine.promoter.current_sha(),
        "tier_b_seeds": tier_b_seeds,
        "n_tasks_per_seed": n_tasks_per_seed,
        "octave_dir": str(octave_dir),
        "steps": steps_summary,
    }


def run_suite(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    n_ep = 40 if args.dry_run else EPISODES
    n_fr = 30 if args.dry_run else FRAMES
    s1_steps = 120 if args.dry_run else args.stage1_steps
    ref_steps = 80 if args.dry_run else args.refine_steps
    n_eval_tasks = 40 if args.dry_run else 200
    n_confirm_seeds = 1 if args.dry_run else 5  # 5 x 200 = 1,000 unseen tasks!
    octave_b_seeds = 4 if args.dry_run else 8  # 8 x 50 = 400 paired ABBA tasks (p = 2^-8 = 0.0039 < 0.005)!

    shown, held = maze_split()
    shown_list = [tuple(d) for d in shown.tolist()]
    held_list = [tuple(d) for d in held.tolist()]

    report: dict[str, Any] = {
        "device": str(device),
        "dry_run": bool(args.dry_run),
        "config": {
            "n_episodes": n_ep,
            "n_frames": n_fr,
            "stage1_steps": s1_steps,
            "refine_steps": ref_steps,
            "eval_tasks": n_eval_tasks,
            "confirm_tasks": n_confirm_seeds * n_eval_tasks,
        },
        "levels": {},
        "extreme_ood": {},
        "multiseed": {},
        "grid9_regression": [],
        "octave_certification": {},
    }

    trained_a1_l1: FESWorldModel | None = None
    trained_a1_l2: FESWorldModel | None = None

    levels_to_run = ["l1"] if args.only_l1 else ["l1", "l2"]
    for level in levels_to_run:
        print(f"\n==================== MULTI-MAZE SUITE: {level.upper()} ====================", flush=True)
        t_data = time.time()
        frames, actions = record_multimaze(level, shown, seed=123, n_episodes=n_ep, n_frames=n_fr)
        patches = cut(torch.from_numpy(frames).permute(0, 1, 4, 2, 3)).to(device)
        moves = torch.from_numpy(actions).to(device)
        print(f"[{level}] generated {n_ep}x{n_fr} frames across 60 mazes in {time.time() - t_data:.1f}s", flush=True)

        # --- Arm B0: Exact upstream ETA-JEPA baseline on 60 mazes ---
        print(f"\n--- [{level}] Training B0_ETAJEPABase ---", flush=True)
        eta_args = parse_eta([level, "--seed", "0", "--steps", str(s1_steps), "--refine", str(ref_steps)])
        eta_model = learn_eta(patches, moves, eta_args)
        eta_states = measure_eta(eta_model, patches)
        refine_eta(eta_model, eta_states, moves, eta_args)
        eta_path = ckpt_dir / f"b0_eta_{level}.pt"
        save_eta(eta_model, eta_args, eta_path)
        eta_agent = Agent(load_eta(eta_path, device=device))

        # --- Shared Stage-1 encoder for fair controlled ablations across A1/A2/A3/A4 ---
        print(f"\n--- [{level}] Training FES Stage-1 DynamicKeypointEncoder (seed 0) ---", flush=True)
        base_fes = learn_fes(
            patches,
            moves,
            seed=0,
            points=24,
            plan_dim=16,
            map_dim=8,
            steps=s1_steps,
            batch=64 if args.dry_run else 128,
            log_every=0 if args.dry_run else 500,
        )
        fes_states, settle_info = settle_fes(base_fes, patches)
        base_s1_path = ckpt_dir / f"fes_stage1_{level}_s0.pt"
        save_fes(base_fes, {"settle_info": settle_info}, base_s1_path)

        arm_specs = [
            ("A1_FES_Equiv", "equivariant", 0.2),
            ("A2_FES_NoStaticLoss", "equivariant", 0.0),
            ("A3_FES_AbsState", "abs_state", 0.2),
            ("A4_FES_GlobalPool", "global_pool", 0.2),
        ]

        arm_objects: dict[str, Any] = {
            "B0_ETAJEPABase": {"agent": eta_agent, "is_eta": True, "states_found": int(len(eta_agent.model.known))},
        }
        level_results: dict[str, Any] = {"settle_info": settle_info, "arms": {}}

        for arm_name, pred_mode, lam_static in arm_specs:
            print(f"\n--- [{level}] Refining {arm_name} (mode={pred_mode}, lambda_static={lam_static}) ---", flush=True)
            m = load_fes(base_s1_path, device=device)
            # Rebuild scene_predictor with this arm's mode, preserving exact coord_w/coord_b/active_mask
            old_sp = m.scene_predictor
            m.settings["predictor_mode"] = pred_mode
            from etajepa.fes_jepa import EquivariantScenePredictor, StaticSceneEncoder
            m.scene_encoder = StaticSceneEncoder(map_dim=m.settings["map_dim"]).to(device)
            m.scene_predictor = EquivariantScenePredictor(
                dim=m.settings["plan_dim"],
                map_channels=m.settings["map_dim"] + 1,
                num_pointers=m.settings["num_pointers"],
                hypotheses=m.settings["hypotheses"],
                action_dim=m.moves.shape[1],
                mode=pred_mode,
            ).to(device)
            m.scene_predictor.coord_w.copy_(old_sp.coord_w)
            m.scene_predictor.coord_b.copy_(old_sp.coord_b)
            m.scene_predictor.active_mask.copy_(old_sp.active_mask)

            torch.manual_seed(100)
            ref_metrics = refine_fes(
                m,
                patches,
                fes_states,
                moves,
                steps=ref_steps,
                batch=64 if args.dry_run else 256,
                lambda_static=lam_static,
                log_every=0 if args.dry_run else 1000,
            )
            ap = ckpt_dir / f"{arm_name}_{level}.pt"
            save_fes(m, {"arm": arm_name, "settle_info": settle_info, "refine": ref_metrics}, ap)
            loaded = load_fes(ap, device=device)
            if arm_name == "A1_FES_Equiv":
                if level == "l1":
                    trained_a1_l1 = loaded
                else:
                    trained_a1_l2 = loaded
            arm_objects[arm_name] = {
                "agent": FESAgent(loaded, online_scene_refine=(level == "l2"), seed_known=False),
                "is_eta": False,
                "refine": ref_metrics,
            }

        # Add Negative Control: A1_FES_Equiv with cyclically shuffled scene maps!
        a1_loaded = load_fes(ckpt_dir / f"A1_FES_Equiv_{level}.pt", device=device)
        arm_objects["NC_ShuffledMap"] = {
            "agent": FESAgent(a1_loaded, online_scene_refine=(level == "l2"), seed_known=False, shuffle_scene_map=True),
            "is_eta": False,
            "refine": {"note": "negative control: mismatched maze map"},
        }

        # Evaluate EVERY arm on exact `mazes.py` seed=9 (seen + unseen) + 1,000-task unseen confirmation
        for arm_name, obj in arm_objects.items():
            seen_tasks = draw(level, shown_list, n_eval_tasks, seed=9)
            unseen_tasks = draw(level, held_list, n_eval_tasks, seed=9)
            if obj["is_eta"]:
                r_seen = score_eta_with_outcomes(obj["agent"], seen_tasks, seed=3)
                r_unseen = score_eta_with_outcomes(obj["agent"], unseen_tasks, seed=3)
            else:
                r_seen = score_fes(obj["agent"], seen_tasks, seed=3)
                r_unseen = score_fes(obj["agent"], unseen_tasks, seed=3)

            # 1,000-task unseen confirmation (5 seeds x 200 tasks)
            c_door_sol, c_door_can, c_door_tot, c_room_sol, c_room_tot, c_bumps = 0, 0, 0, 0, 0, []
            for cs in range(100, 100 + n_confirm_seeds):
                ut = draw(level, held_list, n_eval_tasks, seed=cs)
                rc = score_eta_with_outcomes(obj["agent"], ut, seed=cs) if obj["is_eta"] else score_fes(obj["agent"], ut, seed=cs)
                c_door_sol += rc["through a door"]["solved"]
                c_door_can += rc["through a door"]["can be solved"]
                c_door_tot += rc["through a door"]["tasks"]
                c_room_sol += rc["within a room"]["solved"]
                c_room_tot += rc["within a room"]["tasks"]
                c_bumps.append(rc["through a door"]["moves into a wall, per task"])

            # Strip long outcome strings for compact JSON summary
            r_seen_clean = {k: v for k, v in r_seen.items() if not k.endswith("outcomes")}
            r_unseen_clean = {k: v for k, v in r_unseen.items() if not k.endswith("outcomes")}
            level_results["arms"][arm_name] = {
                "seen_200": r_seen_clean,
                "unseen_200": r_unseen_clean,
                "unseen_confirm": {
                    "door_solved": c_door_sol,
                    "door_solvable": c_door_can,
                    "door_tasks": c_door_tot,
                    "door_sr_of_solvable": round(c_door_sol / max(1, c_door_can), 4),
                    "room_solved": c_room_sol,
                    "room_tasks": c_room_tot,
                    "mean_wall_bumps": round(float(np.mean(c_bumps)), 2),
                },
            }
            print(
                f"[{level}][{arm_name}] seen_door={r_seen['through a door']['solved']}/{r_seen['through a door']['can be solved']} "
                f"unseen_door={r_unseen['through a door']['solved']}/{r_unseen['through a door']['can be solved']} "
                f"confirm_unseen={c_door_sol}/{c_door_can} ({100*c_door_sol/max(1,c_door_can):.1f}%) "
                f"bumps={np.mean(c_bumps):.2f}",
                flush=True,
            )

        report["levels"][level] = level_results

        # --- Real OctaveEngine Certification on this level (both 21-unseen-maze AND extreme zero-shot OOD) ---
        print(f"\n--- [{level}] Running real OctaveEngine Certifications ---", flush=True)
        oct_u21 = run_octave_certification(
            arm_objects,
            shown=shown,
            held=held,
            level=level,
            octave_dir=out_dir / f"octave_{level}_unseen21",
            n_tasks_per_seed=20 if args.dry_run else 50,
            tier_b_seeds=octave_b_seeds,
            octave_repo=Path(args.octave_repo) if args.octave_repo else None,
            mode="unseen_21",
        )
        oct_ood = run_octave_certification(
            arm_objects,
            shown=shown,
            held=held,
            level=level,
            octave_dir=out_dir / f"octave_{level}_extreme_ood",
            n_tasks_per_seed=32 if args.dry_run else 64,
            tier_b_seeds=octave_b_seeds,
            octave_repo=Path(args.octave_repo) if args.octave_repo else None,
            mode="extreme_ood",
        )
        report["octave_certification"][level] = {"unseen_21": oct_u21, "extreme_ood": oct_ood}
        print(f"[{level}] Octave unseen_21 champion={oct_u21['champion']} | extreme_ood champion={oct_ood['champion']}", flush=True)

        # --- Zero-Shot Extreme OOD Wall Topologies (using L1/L2 models trained ONLY on vertical walls cols 3,5!) ---
        print(f"\n--- [{level}] Zero-Shot Extreme Structural OOD Topologies ---", flush=True)
        ext_out: dict[str, Any] = {}
        for topo in ("cols_2_6", "horiz_3_5", "four_room_cross", "random_14_walls"):
            ext_out[topo] = {}
            for arm_name in ("B0_ETAJEPABase", "A1_FES_Equiv", "A3_FES_AbsState", "A4_FES_GlobalPool", "NC_ShuffledMap"):
                obj = arm_objects[arm_name]
                et = draw_extreme_tasks(level, topo, n_eval_tasks, seed=77)
                er = score_eta_with_outcomes(obj["agent"], et, seed=77) if obj["is_eta"] else score_fes(obj["agent"], et, seed=77)
                d = er["through a door"]
                ext_out[topo][arm_name] = {
                    "detour_solved": d["solved"],
                    "detour_solvable": d["can be solved"],
                    "detour_tasks": d["tasks"],
                    "detour_sr": round(d["solved"] / max(1, d["can be solved"]), 4),
                    "overall_solved": er["overall_solved"],
                    "overall_solvable": er["overall_solvable"],
                    "bumps": d["moves into a wall, per task"],
                }
            print(
                f"[{level}][OOD:{topo}] B0={ext_out[topo]['B0_ETAJEPABase']['detour_sr']:.3f} "
                f"A1_Equiv={ext_out[topo]['A1_FES_Equiv']['detour_sr']:.3f} "
                f"A3_Abs={ext_out[topo]['A3_FES_AbsState']['detour_sr']:.3f} "
                f"A4_Glob={ext_out[topo]['A4_FES_GlobalPool']['detour_sr']:.3f} "
                f"NC={ext_out[topo]['NC_ShuffledMap']['detour_sr']:.3f}",
                flush=True,
            )
        report["extreme_ood"][level] = ext_out

        # --- Multi-Seed Confirmation (seeds 1 & 2) for A1_FES_Equiv ---
        if not args.dry_run and not args.skip_multiseed:
            ms_rows = []
            for mseed in (1, 2):
                print(f"\n--- [{level}] Multi-seed confirmation A1_FES_Equiv seed={mseed} ---", flush=True)
                mm = learn_fes(patches, moves, seed=mseed, points=24, plan_dim=16, map_dim=8, steps=s1_steps, batch=128, log_every=1000)
                ms_states, ms_info = settle_fes(mm, patches)
                torch.manual_seed(100 + mseed)
                refine_fes(mm, patches, ms_states, moves, steps=ref_steps, batch=256, lambda_static=0.2, log_every=1000)
                ag = FESAgent(mm.eval(), online_scene_refine=(level == "l2"), seed_known=False)
                ru = score_fes(ag, draw(level, held_list, n_eval_tasks, seed=9), seed=3)
                rh = score_fes(ag, draw_extreme_tasks(level, "horiz_3_5", n_eval_tasks, seed=77), seed=77)
                ms_rows.append(
                    {
                        "seed": mseed,
                        "active_dims": ms_info["active_dims"],
                        "unseen_door_solved": ru["through a door"]["solved"],
                        "unseen_door_solvable": ru["through a door"]["can be solved"],
                        "unseen_door_sr": round(ru["through a door"]["solved"] / max(1, ru["through a door"]["can be solved"]), 4),
                        "horiz_ood_sr": round(rh["through a door"]["solved"] / max(1, rh["through a door"]["can be solved"]), 4),
                    }
                )
                print(f"[{level}][seed={mseed}] {ms_rows[-1]}", flush=True)
            report["multiseed"][level] = ms_rows

    # --- Full 10-Benchmark Standard Grid9 Regression Check (L0..L5 + far) ---
    if not args.dry_run and not args.skip_grid9:
        print("\n==================== STANDARD GRID9 10-BENCHMARK REGRESSION ====================", flush=True)
        for lvl in ("l0", "l1", "l2", "l3", "l4", "l5"):
            data = _load_grid9_fast(lvl)
            p_lvl = cut(torch.from_numpy(data.frames).permute(0, 1, 4, 2, 3)).to(device)
            a_lvl = torch.from_numpy(data.actions).to(device)
            m_lvl = learn_fes(p_lvl, a_lvl, seed=0, points=24, plan_dim=16, map_dim=8, steps=s1_steps, batch=128, log_every=1000)
            st_lvl, info_lvl = settle_fes(m_lvl, p_lvl)
            torch.manual_seed(200)
            refine_fes(m_lvl, p_lvl, st_lvl, a_lvl, steps=ref_steps, batch=256, lambda_static=0.2, log_every=1000)
            save_fes(m_lvl, {"level": lvl, "settle": info_lvl}, ckpt_dir / f"fes_grid9_{lvl}.pt")
            r_near = eval_grid9_level(m_lvl.eval(), lvl, far=False)
            report["grid9_regression"].append(r_near)
            print(f"[grid9] {r_near}", flush=True)
            if lvl in ("l0", "l1", "l2", "l4"):
                r_far = eval_grid9_level(m_lvl.eval(), lvl, far=True)
                report["grid9_regression"].append(r_far)
                print(f"[grid9] {r_far}", flush=True)

    # Save JSON + Markdown summary
    json_path = out_dir / "fes_octave_report.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n")
    md_path = out_dir / "fes_octave_report.md"
    md_path.write_text(render_markdown(report))
    print(f"\nSaved receipts to {json_path} and {md_path}", flush=True)
    return report


def render_markdown(report: dict[str, Any]) -> str:
    lines = ["# FES-JEPA vs ETA-JEPA Unseen-Maze OOD & Octave Certification Report", ""]
    lines.append(f"- Device: `{report['device']}` | Dry-run: `{report['dry_run']}`")
    lines.append(f"- Config: `{json.dumps(report['config'])}`")
    lines.append("")
    for level, data in report["levels"].items():
        lines.append(f"## Multi-Maze 60/21 Split ({level.upper()})")
        lines.append("")
        lines.append("| Arm | Seen Door (200) | Unseen Door (200) | Unseen Confirm (1000) | Unseen Door SR | Wall Bumps |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for arm, vals in data["arms"].items():
            sd = vals["seen_200"]["through a door"]
            ud = vals["unseen_200"]["through a door"]
            uc = vals["unseen_confirm"]
            lines.append(
                f"| {arm} | {sd['solved']}/{sd['can be solved']} | {ud['solved']}/{ud['can be solved']} | "
                f"{uc['door_solved']}/{uc['door_solvable']} | {100*uc['door_sr_of_solvable']:.1f}% | {uc['mean_wall_bumps']:.2f} |"
            )
        lines.append("")
        if level in report["extreme_ood"]:
            lines.append(f"### Zero-Shot Extreme Wall Topologies ({level.upper()}, trained ONLY on vertical cols 3 & 5)")
            lines.append("")
            lines.append("| Topology | B0_ETAJEPABase | A1_FES_Equiv | A3_FES_AbsState | A4_FES_GlobalPool | NC_ShuffledMap |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
            for topo, tdata in report["extreme_ood"][level].items():
                row = [f"{100*tdata[a]['detour_sr']:.1f}% ({tdata[a]['detour_solved']}/{tdata[a]['detour_solvable']})" for a in ("B0_ETAJEPABase", "A1_FES_Equiv", "A3_FES_AbsState", "A4_FES_GlobalPool", "NC_ShuffledMap")]
                lines.append(f"| {topo} | " + " | ".join(row) + " |")
            lines.append("")
        if level in report["octave_certification"]:
            for oct_mode, oct_data in report["octave_certification"][level].items():
                lines.append(f"### OctaveEngine ABBA Certification ({level.upper()} / `{oct_mode}` -> Champion: `{oct_data['champion']}`)")
                lines.append("")
                lines.append("| Arm | Verdict | Stage | Promoted | Mean Gain | p-value | Reason |")
                lines.append("| --- | --- | --- | --- | ---: | ---: | --- |")
                for s in oct_data["steps"]:
                    mg = f"{s.get('mean_diff'):+.4f}" if s.get("mean_diff") is not None else (f"fail={s.get('door_fail_rate'):.4f}" if s.get("door_fail_rate") is not None else "-")
                    pv = f"{s.get('p_value'):.2e}" if s.get("p_value") is not None else "-"
                    lines.append(
                        f"| {s['arm']} | {s['verdict']} | {s['stage']} | {s.get('promoted', False)} | {mg} | {pv} | {s.get('reason', '')} |"
                    )
                lines.append("")
    if report["grid9_regression"]:
        lines.append("## Standard Grid9 10-Benchmark Regression (A1_FES_Equiv, 200 fresh tasks each)")
        lines.append("")
        lines.append("| Benchmark | FES-JEPA | Best Possible | SR | Oracle SR |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for r in report["grid9_regression"]:
            lines.append(f"| {r['benchmark']} | {r['solved']}/{r['tasks']} | {r['best']}/{r['tasks']} | {100*r['sr']:.1f}% | {100*r['best_sr']:.1f}% |")
        lines.append("")
    return "\n".join(lines)


def _try_import_octave(octave_repo: Path | None) -> Any | None:
    """Optionally import `octave` with a Python 3.10 StrEnum shim when available."""
    cand_paths = [
        octave_repo,
        Path(os.environ.get("OCTAVE_REPO", "")),
        Path(os.environ.get("OCTAVE_ROOT", "")),
        Path("/opt/fes_jepa/octave"),
        Path("/Users/kvn/workspace/repos/octave"),
    ]
    for p in cand_paths:
        if p and str(p) and p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import enum

    if not hasattr(enum, "StrEnum"):
        class _StrEnum(str, enum.Enum):
            def __str__(self) -> str:
                return str(self.value)

        enum.StrEnum = _StrEnum  # type: ignore[attr-defined]

    try:
        import octave

        return octave
    except Exception:
        return None


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    return obj


def _stamp_receipt_payload(payload: dict[str, Any], octave_mod: Any | None = None) -> dict[str, Any]:
    clean = _json_clean({k: v for k, v in payload.items() if k != "receipt_sha256"})
    if octave_mod is not None:
        from octave._canon import canon_json

        digest = octave_mod.sha256_bytes(canon_json(clean).encode("utf-8"))
    else:
        raw = json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
    clean["receipt_sha256"] = digest
    return clean


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(_json_clean(payload), indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def _paired_mcnemar(cand_outcomes: str, ref_outcomes: str) -> dict[str, Any]:
    from wmaudit import stats as wmaudit_stats

    cand = [ch == "1" for ch in cand_outcomes]
    ref = [ch == "1" for ch in ref_outcomes]
    n = len(cand)
    cand_solved = sum(cand)
    ref_solved = sum(ref)
    only_cand = sum(1 for a, b in zip(cand, ref) if a and not b)
    only_ref = sum(1 for a, b in zip(cand, ref) if b and not a)
    both = sum(1 for a, b in zip(cand, ref) if a and b)
    neither = n - both - only_cand - only_ref
    return {
        "n": n,
        "candidate_solved": cand_solved,
        "reference_solved": ref_solved,
        "candidate_rate": float(cand_solved / n),
        "reference_rate": float(ref_solved / n),
        "delta": float((cand_solved - ref_solved) / n),
        "only_candidate": only_cand,
        "only_reference": only_ref,
        "both_solved": both,
        "neither_solved": neither,
        "mcnemar_p": float(wmaudit_stats.mcnemar(cand, ref)),
    }


def _evaluate_octave_wmaudit_guards(
    octave_mod: Any,
    *,
    pregate_metrics: dict[str, float],
    cand_metrics: dict[str, float],
    has_planning_lookup: bool,
    primary_view: str = "pixels",
    max_oracle_margin: float = 0.02,
    alpha: float = 0.05,
    min_delta_vs_lookup: float = 1e-6,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run exact fail-closed Octave `ConstraintSpec` guards matching `wmaudit_octave_gate.py`."""
    p_specs = (
        octave_mod.ceiling("max_lookup_covered", "max_lookup_covered", 0.50, split="tier_b", agg="worst"),
        octave_mod.ceiling("max_floor", "floor", 0.05, split="tier_b", agg="worst"),
        octave_mod.floor("min_ceiling", "ceiling", 0.90, split="tier_b", agg="worst"),
        octave_mod.exact("zero_start_solved", "solved_at_start", 0.0, split="tier_b", agg="worst"),
    )
    p_obs = {"tier_b": [pregate_metrics]}
    p_res = octave_mod.evaluate_guards(p_specs, p_obs)
    p_rec = octave_mod.guard_receipt(p_specs, p_obs, p_res)
    assert octave_mod.reverify_receipt_guards({"guards": p_rec}, p_specs).passed == p_res.passed
    pregate_out = {
        "verdict": octave_mod.KEEP if p_res.passed else octave_mod.REJECT,
        "passed": bool(p_res.passed),
        "failed_guards": p_res.names(),
        "specs_sha256": octave_mod.specs_sha256(p_specs),
        "guards": p_rec,
    }

    c_specs_list = [
        octave_mod.ceiling("oracle_margin", "oracle_gap", max_oracle_margin, split="tier_b", agg="worst"),
        octave_mod.floor(
            f"beats_lookup_{primary_view}_delta",
            f"delta_vs_lookup_{primary_view}",
            min_delta_vs_lookup,
            split="tier_b",
            agg="worst",
        ),
        octave_mod.ceiling(
            f"beats_lookup_{primary_view}_mcnemar_p",
            f"mcnemar_p_vs_lookup_{primary_view}",
            alpha,
            split="tier_b",
            agg="worst",
        ),
    ]
    if has_planning_lookup:
        c_specs_list.extend(
            [
                octave_mod.floor(
                    f"beats_planning_lookup_{primary_view}_delta",
                    f"delta_vs_planning_lookup_{primary_view}",
                    min_delta_vs_lookup,
                    split="tier_b",
                    agg="worst",
                ),
                octave_mod.ceiling(
                    f"beats_planning_lookup_{primary_view}_mcnemar_p",
                    f"mcnemar_p_vs_planning_lookup_{primary_view}",
                    alpha,
                    split="tier_b",
                    agg="worst",
                ),
            ]
        )
    c_specs = tuple(c_specs_list)
    c_obs = {"tier_b": [cand_metrics]}
    c_res = octave_mod.evaluate_guards(c_specs, c_obs)
    c_rec = octave_mod.guard_receipt(c_specs, c_obs, c_res)
    assert octave_mod.reverify_receipt_guards({"guards": c_rec}, c_specs).passed == c_res.passed
    cert_out = {
        "verdict": octave_mod.KEEP if c_res.passed else octave_mod.REJECT,
        "passed": bool(c_res.passed),
        "failed_guards": c_res.names(),
        "specs_sha256": octave_mod.specs_sha256(c_specs),
        "metrics": cand_metrics,
        "guards": c_rec,
    }
    return pregate_out, cert_out


def run_wmaudit_multimaze_cert(
    level: str,
    *,
    device: torch.device,
    ckpt_dir: Path,
    s1_steps: int,
    ref_steps: int,
    n_ep: int,
    n_fr: int,
    wmaudit_seeds: list[int],
    tasks_per_seed: int,
    dry_run: bool,
    octave_mod: Any | None = None,
) -> dict[str, Any]:
    """Train `A1_FES_Equiv` vs `B0_ETAJEPABase` on 60 shown mazes and certify paired on real `wmaudit` OOD benchmark."""
    from functools import partial
    from wmaudit import audit as wmaudit_run, stats as wmaudit_stats
    from wmaudit.audit import PLANNING
    from wmaudit.benchmarks import find as wmaudit_find

    try:
        import wmaudit.benchmarks.grid9_multimaze  # noqa: F401
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "--only-grid9-and-wmaudit needs wmaudit's Grid9MultiMazeOOD benchmark, which no wmaudit release has yet "
            "(this package pins 0.2.0). Install wmaudit from its neon/octave-gate branch, or pass --skip-wmaudit."
        ) from exc

    bench_name = f"grid9-multimaze-{level}"
    print(f"\n==================== WMAUDIT MULTI-MAZE CERT: {bench_name} ====================", flush=True)
    t0 = time.time()
    frames, actions = record_wmaudit_multimaze(level, n_episodes=n_ep, n_frames=n_fr)
    patches = cut(torch.from_numpy(frames).permute(0, 1, 4, 2, 3)).to(device)
    moves = torch.from_numpy(actions).to(device)
    print(f"[{bench_name}] recorded {n_ep}x{n_fr} frames across 60 shown mazes in {time.time() - t0:.1f}s", flush=True)

    # 1. Train B0_ETAJEPABase on the exact same 60-maze recording
    print(f"--- [{bench_name}] Training B0_ETAJEPABase ---", flush=True)
    eta_args = parse_eta(
        [
            level,
            "--seed",
            "0",
            "--steps",
            str(s1_steps),
            "--refine",
            str(ref_steps),
            "--batch",
            str(64 if dry_run else 128),
            "--refine-batch",
            str(128 if dry_run else 512),
        ]
    )
    eta_model = learn_eta(patches, moves, eta_args)
    eta_states = measure_eta(eta_model, patches)
    refine_eta(eta_model, eta_states, moves, eta_args)
    eta_path = ckpt_dir / f"wmaudit_b0_eta_{level}.pt"
    save_eta(eta_model, eta_args, eta_path)
    eta_agent = Agent(load_eta(eta_path, device=device))

    # 2. Train A1_FES_Equiv on the exact same 60-maze recording
    print(f"--- [{bench_name}] Training A1_FES_Equiv ---", flush=True)
    fes_model = learn_fes(
        patches,
        moves,
        seed=0,
        points=24,
        plan_dim=16,
        map_dim=8,
        steps=s1_steps,
        batch=64 if dry_run else 128,
        log_every=0 if dry_run else 500,
    )
    fes_states, settle_info = settle_fes(fes_model, patches)
    torch.manual_seed(100)
    ref_metrics = refine_fes(
        fes_model,
        patches,
        fes_states,
        moves,
        steps=ref_steps,
        batch=64 if dry_run else 256,
        lambda_static=0.2,
        log_every=0 if dry_run else 1000,
    )
    fes_path = ckpt_dir / f"wmaudit_a1_fes_{level}.pt"
    save_fes(fes_model, {"arm": "A1_FES_Equiv", "settle_info": settle_info, "refine": ref_metrics}, fes_path)
    fes_loaded = load_fes(fes_path, device=device)
    fes_agent = FESAgent(fes_loaded, online_scene_refine=(level == "l2"), seed_known=False)

    # 3. Single paired wmaudit.audit run on the real Grid9MultiMazeOOD benchmark
    base_maker = wmaudit_find(bench_name)[bench_name]
    make_bench = partial(base_maker, tasks=tasks_per_seed)
    t_audit = time.time()
    audit_res = wmaudit_run(
        make_bench,
        wmaudit_seeds,
        policies={
            "A1_FES_Equiv": WMAuditFESPolicy(fes_agent, seed=0),
            "B0_ETAJEPABase": WMAuditETAPolicy(eta_agent, seed=0),
        },
    )
    audit_s = round(time.time() - t_audit, 2)

    # 4. Extract shortcut audit metrics, Wilson 95% CIs, paired McNemar exact tests & Holm correction
    policy_rates: dict[str, Any] = {}
    for pname, count in audit_res.solved.items():
        lo, hi = wmaudit_stats.wilson(count, audit_res.total)
        policy_rates[pname] = {
            "solved": int(count),
            "total": int(audit_res.total),
            "rate": float(count / audit_res.total),
            "wilson_95": [float(lo), float(hi)],
        }

    lookups = [p for p in audit_res.solved if p.startswith("lookup") and "hidden" not in p]
    max_lookup_policy = max(lookups, key=audit_res.rate)
    max_lookup_rate = float(audit_res.rate(max_lookup_policy))
    max_lookup_covered = float(audit_res.covered(max_lookup_rate))
    floor_rate = float(audit_res.floor)
    ceiling_rate = float(audit_res.ceiling)
    checks = audit_res.checks()
    checks_map = {c.name: {"flagged": bool(c.flagged), "text": c.text} for c in checks}
    flagged_checks = [c.name for c in checks if c.flagged]

    primary_view = "pixels" if "lookup (pixels)" in audit_res.outcomes else "state"
    lookup_key = f"lookup ({primary_view})"
    planning_key = f"{PLANNING} ({primary_view})"
    has_planning = planning_key in audit_res.outcomes

    a1_out = audit_res.outcomes["A1_FES_Equiv"]
    b0_out = audit_res.outcomes["B0_ETAJEPABase"]

    paired_a1: dict[str, dict[str, Any]] = {}
    for ref_name, ref_out in audit_res.outcomes.items():
        if ref_name == "A1_FES_Equiv" or "hidden" in ref_name:
            continue
        paired_a1[ref_name] = _paired_mcnemar(a1_out, ref_out)

    # Holm-Bonferroni correction across the primary certification comparisons (B0 + pixel lookups)
    a1_primary_refs = ["B0_ETAJEPABase", lookup_key] + ([planning_key] if has_planning else [])
    for rname, p_holm in zip(a1_primary_refs, wmaudit_stats.holm([paired_a1[r]["mcnemar_p"] for r in a1_primary_refs])):
        paired_a1[rname]["mcnemar_p_holm"] = float(p_holm)

    paired_b0: dict[str, dict[str, Any]] = {}
    for ref_name in (lookup_key, planning_key, "lookup (state)", "random actions", "best possible"):
        if ref_name in audit_res.outcomes:
            paired_b0[ref_name] = _paired_mcnemar(b0_out, audit_res.outcomes[ref_name])
    b0_primary_refs = [lookup_key] + ([planning_key] if has_planning else [])
    for rname, p_holm in zip(b0_primary_refs, wmaudit_stats.holm([paired_b0[r]["mcnemar_p"] for r in b0_primary_refs])):
        paired_b0[rname]["mcnemar_p_holm"] = float(p_holm)

    pregate_metrics = {
        "max_lookup_covered": max_lookup_covered,
        "floor": floor_rate,
        "ceiling": ceiling_rate,
        "solved_at_start": float(audit_res.solved_at_start),
    }

    def _cand_guard_metrics(rate: float, paired: dict[str, dict[str, Any]]) -> dict[str, float]:
        gm = {
            "candidate_rate": float(rate),
            "oracle_rate": ceiling_rate,
            "oracle_gap": float(ceiling_rate - rate),
            f"delta_vs_lookup_{primary_view}": float(paired[lookup_key]["delta"]),
            f"mcnemar_p_vs_lookup_{primary_view}": float(paired[lookup_key]["mcnemar_p"]),
        }
        if has_planning:
            gm[f"delta_vs_planning_lookup_{primary_view}"] = float(paired[planning_key]["delta"])
            gm[f"mcnemar_p_vs_planning_lookup_{primary_view}"] = float(paired[planning_key]["mcnemar_p"])
        return gm

    a1_guard_metrics = _cand_guard_metrics(audit_res.rate("A1_FES_Equiv"), paired_a1)
    b0_guard_metrics = _cand_guard_metrics(audit_res.rate("B0_ETAJEPABase"), paired_b0)

    octave_pregate: dict[str, Any] | None = None
    octave_certs: dict[str, Any] = {}
    if octave_mod is not None:
        octave_pregate, octave_certs["A1_FES_Equiv"] = _evaluate_octave_wmaudit_guards(
            octave_mod,
            pregate_metrics=pregate_metrics,
            cand_metrics=a1_guard_metrics,
            has_planning_lookup=has_planning,
            primary_view=primary_view,
        )
        _, octave_certs["B0_ETAJEPABase"] = _evaluate_octave_wmaudit_guards(
            octave_mod,
            pregate_metrics=pregate_metrics,
            cand_metrics=b0_guard_metrics,
            has_planning_lookup=has_planning,
            primary_view=primary_view,
        )

    entry = {
        "benchmark": bench_name,
        "level": level,
        "split": "unseen",
        "seeds": list(wmaudit_seeds),
        "tasks_per_run": tasks_per_seed,
        "runs": len(wmaudit_seeds),
        "total_tasks": int(audit_res.total),
        "audit_elapsed_s": audit_s,
        "training": {
            "n_episodes": n_ep,
            "n_frames": n_fr,
            "n_shown_mazes": 60,
            "n_held_mazes": HELD,
            "a1_settle_info": settle_info,
            "a1_refine_metrics": ref_metrics,
            "b0_known_states": int(len(eta_agent.model.known)),
        },
        "shortcut_audit": {
            "floor": floor_rate,
            "ceiling": ceiling_rate,
            "max_lookup_policy": max_lookup_policy,
            "max_lookup_rate": max_lookup_rate,
            "max_lookup_covered": max_lookup_covered,
            "solved_at_start": int(audit_res.solved_at_start),
            "recorded": int(audit_res.recorded),
            "cut_from_training": int(audit_res.cut_from_training),
            "flagged_checks": flagged_checks,
            "checks": checks_map,
            "octave_pregate": octave_pregate,
        },
        "policy_rates": policy_rates,
        "paired_mcnemar_a1": paired_a1,
        "paired_mcnemar_b0": paired_b0,
        "octave_certification": octave_certs,
        "outcomes": {k: v for k, v in audit_res.outcomes.items() if "hidden" not in k},
    }
    print(
        f"[wmaudit][{bench_name}] A1={policy_rates['A1_FES_Equiv']['solved']}/{audit_res.total} "
        f"({100*policy_rates['A1_FES_Equiv']['rate']:.1f}%) vs "
        f"B0={policy_rates['B0_ETAJEPABase']['solved']}/{audit_res.total} "
        f"({100*policy_rates['B0_ETAJEPABase']['rate']:.1f}%) | "
        f"p(A1 vs B0)={paired_a1['B0_ETAJEPABase']['mcnemar_p']:.2e} | "
        f"p(A1 vs lk_px)={paired_a1[lookup_key]['mcnemar_p']:.2e} | "
        f"best={policy_rates['best possible']['solved']}/{audit_res.total} ({audit_s:.1f}s)",
        flush=True,
    )
    return entry


def render_grid9_wmaudit_markdown(receipt: dict[str, Any]) -> str:
    lines = ["# FES-JEPA Grid9 (10/10) + wmaudit Multi-Maze Paired McNemar Certification", ""]
    lines.append(f"- Device: `{receipt['device']}` (`{receipt.get('gpu_name', 'n/a')}`) | Dry-run: `{receipt['dry_run']}`")
    lines.append(f"- Receipt SHA-256: `{receipt.get('receipt_sha256', '')}`")
    lines.append("")
    if receipt.get("grid9_regression"):
        lines.append("## Standard Grid9 Regression (A1_FES_Equiv)")
        lines.append("")
        lines.append("| Benchmark | FES-JEPA | Best Possible | SR | 95% Wilson CI | Oracle Gap | p vs Best |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in receipt["grid9_regression"]:
            lo, hi = r["wilson_95"]
            lines.append(
                f"| {r['benchmark']} | {r['solved']}/{r['tasks']} | {r['best']}/{r['tasks']} | "
                f"{100*r['sr']:.1f}% | [{100*lo:.1f}%, {100*hi:.1f}%] | {100*r['oracle_gap']:+.1f}pp | {r['mcnemar_p_vs_best']:.3g} |"
            )
        lines.append("")
    if receipt.get("wmaudit_multimaze_certification"):
        lines.append("## wmaudit Grid9MultiMazeOOD Paired McNemar Certification")
        lines.append("")
        lines.append("| Benchmark | A1_FES_Equiv | B0_ETAJEPABase | Lookup(px) | Plan-Lk(px) | Best | p(A1 vs B0) | p(A1 vs Plan-Lk px) | Octave A1 / B0 |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for bname, data in receipt["wmaudit_multimaze_certification"].items():
            pr = data["policy_rates"]
            pm = data["paired_mcnemar_a1"]
            oc = data.get("octave_certification") or {}
            a1_v = oc.get("A1_FES_Equiv", {}).get("verdict", "n/a")
            b0_v = oc.get("B0_ETAJEPABase", {}).get("verdict", "n/a")
            p_pl = pm.get("lookup with planning (pixels)", {}).get("mcnemar_p", float("nan"))
            lines.append(
                f"| {bname} | {pr['A1_FES_Equiv']['solved']}/{data['total_tasks']} ({100*pr['A1_FES_Equiv']['rate']:.1f}%) | "
                f"{pr['B0_ETAJEPABase']['solved']}/{data['total_tasks']} ({100*pr['B0_ETAJEPABase']['rate']:.1f}%) | "
                f"{100*pr['lookup (pixels)']['rate']:.1f}% | "
                f"{100*pr.get('lookup with planning (pixels)', {}).get('rate', 0.0):.1f}% | "
                f"{100*pr['best possible']['rate']:.1f}% | "
                f"{pm['B0_ETAJEPABase']['mcnemar_p']:.2e} | {p_pl:.2e} | {a1_v} / {b0_v} |"
            )
        lines.append("")
    return "\n".join(lines)


def run_grid9_and_wmaudit_suite(args: argparse.Namespace) -> dict[str, Any]:
    """Targeted mode (`--only-grid9-and-wmaudit`): 10/10 Standard Grid9 + real `wmaudit` paired McNemar cert."""
    t_start = time.time()
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" and torch.cuda.is_available() else str(device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    octave_mod = _try_import_octave(Path(args.octave_repo) if args.octave_repo else None)

    n_ep = 40 if args.dry_run else EPISODES
    n_fr = 30 if args.dry_run else FRAMES
    s1_steps = 120 if args.dry_run else args.stage1_steps
    ref_steps = 80 if args.dry_run else args.refine_steps
    grid9_seeds = (101,) if args.dry_run else (101, 102, 103, 104)
    grid9_tasks_per_seed = 10 if args.dry_run else 50
    wmaudit_runs = 1 if args.dry_run else args.wmaudit_runs
    wmaudit_seeds = [1000 * (i + 1) for i in range(wmaudit_runs)]
    wmaudit_tasks_per_seed = 10 if args.dry_run else 50

    if args.grid9_levels:
        levels_order = [lv.strip().lower() for lv in args.grid9_levels.split(",") if lv.strip()]
    elif args.dry_run:
        levels_order = ["l1"]
    else:
        # Run the 7 previously-unfinished Grid9 benchmarks (l1-far, l2, l2-far, l3, l4, l4-far, l5) first,
        # then l0/l0-far so all 10/10 benchmarks land in one verified JSON (sorted canonically at write).
        levels_order = ["l1", "l2", "l3", "l4", "l5", "l0"]

    wmaudit_levels = ["l1"] if (args.dry_run or args.only_l1) else ["l1", "l2"]
    canonical_order = [
        "grid9-l0",
        "grid9-l0-far",
        "grid9-l1",
        "grid9-l1-far",
        "grid9-l2",
        "grid9-l2-far",
        "grid9-l3",
        "grid9-l4",
        "grid9-l4-far",
        "grid9-l5",
    ]
    order_rank = {name: idx for idx, name in enumerate(canonical_order)}

    receipt: dict[str, Any] = {
        "schema": "fes_jepa_grid9_wmaudit_receipt.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "gpu_name": gpu_name,
        "dry_run": bool(args.dry_run),
        "octave_available": octave_mod is not None,
        "config": {
            "n_episodes": n_ep,
            "n_frames": n_fr,
            "stage1_steps": s1_steps,
            "refine_steps": ref_steps,
            "grid9_levels": levels_order,
            "grid9_seeds": list(grid9_seeds),
            "grid9_tasks_per_benchmark": len(grid9_seeds) * grid9_tasks_per_seed,
            "wmaudit_levels": wmaudit_levels,
            "wmaudit_seeds": wmaudit_seeds,
            "wmaudit_tasks_per_benchmark": len(wmaudit_seeds) * wmaudit_tasks_per_seed,
        },
        "wmaudit_multimaze_certification": {},
        "grid9_regression": [],
        "grid9_summary": {},
        "elapsed_s": 0.0,
    }

    if args.merge_receipt and Path(args.merge_receipt).is_file():
        prev = json.loads(Path(args.merge_receipt).read_text())
        receipt["wmaudit_multimaze_certification"] = dict(prev.get("wmaudit_multimaze_certification") or {})
        receipt["grid9_regression"] = list(prev.get("grid9_regression") or [])
        prev_cfg = prev.get("config") or {}
        if prev_cfg.get("wmaudit_levels"):
            receipt["config"]["wmaudit_levels"] = prev_cfg["wmaudit_levels"]
        if prev_cfg.get("wmaudit_seeds"):
            receipt["config"]["wmaudit_seeds"] = prev_cfg["wmaudit_seeds"]
            receipt["config"]["wmaudit_tasks_per_benchmark"] = prev_cfg.get(
                "wmaudit_tasks_per_benchmark", receipt["config"]["wmaudit_tasks_per_benchmark"]
            )

    def _upsert_grid9(row: dict[str, Any]) -> None:
        receipt["grid9_regression"] = [r for r in receipt["grid9_regression"] if r.get("benchmark") != row["benchmark"]]
        receipt["grid9_regression"].append(row)

    receipt_path = Path(args.receipt_out) if args.receipt_out else (out_dir / "fes_jepa_grid9_wmaudit_receipt.json")
    md_path = receipt_path.with_suffix(".md")

    def _flush() -> dict[str, Any]:
        receipt["grid9_regression"].sort(key=lambda r: order_rank.get(r["benchmark"], 999))
        if receipt["grid9_regression"]:
            rows = receipt["grid9_regression"]
            receipt["grid9_summary"] = {
                "total_benchmarks": len(rows),
                "within_2pp_of_best_count": sum(1 for r in rows if r["within_2pp_of_best"]),
                "mean_sr": round(float(np.mean([r["sr"] for r in rows])), 4),
                "mean_best_sr": round(float(np.mean([r["best_sr"] for r in rows])), 4),
                "max_oracle_gap": round(float(max(r["oracle_gap"] for r in rows)), 4),
            }
        receipt["elapsed_s"] = round(time.time() - t_start, 2)
        receipt["generated_at"] = datetime.now(timezone.utc).isoformat()
        stamped = _stamp_receipt_payload(receipt, octave_mod=octave_mod)
        _write_json_atomic(receipt_path, stamped)
        if receipt_path != (out_dir / "fes_jepa_grid9_wmaudit_receipt.json"):
            _write_json_atomic(out_dir / "fes_jepa_grid9_wmaudit_receipt.json", stamped)
        md_path.write_text(render_grid9_wmaudit_markdown(stamped))
        return stamped

    # --- Phase 1: Real wmaudit paired McNemar certification on grid9-multimaze-l1 & l2 ---
    if not args.skip_wmaudit:
        for lvl in wmaudit_levels:
            cert_entry = run_wmaudit_multimaze_cert(
                lvl,
                device=device,
                ckpt_dir=ckpt_dir,
                s1_steps=s1_steps,
                ref_steps=ref_steps,
                n_ep=n_ep,
                n_fr=n_fr,
                wmaudit_seeds=wmaudit_seeds,
                tasks_per_seed=wmaudit_tasks_per_seed,
                dry_run=bool(args.dry_run),
                octave_mod=octave_mod,
            )
            receipt["wmaudit_multimaze_certification"][f"grid9-multimaze-{lvl}"] = cert_entry
            _flush()

    # --- Phase 2: Standard Grid9 10/10 Regression (A1_FES_Equiv) ---
    if not args.skip_grid9:
        print("\n==================== STANDARD GRID9 10-BENCHMARK REGRESSION ====================", flush=True)
        for lvl in levels_order:
            t_lvl = time.time()
            data = _load_grid9_fast(lvl)
            ep_frames = data.frames[:n_ep, :n_fr] if args.dry_run else data.frames
            ep_actions = data.actions[:n_ep, :n_fr] if args.dry_run else data.actions
            p_lvl = cut(torch.from_numpy(ep_frames).permute(0, 1, 4, 2, 3)).to(device)
            a_lvl = torch.from_numpy(ep_actions).to(device)
            print(f"\n--- [grid9-{lvl}] Training A1_FES_Equiv ({ep_frames.shape[0]}x{ep_frames.shape[1]} frames) ---", flush=True)
            m_lvl = learn_fes(
                p_lvl,
                a_lvl,
                seed=0,
                points=24,
                plan_dim=16,
                map_dim=8,
                steps=s1_steps,
                batch=64 if args.dry_run else 128,
                log_every=0 if args.dry_run else 1000,
            )
            st_lvl, info_lvl = settle_fes(m_lvl, p_lvl)
            torch.manual_seed(200)
            ref_lvl = refine_fes(
                m_lvl,
                p_lvl,
                st_lvl,
                a_lvl,
                steps=ref_steps,
                batch=64 if args.dry_run else 256,
                lambda_static=0.2,
                log_every=0 if args.dry_run else 1000,
            )
            save_fes(m_lvl, {"level": lvl, "settle": info_lvl, "refine": ref_lvl}, ckpt_dir / f"fes_grid9_{lvl}.pt")
            train_s = round(time.time() - t_lvl, 2)

            r_near = eval_grid9_level(
                m_lvl.eval(), lvl, far=False, seeds=grid9_seeds, tasks_per_seed=grid9_tasks_per_seed
            )
            r_near["train_elapsed_s"] = train_s
            r_near["settle_info"] = info_lvl
            r_near["refine_metrics"] = ref_lvl
            _upsert_grid9(r_near)
            print(f"[grid9] {r_near['benchmark']}: {r_near['solved']}/{r_near['tasks']} (best={r_near['best']}/{r_near['tasks']}, sr={100*r_near['sr']:.1f}%, eval={r_near['elapsed_s']}s)", flush=True)
            _flush()

            if lvl in ("l0", "l1", "l2", "l4"):
                r_far = eval_grid9_level(
                    m_lvl.eval(), lvl, far=True, seeds=grid9_seeds, tasks_per_seed=grid9_tasks_per_seed
                )
                r_far["train_elapsed_s"] = train_s
                r_far["settle_info"] = info_lvl
                r_far["refine_metrics"] = ref_lvl
                _upsert_grid9(r_far)
                print(f"[grid9] {r_far['benchmark']}: {r_far['solved']}/{r_far['tasks']} (best={r_far['best']}/{r_far['tasks']}, sr={100*r_far['sr']:.1f}%, eval={r_far['elapsed_s']}s)", flush=True)
                _flush()

    final_receipt = _flush()
    print(
        f"\nSaved Grid9+wmaudit receipt to {receipt_path} (sha256={final_receipt['receipt_sha256'][:16]}..., elapsed={final_receipt['elapsed_s']}s)",
        flush=True,
    )
    return final_receipt


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="FES-JEPA vs ETA-JEPA OOD Multi-Maze & Octave Certification Suite")
    p.add_argument("--out-dir", default="results/fes_octave")
    p.add_argument("--device", default="auto")
    p.add_argument("--octave-repo", default=None)
    p.add_argument("--stage1-steps", type=int, default=2000)
    p.add_argument("--refine-steps", type=int, default=3000)
    p.add_argument("--only-l1", action="store_true")
    p.add_argument("--skip-multiseed", action="store_true")
    p.add_argument("--skip-grid9", action="store_true")
    p.add_argument(
        "--only-grid9-and-wmaudit",
        action="store_true",
        help="Run Standard Grid9 (10/10) regression for A1_FES_Equiv + real wmaudit paired McNemar cert on grid9-multimaze-l1/l2.",
    )
    p.add_argument("--wmaudit-runs", type=int, default=4, help="Seeds per wmaudit multi-maze benchmark (default: 4 -> 200 tasks).")
    p.add_argument("--grid9-levels", default=None, help="Optional comma-separated Grid9 levels subset (default: all 6 -> 10 benchmarks).")
    p.add_argument("--skip-wmaudit", action="store_true", help="Skip Phase 1 wmaudit certification when using --only-grid9-and-wmaudit.")
    p.add_argument("--merge-receipt", default=None, help="Optional existing receipt JSON to merge into before flushing.")
    p.add_argument("--receipt-out", default=None, help="Optional explicit JSON receipt output path for --only-grid9-and-wmaudit.")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if args.only_grid9_and_wmaudit:
        run_grid9_and_wmaudit_suite(args)
    else:
        run_suite(args)


if __name__ == "__main__":
    main()
