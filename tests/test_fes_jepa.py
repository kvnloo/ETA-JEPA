"""Unit tests for Factorized Equivariant Scene-Conditioned JEPA (FES-JEPA)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from etajepa.data import MOVES
from etajepa.fes_jepa import (
    DynamicKeypointEncoder,
    EquivariantScenePredictor,
    FESAgent,
    FESRun,
    FESWorldModel,
    StaticSceneEncoder,
    learn_fes,
    load_fes,
    refine_fes,
    save_fes,
    settle_fes,
)
from etajepa.mazes import TRAINED, draw, everywhere, maze
from etajepa.model import cut


def test_dynamic_encoder_zero_batch_leakage():
    """Single-frame encoding must be bit-exact against encoding inside a shuffled batch."""
    torch.manual_seed(0)
    enc = DynamicKeypointEncoder(points=16).eval()
    frames = everywhere(TRAINED)[:16]  # (16, 3, 72, 72)
    batch_out = enc(frames)
    for idx in (0, 5, 11):
        single_out = enc(frames[idx : idx + 1])
        assert torch.allclose(batch_out[idx : idx + 1], single_out, atol=1e-6), "Batch-statistics leak detected!"


def test_static_scene_encoder_separates_equal_sum_door_mazes():
    """Unlike global Spatial Softmax (where (1,7) == (7,1) to 1e-6), StaticSceneEncoder preserves wall topology."""
    torch.manual_seed(7)
    senc = StaticSceneEncoder(map_dim=8).eval()
    f_17 = everywhere((1, 7))[0:1]  # agent at (0, 0), doors at (1, 7)
    f_71 = everywhere((7, 1))[0:1]  # agent at (0, 0), doors at (7, 1)
    f_35 = everywhere((3, 5))[0:1]  # agent at (0, 0), doors at (3, 5)
    m_17, _ = senc.encode_frames(f_17)
    m_71, _ = senc.encode_frames(f_71)
    m_35, _ = senc.encode_frames(f_35)
    diff_71 = float((m_17 - m_71).abs().max().item())
    diff_35 = float((m_17 - m_35).abs().max().item())
    assert diff_71 > 0.1, f"Expected spatial separation for (7,1), got {diff_71}"
    assert diff_35 > 0.1, f"Expected spatial separation for (3,5), got {diff_35}"
    # Unchanged cells (e.g., col 0, row 8) must remain strictly identical across mazes!
    assert torch.allclose(m_17[:, :, 8, 0], m_71[:, :, 8, 0], atol=1e-6)


def test_static_scene_encoder_translation_equivariance_and_confidence_pool():
    """StaticSceneEncoder is strictly translation-equivariant and confidence-pooling suppresses occluded frames."""
    torch.manual_seed(11)
    senc = StaticSceneEncoder(map_dim=8).eval()
    # Two frames differing only by a 1-cell shift of a wall block
    f1 = torch.full((1, 3, 72, 72), 235, dtype=torch.uint8)
    f2 = torch.full((1, 3, 72, 72), 235, dtype=torch.uint8)
    f1[:, :, 16:24, 24:32] = 45  # cell (2, 3)
    f2[:, :, 32:40, 48:56] = 45  # cell (4, 6)
    m1, c1 = senc.encode_frames(f1)
    m2, c2 = senc.encode_frames(f2)
    assert torch.allclose(m1[:, :, 2, 3], m2[:, :, 4, 6], atol=1e-6)
    assert torch.allclose(c1[:, :, 2, 3], c2[:, :, 4, 6], atol=1e-6)

    # Confidence pooling test: high-confidence frame dominates low-confidence occluded frame
    feats = torch.zeros(1, 2, 4, 9, 9)
    feats[:, 0] = 1.0  # clean
    feats[:, 1] = -5.0  # occluded distractor
    confs = torch.zeros(1, 2, 1, 9, 9)
    confs[:, 0] = 10.0
    confs[:, 1] = -10.0
    pooled = StaticSceneEncoder.pool(feats, confs)
    assert pooled.shape == (1, 5, 9, 9)
    assert torch.allclose(pooled[:, :4], torch.ones(1, 4, 9, 9), atol=1e-4)
    assert torch.allclose(pooled[:, 4:], torch.ones(1, 1, 9, 9), atol=1e-6)


def test_equivariant_predictor_invariance_to_absolute_shift():
    """EquivariantScenePredictor delta must be strictly invariant when both position and local map shift together."""
    torch.manual_seed(3)
    pred = EquivariantScenePredictor(dim=4, map_channels=9, num_pointers=1, hypotheses=6, mode="equivariant").eval()
    # Map dims 0,1 directly to (row, col)
    pred.coord_w.zero_()
    pred.coord_w[0, 0] = 1.0
    pred.coord_w[1, 1] = 1.0
    pred.coord_b.zero_()

    # Put identical wall pattern around cell (2, 2) in map_a and cell (6, 5) in map_b
    map_a = torch.zeros(1, 9, 9, 9)
    map_a[:, -1] = 1.0
    map_a[:, 0, 2, 3] = 2.0  # wall to the right of (2, 2)

    map_b = torch.zeros(1, 9, 9, 9)
    map_b[:, -1] = 1.0
    map_b[:, 0, 6, 6] = 2.0  # wall to the right of (6, 5)

    step = 2.0 / 8.0
    s_a = torch.tensor([[-1.0 + 2 * step, -1.0 + 2 * step, 0.0, 0.0]])
    s_b = torch.tensor([[-1.0 + 6 * step, -1.0 + 5 * step, 0.0, 0.0]])
    act = torch.tensor([[0.0, 1.0]])

    out_a, lp_a = pred(s_a, act, map_a)
    out_b, lp_b = pred(s_b, act, map_b)
    delta_a = out_a - s_a[:, None, :]
    delta_b = out_b - s_b[:, None, :]
    assert torch.allclose(delta_a, delta_b, atol=1e-5), f"Equivariance broken: max diff {(delta_a - delta_b).abs().max()}"
    assert torch.allclose(lp_a, lp_b, atol=1e-5)


def test_end_to_end_tiny_smoke_and_checkpoint_roundtrip(tmp_path: Path):
    """Tiny CPU end-to-end smoke of Stage 1 -> Settle -> Refine -> Save/Load -> FESRun."""
    from wmaudit.benchmarks.cleanjepa_grid9.grid9_env import ACTION_VECS, Grid9Env

    rng = np.random.default_rng(42)
    n_ep, n_t = 24, 30
    frames = np.empty((n_ep, n_t, 72, 72, 3), np.uint8)
    actions = np.empty((n_ep, n_t, 2), np.float32)
    env = Grid9Env("l1", 1)
    for e in range(n_ep):
        doors = (int(rng.integers(9)), int(rng.integers(9)))
        env.walls = maze(doors)
        env.free_cells = np.argwhere(~env.walls)
        fr, _ = env.reset()
        for t in range(n_t):
            a = env.sample_behavior_action()
            frames[e, t], actions[e, t] = fr, ACTION_VECS[a]
            fr, _ = env.step(a)

    patches = cut(torch.from_numpy(frames).permute(0, 1, 4, 2, 3))
    acts = torch.from_numpy(actions)

    model = learn_fes(
        patches,
        acts,
        seed=0,
        points=16,
        plan_dim=8,
        map_dim=4,
        steps=120,
        batch=32,
        log_every=0,
    )
    states, info = settle_fes(model, patches)
    assert info["active_dims"] >= 2
    assert info["num_pointers"] >= 1
    assert torch.isfinite(states).all()

    ref = refine_fes(model, patches, states, acts, steps=60, batch=32, lambda_static=0.2, log_every=0)
    assert np.isfinite(ref["error"]) and np.isfinite(ref["static"])

    ckpt = tmp_path / "fes_smoke.pt"
    save_fes(model, {"info": info}, ckpt)
    loaded = load_fes(ckpt)
    assert loaded.settings == model.settings

    tasks = draw("l1", [(7, 1), (3, 5)], 4, seed=1)
    agent = FESAgent(loaded)
    run = FESRun(agent, tasks.goal_frames, np.random.default_rng(0))
    start_frames = torch.from_numpy(np.stack([w.render() for w in tasks.worlds])).permute(0, 3, 1, 2).contiguous()
    moves = run.act(start_frames, np.ones(4, bool), 25)
    assert moves.shape == (4, 2)
    assert np.isfinite(moves).all()

    # Negative control flag runs cleanly
    nc_agent = FESAgent(loaded, shuffle_scene_map=True)
    nc_run = FESRun(nc_agent, tasks.goal_frames, np.random.default_rng(0))
    nc_moves = nc_run.act(start_frames, np.ones(4, bool), 25)
    assert nc_moves.shape == (4, 2)


def test_octave_arm_order_and_wmaudit_multimaze_policy():
    """Verify A1_FES_Equiv precedes A2_FES_NoStaticLoss in Octave tie-break order and wmaudit policy adapter runs."""
    import inspect
    from wmaudit import rollout
    # Grid9MultiMazeOOD is not in a wmaudit release yet (the pin is 0.2.0); it lives on wmaudit's neon/octave-gate.
    Grid9MultiMazeOOD = pytest.importorskip("wmaudit.benchmarks.grid9_multimaze").Grid9MultiMazeOOD
    from etajepa import run_fes_octave_suite as suite

    src = inspect.getsource(suite.run_octave_certification)
    assert src.index('"A1_FES_Equiv"') < src.index('"A2_FES_NoStaticLoss"')

    torch.manual_seed(0)
    m = FESWorldModel(torch.from_numpy(MOVES), points=8, plan_dim=8, map_dim=4)
    m.basis.copy_(torch.eye(8))
    m.near.fill_(0.5)
    m.active_dims.fill_(2)
    agent = FESAgent(m.eval(), online_scene_refine=False, seed_known=False)
    bench = Grid9MultiMazeOOD("l1", split="unseen", seed=1000, tasks=2)
    res = rollout(bench, suite.WMAuditFESPolicy(agent, seed=0))
    assert res.shape == (2,) and res.dtype == np.bool_
