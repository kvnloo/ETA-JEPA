"""Factorized Equivariant Scene-Conditioned JEPA (FES-JEPA).

Solves ETA-JEPA's Spatial-Softmax multi-maze wall (1/135 moved doors, 8/118 seen / 17/117 unseen on 60 mazes)
with zero privileged state, zero wall labels, zero pixel decoder, and zero batch-statistics leakage:

1. DynamicKeypointEncoder (E_dyn):
   - Per-patch MLP + standardized Spatial Softmax over P=24 detectors (NO BatchNorm1d -> 0.0 batch leak).
   - Trained via multi-step inverse dynamics (lags 1..4) so controllable entities (agent, plus pushable block
     in L3) are isolated while exogenous flicker and drifting distractors (L2) are dropped.
   - Post-hoc label-free LDA (`settle_fes`) extracts the active controllable subspace (2D agent, 4D agent+block)
     and fits an exact closed-form coordinate lift `z_plan -> u_hat in [-1, 1]^{K_ptr x 2}` for the cleanest
     controllable keypoints (selected by R^2 > 0.85 and greedy residual spatial variance).

2. StaticSceneEncoder (phi_map):
   - Shared per-patch MLP outputting (feat: C_map, conf_logit: 1) at every (r, c) patch cell (NO positional
     embeddings, NO global pooling, NO BatchNorm -> strictly translation-equivariant, no centroid collapse).
   - Confidence-weighted pooling across episode frames (2 frames during training; start+goal + causal running
     observations during evaluation) suppresses moving agent overlays, L2 flicker, and L2 red-square occlusions.
   - Regularized by cross-pair static invariance `||M_pool(I_1, I_2) - M_pool(I_3, I_4)||^2` while prediction
     loss forces static action-gating structure (walls, doors) to survive.

3. EquivariantScenePredictor:
   - Queries a 3x3 local neighborhood of `M_aug = concat([M_scene, ones_inbounds])` via bilinear `grid_sample`
     (zero-padded outside [-1, 1] so board borders are purely local features!) centered at each active pointer
     `u_hat_k` reconstructed from `z_t`.
   - Purely translation-equivariant residual predictor (`state + Delta(local_3x3, action, pairwise_u_deltas)`):
     cannot memorize absolute row/column wall coordinates, unlocking zero-shot generalization to unseen door
     layouts, shifted wall columns, horizontal walls, 4-room cross mazes, and random scattered obstacles.

4. FESGraph / FESAgent / FESRun:
   - Per-task exact Bellman DP on imagined transitions conditioned on the task's static scene map `M_task`,
     starting from task frames only (zero remembered training-state table).
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from etajepa.data import MOVES
from etajepa.model import Inverse, Predictor, cut, rollout_loss
from etajepa.plan import FLOOR, LARGEST, SURE, Plan
from etajepa.train import LOST, TRIES, directions, groups, known_states, same_state_distance


class DynamicKeypointEncoder(nn.Module):
    """Per-frame Spatial-Softmax keypoint encoder with ZERO batch-norm dependence.

    Outputs raw normalized grid coordinates `where` flattened to `(N, 2 * points)` in `[-1, 1]`.
    Every pair `(2k, 2k+1)` is directly `(row_k, col_k)` in the `9x9` patch coordinate system.
    """

    ROWS = 16_384

    def __init__(
        self,
        dim: int = 16,
        points: int = 24,
        width: int = 128,
        patch: int = 8,
        size: int = 72,
        min_sharpness: float = 2.0,
    ):
        super().__init__()
        self.points = points
        self.dim = dim
        self.patch = patch
        self.size = size
        self.grid_size = size // patch
        self.min_sharpness = min_sharpness
        self.detect = nn.Sequential(
            nn.Linear(3 * patch * patch, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, points),
        )
        # Parameterize sharpness >= min_sharpness smoothly via softplus (init ~ 3.5).
        init_raw = math.log(math.expm1(max(3.5 - min_sharpness, 0.25)))
        self.raw_sharpness = nn.Parameter(torch.full((points,), init_raw))
        axis = torch.linspace(-1.0, 1.0, self.grid_size)
        self.register_buffer("positions", torch.cartesian_prod(axis, axis))  # (H*W, 2) in (row, col)
        self.mix = nn.Linear(2 * points, dim, bias=False)

    @property
    def sharpness(self) -> torch.Tensor:
        return self.min_sharpness + F.softplus(self.raw_sharpness)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.locate(cut(frames, self.patch))

    def locate_where(self, patches: torch.Tensor) -> torch.Tensor:
        """(N, patches, pixels) uint8 -> (N, P, 2) raw Spatial-Softmax coordinates in [-1, 1]^2 (row, col)."""
        pixels = patches.flatten(0, 1).float() / 127.5 - 1.0
        scores = torch.cat([self.detect(rows) for rows in pixels.split(self.ROWS)]).unflatten(0, patches.shape[:2])
        scores = (scores - scores.mean(1, keepdim=True)) / (scores.std(1, keepdim=True) + 1e-6)
        attention = (self.sharpness * scores).softmax(1)  # (N, patches, P)
        return attention.transpose(1, 2) @ self.positions  # (N, P, 2) in (row, col)

    def locate(self, patches: torch.Tensor) -> torch.Tensor:
        """(N, patches, pixels) uint8 -> (N, dim) zero-BN mixed controllable latent."""
        return self.mix(self.locate_where(patches).flatten(1))


class StaticSceneEncoder(nn.Module):
    """Translation-equivariant per-patch static scene encoder with confidence-weighted temporal pooling.

    Maps `(N, H*W, 3*patch*patch)` uint8 patches -> `(feat: (N, C_map, H, W), conf_logit: (N, 1, H, W))`.
    No positional encoding, no global pooling, no BatchNorm: strictly identical on shifted layouts.
    """

    ROWS = 16_384

    def __init__(self, map_dim: int = 8, width: int = 64, patch: int = 8, size: int = 72):
        super().__init__()
        self.map_dim = map_dim
        self.patch = patch
        self.size = size
        self.grid_size = size // patch
        self.net = nn.Sequential(
            nn.Linear(3 * patch * patch, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
        )
        self.feat_head = nn.Linear(width, map_dim)
        self.feat_norm = nn.LayerNorm(map_dim)
        self.conf_head = nn.Linear(width, 1)

    def encode_patches(self, patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(N, H*W, pixels) uint8 -> (feat: (N, C, H, W), conf: (N, 1, H, W))."""
        n = patches.shape[0]
        g = self.grid_size
        pixels = patches.flatten(0, 1).float() / 127.5 - 1.0
        h = torch.cat([self.net(rows) for rows in pixels.split(self.ROWS)])
        feat = self.feat_norm(self.feat_head(h)).unflatten(0, (n, g, g)).permute(0, 3, 1, 2).contiguous()
        conf = self.conf_head(h).unflatten(0, (n, g, g)).permute(0, 3, 1, 2).contiguous()
        return feat, conf

    def encode_frames(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encode_patches(cut(frames, self.patch))

    @staticmethod
    def pool(feats: torch.Tensor, confs: torch.Tensor) -> torch.Tensor:
        """Confidence-weighted temporal pool over M frames of the same maze.

        Args:
            feats: (B, M, C, H, W)
            confs: (B, M, 1, H, W)
        Returns:
            (B, C + 1, H, W) pooled feature map with appended `+1.0` in-bounds channel.
        """
        weights = confs.softmax(dim=1)  # (B, M, 1, H, W)
        pooled = (weights * feats).sum(dim=1)  # (B, C, H, W)
        ones = torch.ones((pooled.shape[0], 1, pooled.shape[2], pooled.shape[3]), device=pooled.device, dtype=pooled.dtype)
        return torch.cat([pooled, ones], dim=1)

    def pool_patches(self, patches_seq: torch.Tensor) -> torch.Tensor:
        """(B, M, H*W, pixels) uint8 -> (B, C + 1, H, W) pooled augmented static scene map."""
        b, m = patches_seq.shape[:2]
        feat, conf = self.encode_patches(patches_seq.flatten(0, 1))
        return self.pool(feat.unflatten(0, (b, m)), conf.unflatten(0, (b, m)))

    def pool_frames(self, frames_seq: torch.Tensor) -> torch.Tensor:
        """(B, M, 3, H_px, W_px) uint8 -> (B, C + 1, H, W)."""
        b, m = frames_seq.shape[:2]
        patches = cut(frames_seq.flatten(0, 1), self.patch).unflatten(0, (b, m))
        return self.pool_patches(patches)


class EquivariantScenePredictor(nn.Module):
    """Multi-hypothesis transition predictor conditioned on a local 3x3 readout of the static scene map.

    Modes (for clean scientific ablations):
      - `equivariant` (default, A1/A2): predicts `state + Delta(local_3x3, action, pairwise_u_deltas)`.
        Never receives absolute position, so it cannot memorize maze coordinates and transfers zero-shot
        to completely unseen wall topologies.
      - `abs_state` (ablation A3): also concatenates absolute `state` into the MLP.
      - `global_pool` (ablation A4): replaces local 3x3 grid_sample with global mean pooling of `M_aug`
        plus absolute `state` (demonstrates why spatial local readout is essential).
    """

    def __init__(
        self,
        dim: int,
        map_channels: int,
        num_pointers: int = 1,
        hypotheses: int = 6,
        hidden: int = 256,
        action_dim: int = 2,
        grid_size: int = 9,
        mode: str = "equivariant",
    ):
        super().__init__()
        if mode not in ("equivariant", "abs_state", "global_pool"):
            raise ValueError(f"Unknown mode: {mode}")
        self.dim = dim
        self.map_channels = map_channels
        self.num_pointers = num_pointers
        self.hypotheses = hypotheses
        self.action_dim = action_dim
        self.grid_size = grid_size
        self.mode = mode

        # Exact linear coordinate lift z_plan -> (K_ptr, 2) in [-1, 1]^2 (row, col), set by `settle_fes`.
        self.register_buffer("coord_w", torch.zeros(dim, num_pointers * 2))
        self.register_buffer("coord_b", torch.zeros(num_pointers * 2))
        # Exact subspace mask (1 on active LDA dims, 0 on unused dims -> zero dead-dim drift in graph rollout).
        self.register_buffer("active_mask", torch.ones(dim))
        # Tiny learnable affine fine-tuning (identity init) in case softmax attention shrinks slightly < 1.0.
        self.coord_scale = nn.Parameter(torch.ones(1, num_pointers, 2))
        self.coord_shift = nn.Parameter(torch.zeros(1, num_pointers, 2))

        step = 2.0 / (grid_size - 1)
        offsets = torch.tensor(
            [[dr * step, dc * step] for dr in (-1, 0, 1) for dc in (-1, 0, 1)],
            dtype=torch.float32,
        )  # (9, 2) in (row, col)
        self.register_buffer("offsets", offsets)

        n_pairs = num_pointers * (num_pointers - 1) // 2
        if mode == "global_pool":
            scene_feat_dim = map_channels
            in_dim = dim + action_dim + scene_feat_dim
        elif mode == "abs_state":
            scene_feat_dim = num_pointers * 9 * map_channels
            in_dim = dim + action_dim + scene_feat_dim + 2 * n_pairs
        else:
            scene_feat_dim = num_pointers * 9 * map_channels
            in_dim = action_dim + scene_feat_dim + 2 * n_pairs

        layers: list[nn.Module] = []
        size = in_dim
        for _ in range(3):
            layers += [nn.Linear(size, hidden), nn.LayerNorm(hidden), nn.GELU()]
            size = hidden
        self.body = nn.Sequential(*layers)
        self.change = nn.Linear(hidden, hypotheses * dim)
        self.odds = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hypotheses),
        )
        with torch.no_grad():
            self.change.weight.copy_(self.change.weight[:dim].repeat(hypotheses, 1) + 0.01 * self.change.weight)
            self.change.bias.copy_(self.change.bias[:dim].repeat(hypotheses))
            self.odds[-1].weight.zero_()
            self.odds[-1].bias.zero_()

    def lift_coords(self, state: torch.Tensor) -> torch.Tensor:
        """(B, D) latent state -> (B, K_ptr, 2) in (row, col) normalized [-1, 1] coords."""
        raw = (state @ self.coord_w + self.coord_b).unflatten(-1, (self.num_pointers, 2))
        return raw * self.coord_scale + self.coord_shift

    def read_local_scene(self, coords_rc: torch.Tensor, scene_map: torch.Tensor) -> torch.Tensor:
        """Sample 3x3 local patch neighborhoods around each pointer.

        Args:
            coords_rc: (B, K_ptr, 2) in (row, col) normalized [-1, 1].
            scene_map: (B, C_aug, H, W) augmented static scene map (last channel = +1 in-bounds).
        Returns:
            (B, K_ptr * 9 * C_aug) flattened local neighborhood features.
        """
        b = coords_rc.shape[0]
        # (B, K_ptr, 9, 2) in (row, col)
        pts_rc = coords_rc[:, :, None, :] + self.offsets[None, None, :, :]
        # PyTorch grid_sample expects (x=col, y=row)
        grid_xy = torch.stack([pts_rc[..., 1], pts_rc[..., 0]], dim=-1)  # (B, K_ptr, 9, 2)
        sampled = F.grid_sample(
            scene_map,
            grid_xy,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )  # (B, C_aug, K_ptr, 9)
        return sampled.permute(0, 2, 3, 1).reshape(b, -1)

    def _build_features(self, state: torch.Tensor, action: torch.Tensor, scene_map: torch.Tensor) -> torch.Tensor:
        if self.mode == "global_pool":
            # Global average pool over spatial dims (loses wall positions, just like centroid collapse!)
            g = scene_map.mean(dim=(2, 3))  # (B, C_aug)
            return torch.cat([state, action, g], dim=-1)

        coords_rc = self.lift_coords(state)  # (B, K_ptr, 2)
        local_feats = self.read_local_scene(coords_rc, scene_map)
        parts = [action, local_feats]
        if self.num_pointers > 1:
            deltas = []
            for i in range(self.num_pointers):
                for j in range(i + 1, self.num_pointers):
                    deltas.append(coords_rc[:, i] - coords_rc[:, j])
            parts.append(torch.cat(deltas, dim=-1))
        if self.mode == "abs_state":
            parts.insert(0, state)
        return torch.cat(parts, dim=-1)

    def forward(
        self, state: torch.Tensor, action: torch.Tensor, scene_map: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, D) state, (B, A) action, (B, C_aug, H, W) scene_map -> ((B, M, D), (B, M))."""
        feat = self._build_features(state, action, scene_map)
        delta = self.change(self.body(feat)).unflatten(-1, (self.hypotheses, self.dim))
        return (state[..., None, :] + delta) * self.active_mask, F.log_softmax(self.odds(feat), dim=-1)


class FESWorldModel(nn.Module):
    """Complete Factorized Equivariant Scene-Conditioned JEPA World Model."""

    def __init__(
        self,
        moves: torch.Tensor,
        points: int = 24,
        plan_dim: int = 16,
        map_dim: int = 8,
        num_pointers: int = 1,
        hypotheses: int = 6,
        lags: int = 4,
        predictor_mode: str = "equivariant",
        known: int = 0,
    ):
        super().__init__()
        self.settings = {
            "points": points,
            "plan_dim": plan_dim,
            "map_dim": map_dim,
            "num_pointers": num_pointers,
            "hypotheses": hypotheses,
            "lags": lags,
            "predictor_mode": predictor_mode,
        }
        raw_dim = plan_dim
        self.encoder = DynamicKeypointEncoder(dim=plan_dim, points=points)
        # Stage-1 temporary predictor & inverse model operate on standardized `plan_dim` states.
        self.stage1_predictor = Predictor(raw_dim, hypotheses, action_dim=moves.shape[1])
        self.inverse = Inverse(raw_dim, len(moves), lags)
        # Stage-3 static scene encoder + equivariant scene-conditioned predictor operate in `plan_dim`.
        self.scene_encoder = StaticSceneEncoder(map_dim=map_dim)
        self.scene_predictor = EquivariantScenePredictor(
            dim=plan_dim,
            map_channels=map_dim + 1,
            num_pointers=num_pointers,
            hypotheses=hypotheses,
            action_dim=moves.shape[1],
            mode=predictor_mode,
        )
        self.register_buffer("moves", moves.clone())
        self.register_buffer("centre", torch.zeros(raw_dim))
        self.register_buffer("basis", torch.zeros(raw_dim, plan_dim))
        self.register_buffer("near", torch.tensor(0.5))
        self.register_buffer("active_dims", torch.tensor(0, dtype=torch.long))
        self.register_buffer("known", torch.zeros(known, plan_dim))

    def encode_raw_patches(self, patches: torch.Tensor) -> torch.Tensor:
        return self.encoder.locate(patches)

    def encode_patches(self, patches: torch.Tensor) -> torch.Tensor:
        return (self.encoder.locate(patches) - self.centre) @ self.basis

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """(N, 3, H, W) uint8 -> (N, plan_dim) controllable latent state."""
        return self.encode_patches(cut(frames, self.encoder.patch))

    def encode_scene_frames(self, frames_seq: torch.Tensor) -> torch.Tensor:
        """(B, M, 3, H, W) uint8 -> (B, map_dim + 1, 9, 9) confidence-pooled static scene map."""
        return self.scene_encoder.pool_frames(frames_seq)


def stage1_loss(
    model: FESWorldModel,
    patches: torch.Tensor,
    actions: torch.Tensor,
    noise: float = 0.2,
    blur: float = 0.05,
    width: float = 0.2,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Stage-1 loss for DynamicKeypointEncoder: multi-step inverse dynamics + multi-hypothesis rollout.

    No BatchNorm1d in the encoder itself (0.0 batch-statistics leakage at eval). Both `rollout_loss` and
    `inverse` operate on the exact same batch-standardized `z_norm` during Stage-1 training so the encoder
    cannot shrink states to zero to cheat rollout_loss, forcing exogenous L2 flicker/distractors to zero
    while preserving 100% controllable agent/block variance.
    """
    batch, steps = patches.shape[0], patches.shape[1] - 1
    states = model.encoder.locate(patches.flatten(0, 1)).unflatten(0, patches.shape[:2])  # (B, T, D)
    s_mean = states.mean(dim=(0, 1), keepdim=True)
    s_std = states.std(dim=(0, 1), keepdim=True).clamp_min(1e-4)
    z_norm = (states - s_mean) / s_std
    error, surprise = rollout_loss(model.stage1_predictor, z_norm, actions, blur, width)
    earlier, later = torch.triu_indices(steps + 1, steps + 1, 1, device=patches.device)
    taken = (actions[:, :, None] - model.moves).square().sum(-1).argmin(-1)
    noisy = z_norm + noise * torch.randn_like(z_norm)
    lag = (later - earlier).expand(batch, -1)
    logits = model.inverse(noisy[:, earlier].flatten(0, 1), noisy[:, later].flatten(0, 1), lag.flatten())
    confusion = F.cross_entropy(logits, taken[:, earlier].flatten())
    parts = {"error": float(error.item()), "surprise": float(surprise.item()), "confusion": float(confusion.item())}
    return error + surprise + confusion, parts


def scene_rollout_loss(
    predictor: EquivariantScenePredictor,
    states: torch.Tensor,
    actions: torch.Tensor,
    scene_map: torch.Tensor,
    blur: float,
    width: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Multi-step soft-WTA rollout loss conditioned on static `scene_map`."""
    batch, steps = states.shape[0], states.shape[1] - 1
    state, error, surprise = states[:, 0], 0.0, 0.0
    for t in range(steps):
        hypotheses, log_probability = predictor(state + blur * torch.randn_like(state), actions[:, t], scene_map)
        errors = (hypotheses - states[:, t + 1, None]).square().sum(-1)  # (B, M)
        share = (-errors / (2 * width**2)).softmax(1).detach()
        error = error + (share * errors).sum(1).mean()
        surprise = surprise - (share * log_probability).sum(1).mean()
        state = hypotheses[torch.arange(batch, device=states.device), share.argmax(1)]
    return error / steps, surprise / steps


def train_stage1(
    model: FESWorldModel,
    patches: torch.Tensor,
    actions: torch.Tensor,
    steps: int = 2000,
    batch: int = 128,
    lr: float = 1e-3,
    lags: int = 4,
    noise: float = 0.2,
    warm: float = 0.1,
    blur: float = 0.05,
    log_every: int = 500,
) -> dict[str, float]:
    device, (count, length) = patches.device, patches.shape[:2]
    params = (
        list(model.encoder.parameters())
        + list(model.stage1_predictor.parameters())
        + list(model.inverse.parameters())
    )
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    window = torch.arange(lags + 1, device=device)
    t0, last = time.time(), []
    for step in range(steps):
        ep = torch.randint(count, (batch, 1), device=device)
        first = torch.randint(length - lags, (batch, 1), device=device)
        cur_noise = noise * min(1.0, (step + 1) / max(1.0, warm * steps))
        loss, parts = stage1_loss(
            model.train(),
            patches[ep, first + window],
            actions[ep, first + window],
            noise=cur_noise,
            blur=blur,
            width=0.2,
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        last = [*last[-99:], parts]
        if log_every and (step % log_every == 0 or step == steps - 1):
            msg = " ".join(f"{k} {v:.4f}" for k, v in parts.items())
            print(f"[stage1] {step:5d} {msg} ({time.time() - t0:.1f}s)", flush=True)
        # Fail fast if inverse model is still purely guessing after 500 steps
        if step == 500 and steps >= 1000:
            avg_c = sum(p["confusion"] for p in last) / len(last)
            if avg_c > 0.97 * math.log(len(MOVES)):
                return {k: sum(p[k] for p in last) / len(last) for k in last[-1]}
    return {k: sum(p[k] for p in last) / len(last) for k in last[-1]}


def learn_fes(
    patches: torch.Tensor,
    actions: torch.Tensor,
    seed: int = 0,
    points: int = 24,
    plan_dim: int = 16,
    map_dim: int = 8,
    hypotheses: int = 6,
    lags: int = 4,
    steps: int = 2000,
    batch: int = 128,
    lr: float = 1e-3,
    predictor_mode: str = "equivariant",
    max_tries: int = TRIES,
    log_every: int = 500,
) -> FESWorldModel:
    """Train Stage-1 DynamicKeypointEncoder with automatic failed-init restart."""
    moves = torch.from_numpy(MOVES)
    for try_seed in range(seed, seed + 1000 * max_tries, 1000):
        torch.manual_seed(try_seed)
        model = FESWorldModel(
            moves,
            points=points,
            plan_dim=plan_dim,
            map_dim=map_dim,
            num_pointers=1,
            hypotheses=hypotheses,
            lags=lags,
            predictor_mode=predictor_mode,
        ).to(patches.device)
        parts = train_stage1(model, patches, actions, steps=steps, batch=batch, lr=lr, lags=lags, log_every=log_every)
        if parts["confusion"] < LOST * math.log(len(MOVES)):
            return model
        print(f"[stage1] seed {try_seed}: inverse still guessing ({parts['confusion']:.3f}), restarting...", flush=True)
    raise RuntimeError(f"DynamicKeypointEncoder failed to find controllable object in {max_tries} tries")


@torch.no_grad()
def encode_raw_all(model: FESWorldModel, patches: torch.Tensor, batch: int = 2048) -> tuple[torch.Tensor, torch.Tensor]:
    """Return both mixed latent `(E, T, D)` and raw Spatial-Softmax coordinates `(E, T, P, 2)`."""
    model.eval()
    flat = patches.flatten(0, 1)
    where_list, z_list = [], []
    for i in range(0, len(flat), batch):
        w = model.encoder.locate_where(flat[i : i + batch])
        z = model.encoder.mix(w.flatten(1))
        where_list.append(w)
        z_list.append(z)
    z_all = torch.cat(z_list).unflatten(0, patches.shape[:2])
    w_all = torch.cat(where_list).unflatten(0, patches.shape[:2])
    return z_all, w_all


def _select_controllable_pointers(
    z_plan: np.ndarray,
    raw_where: np.ndarray,
    active_dims: int,
    r2_threshold: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, list[int], list[dict[str, float]]]:
    """Label-free selection of exact controllable spatial pointers and OLS lift `z_plan -> (K_ptr, 2)`.

    Args:
        z_plan: (N, D_plan) LDA-projected latent states.
        raw_where: (N, P, 2) raw Spatial-Softmax coordinates in [-1, 1]^2.
        active_dims: number of active LDA directions (2 for single agent, 4 for agent+block).
    Returns:
        (coord_w: (D_plan, 2*K_ptr), coord_b: (2*K_ptr,), chosen_indices, diagnostics)
    """
    n, p_count, _ = raw_where.shape
    k_target = max(1, (active_dims + 1) // 2)
    X = np.concatenate([z_plan.astype(np.float64), np.ones((n, 1), dtype=np.float64)], axis=1)
    Y = raw_where.reshape(n, 2 * p_count).astype(np.float64)
    # Ridge-stabilized OLS so zero columns of z_plan stay strictly 0 in coord_w
    xtx = X.T @ X + 1e-8 * np.eye(X.shape[1])
    xtx[-1, -1] -= 1e-8
    W_all = np.linalg.solve(xtx, X.T @ Y)  # (D_plan + 1, 2*P)
    Y_hat = (X @ W_all).reshape(n, p_count, 2)

    r2s = np.zeros(p_count, dtype=np.float64)
    vars_hat = np.zeros(p_count, dtype=np.float64)
    for p in range(p_count):
        tot = np.var(raw_where[:, p, :], axis=0).sum()
        res = np.var(raw_where[:, p, :] - Y_hat[:, p, :], axis=0).sum()
        r2s[p] = 1.0 - res / (tot + 1e-8) if tot > 1e-4 else 0.0
        vars_hat[p] = np.var(Y_hat[:, p, :], axis=0).sum()

    # Greedy orthogonal residual variance selection among clean controllable keypoints
    chosen: list[int] = []
    diags: list[dict[str, float]] = []
    basis_cols: list[np.ndarray] = []
    # Center predicted coordinates for residual orthogonality check
    Y_hat_c = Y_hat - Y_hat.mean(axis=0, keepdims=True)  # (N, P, 2)

    for _ in range(k_target):
        best_p, best_score = -1, -1.0
        for p in range(p_count):
            if p in chosen:
                continue
            cand = Y_hat_c[:, p, :]  # (N, 2)
            if basis_cols:
                B = np.concatenate(basis_cols, axis=1)  # (N, 2*m)
                coef, *_ = np.linalg.lstsq(B, cand, rcond=None)
                resid = cand - B @ coef
            else:
                resid = cand
            resid_var = float(np.var(resid, axis=0).sum())
            # Prefer keypoints with R^2 >= r2_threshold; fall back gracefully if none pass
            eligible = r2s[p] >= r2_threshold
            score = resid_var * (1.0 if eligible else 0.01 * max(r2s[p], 0.0))
            if score > best_score:
                best_score = score
                best_p = p
        if best_p < 0:
            break
        # Stop adding extra pointers if residual variance is negligible (already spanned)
        if chosen and best_score < 0.02:
            break
        chosen.append(best_p)
        basis_cols.append(Y_hat_c[:, best_p, :])
        diags.append({"detector": int(best_p), "r2": float(r2s[best_p]), "var_hat": float(vars_hat[best_p])})

    w_list, b_list = [], []
    for p in chosen:
        w_list.append(W_all[:-1, 2 * p : 2 * p + 2])
        b_list.append(W_all[-1, 2 * p : 2 * p + 2])
    coord_w = np.concatenate(w_list, axis=1).astype(np.float32)  # (D_plan, 2*K_ptr)
    coord_b = np.concatenate(b_list, axis=0).astype(np.float32)  # (2*K_ptr,)
    return coord_w, coord_b, chosen, diags


def settle_fes(
    model: FESWorldModel,
    patches: torch.Tensor,
    r2_threshold: float = 0.85,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Label-free LDA subspace extraction + automatic controllable spatial-pointer discovery."""
    raw, where_all = encode_raw_all(model, patches)  # (E, T, D), (E, T, P, 2)
    device = raw.device
    flat = raw.flatten(0, 1).cpu().numpy()  # (N, D)
    raw_where = where_all.flatten(0, 1).cpu().numpy()  # (N, P, 2)

    near_raw = same_state_distance(raw)
    grp = groups(flat, near_raw)
    centre_full, basis_full = directions(flat, grp)

    plan_dim = model.settings["plan_dim"]
    kept_cols = int((basis_full != 0).any(0).sum())
    kept_cols = max(1, min(kept_cols, plan_dim))
    basis_plan = np.zeros((flat.shape[1], plan_dim), dtype=np.float32)
    basis_plan[:, :kept_cols] = basis_full[:, :kept_cols].astype(np.float32)

    model.centre.copy_(torch.from_numpy(centre_full.astype(np.float32)).to(device))
    model.basis.copy_(torch.from_numpy(basis_plan).to(device))

    scaled = (raw - model.centre) @ model.basis
    step_scale = 2.0 * same_state_distance(scaled)
    model.basis /= max(step_scale, 1e-6)

    states = (raw - model.centre) @ model.basis
    near = same_state_distance(states)
    model.near.fill_(near)
    model.active_dims.fill_(kept_cols)

    z_np = states.flatten(0, 1).cpu().numpy()
    known = known_states(z_np, near)
    model.known = torch.from_numpy(known.astype(np.float32)).to(device)

    # Discover clean controllable spatial pointers and rebuild scene_predictor with exact `num_pointers`
    coord_w, coord_b, chosen, pointer_diags = _select_controllable_pointers(z_np, raw_where, kept_cols, r2_threshold)
    num_ptrs = len(chosen)
    model.settings["num_pointers"] = num_ptrs
    model.scene_predictor = EquivariantScenePredictor(
        dim=plan_dim,
        map_channels=model.settings["map_dim"] + 1,
        num_pointers=num_ptrs,
        hypotheses=model.settings["hypotheses"],
        action_dim=model.moves.shape[1],
        mode=model.settings["predictor_mode"],
    ).to(device)
    model.scene_predictor.coord_w.copy_(torch.from_numpy(coord_w).to(device))
    model.scene_predictor.coord_b.copy_(torch.from_numpy(coord_b).to(device))
    mask = torch.zeros(plan_dim, device=device)
    mask[:kept_cols] = 1.0
    model.scene_predictor.active_mask.copy_(mask)

    info = {
        "known_states": int(len(known)),
        "active_dims": int(kept_cols),
        "near": float(near),
        "num_pointers": int(num_ptrs),
        "pointers": pointer_diags,
    }
    print(
        f"[settle] {info['known_states']} controllable states along {kept_cols} dims, "
        f"near={near:.3f}, pointers={pointer_diags}",
        flush=True,
    )
    return states, info


def refine_fes(
    model: FESWorldModel,
    patches: torch.Tensor,
    states: torch.Tensor,
    actions: torch.Tensor,
    steps: int = 3000,
    batch: int = 256,
    lr: float = 1.5e-3,
    blur: float = 0.05,
    lambda_static: float = 0.2,
    pool_frames: int = 2,
    log_every: int = 500,
) -> dict[str, float]:
    """Stage-3: Freeze DynamicKeypointEncoder; jointly train StaticSceneEncoder + EquivariantScenePredictor.

    Samples two disjoint subsets of `pool_frames` frames from the same episode:
      - `M_1 = pool(subset_1)` feeds `scene_rollout_loss` (exact match to test-time `pool(start, goal)`).
      - `M_2 = pool(subset_2)` provides the cross-frame static invariance target `||M_1 - M_2||^2`.
    """
    device = states.device
    count, length = states.shape[:2]
    near = float(model.near.item())
    model.encoder.eval()
    for p in model.encoder.parameters():
        p.requires_grad_(False)

    # Fresh scene_encoder (keep coord_w/coord_b buffers on scene_predictor intact!)
    params = list(model.scene_encoder.parameters()) + list(model.scene_predictor.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    window = torch.arange(3, device=device)  # 2-step rollout windows, matching ETA-JEPA refine
    t0, last = time.time(), []

    for step in range(steps):
        model.scene_encoder.train()
        model.scene_predictor.train()
        width = 2.0 * near / (16.0 ** min(1.0, step / max(1.0, 0.7 * steps)))
        ep = torch.randint(count, (batch, 1), device=device)
        first = torch.randint(length - 2, (batch, 1), device=device)

        # Sample `pool_frames` random frames for M_1 and (if lambda_static > 0) `pool_frames` for M_2
        idx1 = torch.randint(length, (batch, pool_frames), device=device)
        m1 = model.scene_encoder.pool_patches(patches[ep, idx1])  # (B, C+1, 9, 9)

        error, surprise = scene_rollout_loss(
            model.scene_predictor,
            states[ep, first + window],
            actions[ep, first + window],
            m1,
            blur=blur,
            width=width,
        )

        if lambda_static > 0.0:
            idx2 = torch.randint(length, (batch, pool_frames), device=device)
            m2 = model.scene_encoder.pool_patches(patches[ep, idx2])
            static_loss = F.mse_loss(m1[:, :-1], m2[:, :-1])
        else:
            static_loss = torch.zeros((), device=device)

        loss = error + surprise + lambda_static * static_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

        parts = {
            "error": float(error.item()),
            "surprise": float(surprise.item()),
            "static": float(static_loss.item()),
            "width": float(width),
        }
        last = [*last[-99:], parts]
        if log_every and (step % log_every == 0 or step == steps - 1):
            print(
                f"[refine] {step:5d} err={parts['error']:.5f} surp={parts['surprise']:.4f} "
                f"static={parts['static']:.4f} w={width:.3f} ({time.time() - t0:.1f}s)",
                flush=True,
            )

    for p in model.encoder.parameters():
        p.requires_grad_(True)
    return {k: sum(p[k] for p in last) / len(last) for k in last[-1]}


class FESGraph:
    """Per-task scene-conditioned latent graph + exact Bellman DP planner.

    Starts ONLY from task frames (zero remembered training-state table by default!).
    Every transition query conditions on the task's static scene map `scene_map`.
    """

    def __init__(self, model: FESWorldModel, scene_map: torch.Tensor, seed_known: bool = False):
        self.model = model
        self.near = float(model.near.item())
        self.largest = 1_500 if int(model.active_dims.item()) <= 2 else LARGEST
        self.scene_map = scene_map  # (1, C_aug, 9, 9) on model device
        moves = len(model.moves)
        hyps = model.settings["hypotheses"]
        dim = model.settings["plan_dim"]
        self.count = 0
        self.states = np.zeros((256, dim), np.float32)
        self.after = np.full((256, moves, hyps), -1, dtype=np.int64)
        self.chance = np.zeros((256, moves, hyps), np.float32)
        self.asked = np.zeros(256, bool)
        self.seen = np.zeros(256, bool)
        if seed_known and len(model.known):
            self.find(model.known.cpu().numpy(), seen=True)

    def match(self, latent: np.ndarray) -> np.ndarray:
        nodes = np.full(len(latent), -1, dtype=np.int64)
        if not self.count:
            return nodes
        known = self.states[: self.count]
        for start in range(0, len(latent), 4096):
            part = latent[start : start + 4096]
            sq = (part**2).sum(1)[:, None] - 2.0 * (part @ known.T) + (known**2).sum(1)
            closest = sq.argmin(1)
            hit = sq[np.arange(len(part)), closest] < self.near**2
            nodes[start : start + 4096][hit] = closest[hit]
        return nodes

    def find(self, latent: np.ndarray, seen: bool = False) -> np.ndarray:
        nodes = self.match(latent)
        if seen:
            for row in np.flatnonzero(nodes >= 0):
                if not self.seen[nodes[row]]:
                    self.states[nodes[row]] = latent[row]
                    self.seen[nodes[row]] = True
                    self.asked[nodes[row]] = False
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
        self.states[self.count] = latent
        self.seen[self.count] = seen
        self.count += 1
        return self.count - 1

    @torch.no_grad()
    def ask(self, nodes: np.ndarray) -> None:
        nodes = nodes[~self.asked[nodes]]
        if not len(nodes):
            return
        moves = self.model.moves
        n_nodes, n_moves = len(nodes), len(moves)
        states = torch.from_numpy(self.states[nodes]).to(moves.device)
        s_rep = states.repeat_interleave(n_moves, 0)
        a_rep = moves.repeat(n_nodes, 1)
        m_rep = self.scene_map.expand(n_nodes * n_moves, -1, -1, -1)
        outcomes, log_prob = self.model.scene_predictor(s_rep, a_rep, m_rep)
        outcomes = outcomes.unflatten(0, (n_nodes, n_moves)).cpu().numpy()
        chance = log_prob.exp().unflatten(0, (n_nodes, n_moves)).cpu().numpy()
        gaps = np.linalg.norm(outcomes[:, :, :, None] - outcomes[:, :, None], axis=-1)
        first = (gaps < self.near).argmax(-1)
        chance = np.stack([(chance * (first == m)).sum(-1) for m in range(chance.shape[-1])], -1)
        chance[chance < FLOOR] = 0.0
        denom = chance.sum(-1, keepdims=True)
        chance = np.where(denom > 0, chance / np.maximum(denom, 1e-8), 0.0)
        after = np.full(chance.shape, -1, dtype=np.int64)
        mask = chance > 0
        if mask.any():
            after[mask] = self.find(outcomes[mask])
        self.after[nodes] = after
        self.chance[nodes] = chance
        self.asked[nodes] = True

    def plan(self, start: int, goal: int, horizon: int) -> Plan:
        nodes = frontier = np.array([start], dtype=np.int64)
        sure, steps = False, 0
        while steps < horizon and len(frontier) and len(nodes) < self.largest:
            self.ask(frontier)
            steps += 1
            reached = np.unique(self.after[frontier])
            frontier = reached[(reached >= 0) & ~np.isin(reached, nodes)]
            nodes = np.concatenate([nodes, frontier])
            if goal in frontier and self.solve(nodes, goal, steps).within[steps, 0] > 1.0 - SURE:
                sure = True
                break
        plan = self.solve(nodes, goal, steps if sure else horizon)
        plan.sure = sure
        return plan

    def solve(self, nodes: np.ndarray, goal: int, horizon: int) -> Plan:
        order = np.argsort(nodes)
        after = self.after[nodes]
        index = order[np.searchsorted(nodes, after, sorter=order).clip(max=len(nodes) - 1)]
        after = np.where(nodes[index] == after, index, -1)
        chance = self.chance[nodes]
        arrived = nodes == goal
        within = np.zeros((horizon + 1, len(nodes)), np.float32)
        within[0] = arrived
        for k in range(1, horizon + 1):
            ahead = (chance * np.where(after >= 0, within[k - 1][after], 0.0)).sum(-1)
            within[k] = np.maximum(arrived, ahead.max(1))
        return Plan(nodes, order, after, chance, within)


class FESAgent:
    """Inference wrapper for a trained FESWorldModel.

    Supports optional `shuffle_scene_map=True` strictly as a falsification negative control
    (rotates scene maps across tasks so every task receives the wrong maze!).
    """

    def __init__(
        self,
        model: FESWorldModel,
        *,
        online_scene_refine: bool = True,
        replan_scene_delta: float = 0.25,
        seed_known: bool = False,
        shuffle_scene_map: bool = False,
    ):
        self.model = model.eval()
        self.moves = model.moves.cpu().numpy()
        self.online_scene_refine = online_scene_refine
        self.replan_scene_delta = replan_scene_delta
        self.seed_known = seed_known
        self.shuffle_scene_map = shuffle_scene_map

    @property
    def device(self) -> torch.device:
        return self.model.moves.device

    @torch.no_grad()
    def encode(self, frames: torch.Tensor) -> np.ndarray:
        return self.model(frames.to(self.device)).cpu().numpy()

    @torch.no_grad()
    def encode_scene_parts(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.scene_encoder.encode_frames(frames.to(self.device))


class FESRun:
    """Executes FESAgent on B independent tasks side-by-side (zero cross-task leakage)."""

    def __init__(self, agent: FESAgent, goal_frames: torch.Tensor, rng: np.random.Generator):
        self.agent = agent
        self.rng = rng
        self.n_tasks = len(goal_frames)
        self.goal_states = agent.encode(goal_frames)
        # Store per-task confidence-weighted running scene accumulators (initialized with goal frame)
        g_feat, g_conf = agent.encode_scene_parts(goal_frames)  # (B, C, 9, 9), (B, 1, 9, 9)
        if agent.shuffle_scene_map and self.n_tasks > 1:
            # Negative control: shift goal scene features cyclically so every task sees a mismatched maze
            g_feat = torch.roll(g_feat, shifts=1, dims=0)
            g_conf = torch.roll(g_conf, shifts=1, dims=0)
        # Keep list of observed (feat, conf) tensors per task for exact softmax confidence pooling
        self.obs_feats: list[list[torch.Tensor]] = [[g_feat[i]] for i in range(self.n_tasks)]
        self.obs_confs: list[list[torch.Tensor]] = [[g_conf[i]] for i in range(self.n_tasks)]
        self.scene_maps: list[torch.Tensor | None] = [None for _ in range(self.n_tasks)]
        self.graphs: list[FESGraph | None] = [None for _ in range(self.n_tasks)]
        self.plans: list[Plan | None] = [None for _ in range(self.n_tasks)]
        self.goals: list[int] = [-1 for _ in range(self.n_tasks)]
        self._step_idx = 0

    def _pool_task_scene(self, task: int) -> torch.Tensor:
        feats = torch.stack(self.obs_feats[task], dim=0)[None]  # (1, M, C, 9, 9)
        confs = torch.stack(self.obs_confs[task], dim=0)[None]  # (1, M, 1, 9, 9)
        return StaticSceneEncoder.pool(feats, confs)  # (1, C+1, 9, 9)

    def _node(self, task: int, state: np.ndarray) -> int:
        graph = self.graphs[task]
        assert graph is not None
        (node,) = graph.match(state[None])
        if node < 0 or not graph.seen[node]:
            (node,) = graph.find(state[None], seen=True)
            self.plans[task] = None
        return int(node)

    def act(self, frames: torch.Tensor, active: np.ndarray, steps_left: int) -> np.ndarray:
        states = self.agent.encode(frames)
        actions = np.zeros((len(states), self.agent.moves.shape[1]), np.float32)
        active_idx = np.flatnonzero(active)
        if not len(active_idx):
            return actions

        need_scene = self._step_idx == 0 or self.agent.online_scene_refine
        if need_scene:
            cur_feats, cur_confs = self.agent.encode_scene_parts(frames)
            if self.agent.shuffle_scene_map and self.n_tasks > 1:
                cur_feats = torch.roll(cur_feats, shifts=1, dims=0)
                cur_confs = torch.roll(cur_confs, shifts=1, dims=0)
        else:
            cur_feats = cur_confs = None

        for task in active_idx:
            if self.graphs[task] is None:
                assert cur_feats is not None and cur_confs is not None
                # Initial scene map pools (goal_frame, start_frame) -> exact parity with training!
                self.obs_feats[task].append(cur_feats[task])
                self.obs_confs[task].append(cur_confs[task])
                smap = self._pool_task_scene(task)
                self.scene_maps[task] = smap
                self.graphs[task] = FESGraph(self.agent.model, smap, seed_known=self.agent.seed_known)
                self.goals[task] = self._node(task, self.goal_states[task])
            elif self.agent.online_scene_refine and self._step_idx > 0 and self._step_idx <= 8:
                # Causal online refinement (helpful if L2 distractor occluded a door at t=0)
                assert cur_feats is not None and cur_confs is not None
                self.obs_feats[task].append(cur_feats[task])
                self.obs_confs[task].append(cur_confs[task])
                new_smap = self._pool_task_scene(task)
                old_smap = self.scene_maps[task]
                assert old_smap is not None
                max_diff = float((new_smap[:, :-1] - old_smap[:, :-1]).abs().max().item())
                if max_diff > self.agent.replan_scene_delta:
                    self.scene_maps[task] = new_smap
                    self.graphs[task] = FESGraph(self.agent.model, new_smap, seed_known=self.agent.seed_known)
                    self.goals[task] = self._node(task, self.goal_states[task])
                    self.plans[task] = None

            node = self._node(task, states[task])
            plan = self.plans[task]
            index = None if plan is None else plan.index(node)
            lost = (
                index is not None
                and plan.sure
                and plan.within[min(steps_left, len(plan.within) - 1), index] <= 1.0 - SURE
            )
            if index is None or lost:
                graph = self.graphs[task]
                assert graph is not None
                plan = graph.plan(node, self.goals[task], steps_left)
                self.plans[task] = plan
                index = 0
            chances = plan.moves(index, steps_left)
            sooner = np.where(chances[-1] >= chances[-1].max() - SURE, chances.sum(0), -np.inf)
            actions[task] = self.agent.moves[self.rng.choice(np.flatnonzero(sooner >= sooner.max() - SURE))]

        self._step_idx += 1
        return actions


class FESPlanner:
    """Adapter exposing FESAgent to `wmaudit.audit` and `wmaudit.rollout`."""

    def __init__(self, agent: FESAgent, seed: int = 0):
        self.agent = agent
        self.rng = np.random.default_rng([seed, 3])
        self.run: FESRun | None = None

    def start(self, bench) -> None:
        self.run = FESRun(self.agent, bench.tasks.goal_frames(), self.rng)

    def act(self, bench, active: np.ndarray, steps_left: int) -> np.ndarray:
        assert self.run is not None
        return self.run.act(bench.tasks.render(), active, steps_left)


def save_fes(model: FESWorldModel, meta: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "settings": model.settings,
            "weights": model.state_dict(),
            "meta": meta,
        },
        path,
    )


def load_fes(path: Path, device: torch.device | str = "cpu") -> FESWorldModel:
    saved = torch.load(path, map_location=device, weights_only=True)
    model = FESWorldModel(
        saved["weights"]["moves"],
        **saved["settings"],
        known=len(saved["weights"]["known"]),
    )
    model.load_state_dict(saved["weights"])
    return model.to(device).eval()
