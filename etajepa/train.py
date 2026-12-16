"""Train the world model of a level: `python -m etajepa.train l1`."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from etajepa.data import LEVELS, MOVES, episodes
from etajepa.model import Predictor, WorldModel, cut, jepa_loss, rollout_loss

RUNS = Path(__file__).parent.parent / "runs"  # The six audited models are in there, by the name of their level.
# The inverse model has learned nothing if its loss ends above this share of the loss of guessing. Runs that work end
# at 45 to 75% of it, and runs that fail at 100%.
LOST = 0.9
TRIES = 10  # Seeds to try before giving up on a level.


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def train(
    model: WorldModel, patches: torch.Tensor, actions: torch.Tensor, args: argparse.Namespace, loss_of=jepa_loss
) -> dict[str, float]:
    """Fit the world model to windows of the episodes. Returns the parts of the loss, averaged over the last 100 steps.

    Args:
        patches: (E, T, patches, pixels) uint8 on the training device, the frames cut into patches.
        actions: (E, T, A) float32.
        loss_of: The loss, called like `jepa_loss`. Another one is only used to see what this one contributes.
    """
    device, (count, length) = patches.device, patches.shape[:2]
    optimiser = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, args.lr, total_steps=args.steps, pct_start=0.05)
    window = torch.arange(args.lags + 1, device=device)
    started, last = time.time(), []
    for step in range(args.steps):
        episode = torch.randint(count, (args.batch, 1), device=device)
        first = torch.randint(length - args.lags, (args.batch, 1), device=device)
        noise = args.noise * min(1.0, (step + 1) / (args.warm * args.steps))
        loss, parts = loss_of(
            model.train(),
            patches[episode, first + window],
            actions[episode, first + window],
            noise,
            args.blur,
            args.noise,
        )
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        last = [*last[-99:], parts]
        if step % 250 == 0 or step == args.steps - 1:
            log = " ".join(f"{name} {value:.4f}" for name, value in parts.items())
            print(f"{step:5d} {log} ({time.time() - started:.0f} s)", flush=True)
    return {name: sum(parts[name] for parts in last) / len(last) for name in last[-1]}


def learn(patches: torch.Tensor, actions: torch.Tensor, args: argparse.Namespace) -> WorldModel:
    """Train a world model, and start over from other weights for as long as its encoder has found nothing.

    Some runs never find what the actions move among everything else that changes in the frames: on L2, 3 of the seeds
    0 to 9. The training data alone shows it, without a task or a state: the inverse model still guesses, so its loss
    is that of guessing, the logarithm of the number of moves. In a run that works, it is far below that after 100
    steps.

    Args:
        patches: (E, T, patches, pixels) uint8 on the training device, the frames cut into patches.
        actions: (E, T, A) float32.
        args: The settings. A run that fails is repeated with its seed plus 1000.
    """
    for seed in range(args.seed, args.seed + 1000 * TRIES, 1000):
        torch.manual_seed(seed)
        model = WorldModel(torch.from_numpy(MOVES), args.dim, args.hypotheses, args.lags).to(patches.device)
        confusion = train(model, patches, actions, args)["confusion"]
        if confusion < LOST * math.log(len(MOVES)):
            return model
        print(f"seed {seed}: the inverse model still guesses (loss {confusion:.3f}). Starting over.", flush=True)
    raise RuntimeError(f"the encoder found nothing that the actions move, with {TRIES} seeds")


def refine(
    model: WorldModel,
    states: torch.Tensor,
    actions: torch.Tensor,
    args: argparse.Namespace,
    patches: torch.Tensor | None = None,
) -> None:
    """Fit a new predictor to the latent states of the training frames, which no longer change.

    The predictor that trained with the encoder aimed at a moving target, and planning needs errors far below the
    distance between two states. The width of the hypotheses (see `rollout_loss`) starts at twice `model.near` and
    shrinks to an eighth of it. So all hypotheses first fit the mean of what follows a state and an action. Where there
    is more than one outcome, they then move apart, each to the outcome that it is closest to. With a small width from
    the start, some would stay between two outcomes for good.

    With `patches`, the model also gets a map of `args.map` features (see `model.Map`), and the predictor is shown it
    around the keypoints that the latent state moves (see `keypoints`). The map learns with the predictor, from the
    same loss: it keeps of a patch what helps to tell where a move leads. Each window is shown the map of another
    frame of its episode, drawn at random. What has moved since then is of no use to the predictor, and what stays in
    its place is. The latent states stay as they are.

    With `args.whole`, the predictor is shown the whole map instead, laid out from the middle of the frame wherever
    the keypoints are. That is only for comparison.

    Args:
        states: (E, T, D) the latent states of the training frames.
        actions: (E, T, A) float32.
        patches: (E, T, patches, pixels) uint8, the training frames cut into patches.
    """
    device, (count, length), near = states.device, states.shape[:2], model.near.item()
    old = model.predictor
    if patches is None:
        model.predictor = Predictor(old.dim, old.hypotheses, action_dim=actions.shape[-1]).to(device)
        learning = list(model.predictor.parameters())
    else:
        back, reach = keypoints(model, patches, states), 1
        if args.whole:  # One place that no state moves, the middle of the frame, and all of the frame around it.
            back, reach = torch.zeros(old.dim + 1, 2), round(patches.shape[2] ** 0.5) // 2
        model.draw(args.map, back.shape[1] // 2, reach)
        model.predictor.back.copy_(back)
        learning = [*model.predictor.parameters(), *model.map.parameters()]
    optimiser = torch.optim.AdamW(learning, args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, args.lr, total_steps=args.refine, pct_start=0.05)
    window = torch.arange(3, device=device)
    started = time.time()
    for step in range(args.refine):
        width = 2 * near / 16 ** min(1.0, step / (0.7 * args.refine))
        episode = torch.randint(count, (args.refine_batch, 1), device=device)
        first = torch.randint(length - 2, (args.refine_batch, 1), device=device)
        maps = None
        if patches is not None:
            other = torch.randint(length, (args.refine_batch,), device=device)
            maps = model.map(patches[episode[:, 0], other])
        error, surprise = rollout_loss(
            model.predictor, states[episode, first + window], actions[episode, first + window], args.blur, width, maps
        )
        optimiser.zero_grad(set_to_none=True)
        (error + surprise).backward()
        torch.nn.utils.clip_grad_norm_(learning, 1.0)
        optimiser.step()
        schedule.step()
        if step % 1000 == 0 or step == args.refine - 1:
            log = f"error {error.item():.5f} surprise {surprise.item():.4f} width {width:.3f}"
            print(f"predictor {step:5d} {log} ({time.time() - started:.0f} s)", flush=True)


CLOSE = 0.1  # Of a patch. A detector is read back from the latent state if it comes back this close, on average.


@torch.no_grad()
def keypoints(model: WorldModel, patches: torch.Tensor, states: torch.Tensor, batch: int = 2000) -> torch.Tensor:
    """Where in the frame the things are that a latent state moves, as a linear map from the state.

    The detectors of the encoder report positions, and a latent state is a linear map of them. Least squares reads
    each detector's position back from the latent states of the training frames. A detector that follows what the
    actions move comes back exactly. One that looks at what never moves, or at what the latent state has dropped,
    comes back as the same place for every state, and is left out. Detectors that come back as the same places count
    once.

    Args:
        patches: (E, T, patches, pixels) uint8, the training frames cut into patches.
        states: (E, T, D) their latent states.

    Returns:
        (D + 1, 2 K): a latent state with a 1 after it, times this, is the row and the column of each of K keypoints,
        from -1 to 1.
    """
    flat = patches.flatten(0, 1)
    points = torch.cat([model.encoder.points(flat[i : i + batch]) for i in range(0, len(flat), batch)])
    points = points.flatten(1).cpu().double().numpy()  # (N, 2 P)
    given = np.concatenate([states.flatten(0, 1).cpu().double().numpy(), np.ones((len(flat), 1))], 1)
    back = np.linalg.lstsq(given, points, rcond=None)[0]  # (D + 1, 2 P)
    step = 2 / (round(patches.shape[2] ** 0.5) - 1)  # Between two patches that are next to each other.
    missed = np.sqrt(((given @ back - points) ** 2).reshape(len(flat), -1, 2).sum(-1).mean(0)) / step  # (P,)
    known = np.concatenate([model.known.cpu().double().numpy(), np.ones((len(model.known), 1))], 1)
    places = (known @ back).reshape(len(known), -1, 2) / step  # (S, P, 2) at each state of the training data.
    moved = (places.max(0) - places.min(0)).max(-1)  # (P,) patches between the two states that are furthest apart.
    kept = []
    for point in np.flatnonzero((missed < CLOSE) & (moved >= 1)):
        if all(np.abs(places[:, point] - places[:, other]).max() > CLOSE for other in kept):
            kept.append(point)
    print(f"{len(kept)} keypoints that the latent state moves, of {len(missed)} detectors", flush=True)
    columns = [2 * point + axis for point in kept for axis in (0, 1)]
    return torch.from_numpy(back[:, columns]).float().to(states.device)


@torch.no_grad()
def encode(model: WorldModel, patches: torch.Tensor, batch: int = 2000) -> torch.Tensor:
    """(E, T, patches, pixels) frames cut into patches -> (E, T, D) latent states."""
    flat = patches.flatten(0, 1)
    states = torch.cat([model.encode(flat[i : i + batch]) for i in range(0, len(flat), batch)])
    return states.unflatten(0, patches.shape[:2])


def same_state_distance(states: torch.Tensor, lags: int = 8) -> float:
    """Below which distance two latent states are the same state, read from the training data alone.

    A few steps later, an episode is either in the state that it was in, or in another one. So the distances between
    the latent states of frames a few steps apart fall into two groups, with a gap between them. Half the shortest
    distance beyond the gap is the threshold: a predicted state may then be that far off and still be recognised.

    Args:
        states: (E, T, D) the latent states of the training frames.
        lags: Compare frames up to this many steps apart.
    """
    apart = [(states[:, lag:] - states[:, :-lag]).norm(dim=-1).flatten() for lag in range(1, lags + 1)]
    apart = torch.cat(apart).sort().values.cpu().numpy()
    apart = np.maximum(apart[int(0.01 * len(apart)) : int(0.99 * len(apart))], 1e-6)
    widest = np.diff(np.log(apart)).argmax()
    return float(apart[widest + 1]) / 2


def groups(states: np.ndarray, near: float) -> np.ndarray:
    """(N,) the number of the distinct state that each of (N, D) latent states is: a state closer than `near` to the
    first state of a group belongs to that group."""
    left, group, count = np.arange(len(states)), np.empty(len(states), int), 0
    while len(left):
        same = np.linalg.norm(states[left] - states[left[0]], axis=1) < near
        group[left[same]] = count
        left, count = left[~same], count + 1
    return group


def means(states: np.ndarray, group: np.ndarray) -> np.ndarray:
    """(K, D) the mean of each group of (N, D) states."""
    total = np.zeros((group.max() + 1, states.shape[1]))
    np.add.at(total, group, states)
    return total / np.bincount(group)[:, None]


def known_states(states: np.ndarray, near: float) -> np.ndarray:
    """(K, D) the distinct latent states among (N, D): the mean of each group (see `groups`)."""
    return means(states, groups(states, near))


CLEAR = 1e4  # How many times a direction's variance between states has to exceed its variance within a state.
FAINT = 1e-12  # The variance within a state counts as at least this share of the largest variance between states.


def directions(states: np.ndarray, group: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The directions of the latent space that tell the states of the training data apart, each scaled so that the
    states have a variance of 1 along it.

    The encoder keeps what its losses reward, by as much as they reward it. So something that matters a little, like
    the block that the agent can push, moves the latent state far less than the agent does. Here that scale is taken
    out. The directions are those of a linear discriminant analysis, with the distinct states as classes: along each
    of them, the states differ at least `CLEAR` times more than the frames of one state do. What is left out is what
    never changes, and what the encoder let through of things that come and go while the state stays the same.

    Args:
        states: (N, D) the latent states of the training frames, as the encoder gives them.
        group: (N,) the number of the distinct state that each is (see `groups`).

    Returns:
        (D,) a centre and (D, D) a basis: `(states - centre) @ basis` are the new states. Columns beyond the kept
        directions are zero.
    """
    states = states.astype(np.float64)
    centre, mean = states.mean(0), means(states, group)
    apart = (mean - centre) * np.sqrt(np.bincount(group) / len(states))[:, None]
    between, inside = apart.T @ apart, states - mean[group]
    floor = FAINT * np.linalg.eigvalsh(between)[-1]  # Rounding errors are far below it.
    scale, axes = np.linalg.eigh(inside.T @ inside / len(states) + floor * np.eye(states.shape[1]))
    even = axes / np.sqrt(scale)  # In these coordinates, the frames of a state vary by 1 in every direction.
    clear, turn = np.linalg.eigh(even.T @ between @ even)
    kept = np.flatnonzero(clear > CLEAR)[::-1]
    basis = np.zeros_like(axes)
    basis[:, : len(kept)] = even @ turn[:, kept] / np.sqrt(clear[kept])
    return centre, basis


def measure(model: WorldModel, patches: torch.Tensor) -> torch.Tensor:
    """Set what the model keeps of the training data (see `settle`), and return the (E, T, D) latent states of its
    frames."""
    model.centre.zero_()
    model.basis.copy_(torch.eye(len(model.basis)))
    return settle(model, encode(model.eval(), patches))


def settle(model: WorldModel, raw: torch.Tensor) -> torch.Tensor:
    """Set the directions that tell the states of the training data apart, scaled so that the closest two states are 1
    apart, and the distinct latent states of its frames.

    Args:
        raw: (E, T, D) what the encoder gives for the training frames.

    Returns:
        (E, T, D) their latent states.
    """
    flat = raw.flatten(0, 1).cpu().numpy()
    centre, basis = directions(flat, groups(flat, same_state_distance(raw)))
    model.centre.copy_(torch.from_numpy(centre))
    model.basis.copy_(torch.from_numpy(basis))
    model.basis /= 2 * same_state_distance((raw - model.centre) @ model.basis)
    states = (raw - model.centre) @ model.basis
    model.near.fill_(same_state_distance(states))
    known = known_states(states.flatten(0, 1).cpu().numpy(), model.near.item())
    model.known = torch.from_numpy(known).float().to(raw.device)
    kept = int((model.basis != 0).any(0).sum())
    print(f"{len(known)} states in the training data, along {kept} directions", flush=True)
    return states


def save(model: WorldModel, args: argparse.Namespace, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"settings": model.settings, "weights": model.state_dict(), "args": vars(args)}, path)


def load(path: Path, device: torch.device | str = "cpu") -> WorldModel:
    saved = torch.load(path, map_location=device, weights_only=True)
    model = WorldModel(saved["weights"]["moves"], **saved["settings"], known=len(saved["weights"]["known"]))
    model.load_state_dict(saved["weights"])
    return model.to(device).eval()


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a world model on a Grid9 level.")
    parser.add_argument("level", choices=LEVELS)
    parser.add_argument("--name", default=None, help="name of the run (default: the level)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dim", type=int, default=16, help="size of a latent state")
    parser.add_argument("--hypotheses", type=int, default=6, help="next states that the predictor proposes")
    parser.add_argument("--lags", type=int, default=4, help="steps that the predictor rolls out in training")
    parser.add_argument(
        "--noise", type=float, default=0.2, help="noise on the latent states that the inverse model sees"
    )
    parser.add_argument("--warm", type=float, default=0.1, help="share of the steps over which the noise grows")
    parser.add_argument("--blur", type=float, default=0.05, help="noise on the latent states that the predictor sees")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--refine", type=int, default=3000, help="steps that fit the predictor alone, at the end")
    parser.add_argument("--refine-batch", type=int, default=512)
    parser.add_argument(
        "--map", type=int, default=0, help="features of a map that the predictor is shown (default: none)"
    )
    parser.add_argument("--whole", action="store_true", help="show it the whole map, not what is around the keypoints")
    parser.add_argument("--lr", type=float, default=1e-3)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse(argv)
    device = pick_device(args.device)
    data = episodes(args.level)
    patches = cut(torch.from_numpy(data.frames).permute(0, 1, 4, 2, 3)).to(device)
    actions = torch.from_numpy(data.actions).to(device)
    path = RUNS / f"{args.name or args.level}.pt"
    model = learn(patches, actions, args)
    states = measure(model, patches)
    save(model, args, path)  # Already, so that the encoder is not lost if the next step fails.
    refine(model, states, actions, args, patches if args.map else None)
    save(model, args, path)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
