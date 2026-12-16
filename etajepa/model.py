"""The world model: an encoder of frames, a predictor of the next latent state and an inverse model, trained as a JEPA.

There is no decoder and no reconstruction loss. The predictor proposes several next states with a probability each,
because a world can be random: a move may slip, or a gust of wind may follow it. The inverse model has to tell which
action was taken from the latent states before and after. It keeps the encoder from mapping every frame to the same
state, and it only asks for what actions change, so nothing rewards the encoder for keeping the rest.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def cut(frames: torch.Tensor, patch: int = 8) -> torch.Tensor:
    """(..., 3, H, W) frames -> (..., patches, 3 * patch * patch): the pixels of each patch, row by row of patches."""
    *batch, channels, height, width = frames.shape
    pixels = frames.reshape(-1, channels, height // patch, patch, width // patch, patch)
    return pixels.permute(0, 2, 4, 1, 3, 5).reshape(*batch, -1, channels * patch * patch)


class Encoder(nn.Module):
    """Frames to latent states: (N, 3, H, W) uint8 -> (N, D).

    The frame is cut into patches. Each of P detectors scores every patch and reports where its score stands out, as
    the mean position of the patches under a softmax of the scores. The scores of a frame are standardised first, so
    that a single patch that differs from the others stands out from the start of training. The latent state is a
    linear map of those positions, scaled so that each of its dimensions has a standard deviation of 1 over the
    training frames. So a latent state is made of positions in the frame, and something that moves across the frame
    moves the latent state along a straight line.

    Args:
        dim: D, the size of a latent state.
        points: P, the number of detectors.
        width: Of the two hidden layers that look at a patch.
        patch: Pixels along the side of a patch.
        size: Pixels along the side of a frame.
    """

    # Patches that the detectors score in one go. On Apple's GPUs, the gradient of the weights of a linear layer is
    # wrong, by a few percent or by far more, once the layer is applied to more than 32,768 rows (torch 2.9.1).
    ROWS = 16_384

    def __init__(self, dim: int = 16, points: int = 16, width: int = 128, patch: int = 8, size: int = 72):
        super().__init__()
        self.patch = patch
        self.detect = nn.Sequential(
            nn.Linear(3 * patch * patch, width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, points)
        )
        self.sharpness = nn.Parameter(torch.full((points,), 3.0))  # Of the softmax, for each detector.
        axis = torch.linspace(-1, 1, size // patch)
        self.register_buffer("positions", torch.cartesian_prod(axis, axis))  # (patches, 2) rows and columns.
        self.mix = nn.Linear(2 * points, dim, bias=False)
        self.scale = nn.BatchNorm1d(dim, affine=False)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.locate(cut(frames, self.patch))

    def locate(self, patches: torch.Tensor) -> torch.Tensor:
        """(N, patches, pixels) uint8, the frames cut into patches -> (N, D)."""
        return self.scale(self.mix(self.points(patches).flatten(1)))

    def points(self, patches: torch.Tensor) -> torch.Tensor:
        """(N, patches, pixels) uint8 -> (N, P, 2) where the score of each detector stands out, as a row and a column
        from -1 to 1."""
        pixels = patches.flatten(0, 1).float() / 127.5 - 1
        scores = torch.cat([self.detect(rows) for rows in pixels.split(self.ROWS)]).unflatten(0, patches.shape[:2])
        scores = (scores - scores.mean(1, keepdim=True)) / (scores.std(1, keepdim=True) + 1e-6)
        attention = (self.sharpness * scores).softmax(1)  # (N, patches, P), over the patches.
        return attention.transpose(1, 2) @ self.positions


class Map(nn.Module):
    """What each patch of a frame shows, kept where the patch is: (N, patches, pixels) uint8 -> (N, patches, C + 1).

    Like a detector, it describes a patch by its pixels alone. But nothing is pooled over the frame, so two walls that
    look alike stay two walls, which the keypoints of the encoder cannot keep apart. The last feature is 1 for every
    patch. Beyond the edge of the frame every feature reads 0 (see `look`), so the edge shows.

    Args:
        features: C, what is learned about a patch.
        width: Of the hidden layer that looks at a patch.
        patch: Pixels along the side of a patch.
    """

    def __init__(self, features: int = 4, width: int = 64, patch: int = 8):
        super().__init__()
        self.describe = nn.Sequential(nn.Linear(3 * patch * patch, width), nn.GELU(), nn.Linear(width, features))

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        pixels = patches.flatten(0, 1).float() / 127.5 - 1
        learned = torch.cat([self.describe(rows) for rows in pixels.split(Encoder.ROWS)])
        learned = learned.unflatten(0, patches.shape[:2])
        return torch.cat([learned, torch.ones_like(learned[..., :1])], -1)


def look(maps: torch.Tensor, places: torch.Tensor, positions: torch.Tensor, reach: int = 1) -> torch.Tensor:
    """What maps show at some places, and in the patches around them.

    A place need not be the centre of a patch. Between patches, it gets a mix of the closest ones in proportion to how
    close they are, and beyond the edge of the frame it gets 0.

    Args:
        maps: (N, patches, C) what each patch shows (see `Map`).
        places: (N, K, 2) the row and the column of each place, counted like `positions`.
        positions: (patches, 2) where the patches are: a square grid, row by row.
        reach: Patches to look at on each side of a place.

    Returns:
        (N, K * (2 * reach + 1) ** 2 * C) for each place, what its surroundings show, row by row.
    """
    step = positions[1, 1] - positions[0, 1]  # Between two patches that are next to each other.
    around = torch.arange(-reach, reach + 1, device=places.device, dtype=places.dtype)
    spots = (places[:, :, None] + step * torch.cartesian_prod(around, around)).flatten(1, 2)  # (N, K * W, 2)
    apart = (spots[:, :, None] - positions).abs() / step  # (N, K * W, patches, 2) in patches, along rows and columns.
    share = (1 - apart).clamp(min=0).prod(-1)  # 1 for the patch that a spot is the centre of.
    return (share @ maps).flatten(1)


class Predictor(nn.Module):
    """What an action may lead to: M hypotheses for the next latent state, and how likely each is.

    The hypotheses start out almost equal and equally likely. Training moves them apart only where what follows a
    state and an action varies (see `rollout_loss`). The probabilities come from a network of their own, so that
    learning them does not disturb the hypotheses.

    With `points`, the predictor is also shown a map of the frame (see `Map`): what it has at K places and in the
    patches around them. The places are those of the things that a latent state moves, read back from the state by the
    linear map `back` (see `train.keypoints`). So the predictor sees what is next to the agent wherever the agent is,
    and what it learns about a wall in one place holds in every other place.

    Args:
        dim: D, the size of a latent state.
        hypotheses: M.
        hidden: Width of the hidden layers.
        action_dim: A, the size of an action.
        features: What a map has for each patch.
        points: K, the places to look around. Without any, the predictor is shown no map.
        reach: Patches that it is shown on each side of a place.
        side: Patches along the side of a frame.
    """

    def __init__(
        self,
        dim: int = 16,
        hypotheses: int = 6,
        hidden: int = 256,
        action_dim: int = 2,
        features: int = 0,
        points: int = 0,
        reach: int = 1,
        side: int = 9,
    ):
        super().__init__()
        self.dim, self.hypotheses, self.reach = dim, hypotheses, reach
        given = dim + action_dim + points * (2 * reach + 1) ** 2 * features
        layers, size = [], given
        for _ in range(3):
            layers += [nn.Linear(size, hidden), nn.LayerNorm(hidden), nn.GELU()]
            size = hidden
        self.body = nn.Sequential(*layers)
        self.change = nn.Linear(hidden, hypotheses * dim)
        self.carry = nn.Linear(dim, dim, bias=False)  # What stays of the state. Everything at first.
        self.odds = nn.Sequential(
            nn.Linear(given, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hypotheses),
        )
        if points:
            axis = torch.linspace(-1, 1, side)
            self.register_buffer("positions", torch.cartesian_prod(axis, axis))  # As in the encoder.
            self.register_buffer("back", torch.zeros(dim + 1, 2 * points))  # Set from the training data.
        with torch.no_grad():
            nn.init.eye_(self.carry.weight)
            self.change.weight.copy_(self.change.weight[:dim].repeat(hypotheses, 1) + 0.01 * self.change.weight)
            self.change.bias.copy_(self.change.bias[:dim].repeat(hypotheses))
            self.odds[-1].weight.zero_()
            self.odds[-1].bias.zero_()

    def forward(
        self, state: torch.Tensor, action: torch.Tensor, maps: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(N, D) states and (N, A) actions -> (N, M, D) next states and (N, M) log-probabilities.

        A predictor with `points` also takes (N, patches, C) maps, one for each state.
        """
        given = [state, action]
        if maps is not None:
            places = (state @ self.back[:-1] + self.back[-1]).unflatten(-1, (-1, 2))  # (N, K, 2)
            given.append(look(maps, places, self.positions, self.reach))
        given = torch.cat(given, -1)
        change = self.change(self.body(given)).unflatten(-1, (self.hypotheses, self.dim))
        return self.carry(state)[..., None, :] + change, F.log_softmax(self.odds(given), -1)


class Inverse(nn.Module):
    """Which action was taken at a state, given the state that was reached some steps later.

    Args:
        dim: D, the size of a latent state.
        actions: The number of distinct actions in the training data.
        lags: The most steps between the two states.
        hidden: Width of the two hidden layers.
    """

    def __init__(self, dim: int, actions: int, lags: int, hidden: int = 256):
        super().__init__()
        self.lags = lags
        self.net = nn.Sequential(
            nn.Linear(2 * dim + lags, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, actions),
        )

    def forward(self, before: torch.Tensor, after: torch.Tensor, lag: torch.Tensor) -> torch.Tensor:
        """(N, D) states, (N, D) later states and (N,) steps between them, from 1 -> (N, actions) logits."""
        steps = F.one_hot(lag - 1, self.lags).to(before.dtype)
        return self.net(torch.cat([before, after, steps], -1))


class WorldModel(nn.Module):
    """The three networks, the actions to choose from, and what the training data says about the latent space: the
    directions along which its states differ, the distance below which two latent states are the same, and the
    distinct latent states of its frames.

    A latent state is what the encoder gives, moved by `centre` and mapped by `basis`. Both do nothing while the
    encoder trains. Afterwards they are set so that the smallest distance between two states is 1 (see `train.measure`).

    A model may also have a map of the frame, which its predictor is shown (see `Map` and `train.refine`). The audited
    models have none.

    Args:
        moves: (N, A) the distinct actions of the training data.
        dim: D, the size of a latent state.
        hypotheses: M, the next states that the predictor proposes.
        lags: The most steps between two states that the inverse model compares.
        known: How many distinct latent states the training frames have, once that is known.
        features: C, what the map learns about a patch. Without any, there is no map.
        points: K, the places around which the predictor is shown the map.
        reach: Patches that it is shown on each side of a place.
    """

    def __init__(
        self,
        moves: torch.Tensor,
        dim: int = 16,
        hypotheses: int = 6,
        lags: int = 4,
        known: int = 0,
        features: int = 0,
        points: int = 0,
        reach: int = 1,
    ):
        super().__init__()
        self.settings = {"dim": dim, "hypotheses": hypotheses, "lags": lags}
        self.encoder = Encoder(dim)
        self.predictor = Predictor(dim, hypotheses, action_dim=moves.shape[1])
        self.inverse = Inverse(dim, len(moves), lags)
        self.map = None
        self.register_buffer("moves", moves.clone())
        self.register_buffer("centre", torch.zeros(dim))  # These four are set after training, from the training data.
        self.register_buffer("basis", torch.eye(dim))
        self.register_buffer("near", torch.zeros(()))
        self.register_buffer("known", torch.zeros(known, dim))
        if features:
            self.draw(features, points, reach)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """(N, 3, H, W) uint8 frames -> (N, D) latent states."""
        return self.encode(cut(frames, self.encoder.patch))

    def encode(self, patches: torch.Tensor) -> torch.Tensor:
        """(N, patches, pixels) uint8, the frames cut into patches -> (N, D) latent states."""
        return (self.encoder.locate(patches) - self.centre) @ self.basis

    def draw(self, features: int, points: int, reach: int = 1) -> None:
        """Give the model a map that learns C features of a patch, and a new predictor that is shown the map around K
        places, `reach` patches to each side."""
        old, side = self.predictor, round(len(self.encoder.positions) ** 0.5)
        self.settings.update(features=features, points=points, reach=reach)
        self.map = Map(features, patch=self.encoder.patch).to(self.moves.device)
        self.predictor = Predictor(
            old.dim,
            old.hypotheses,
            action_dim=self.moves.shape[1],
            features=features + 1,
            points=points,
            reach=reach,
            side=side,
        ).to(self.moves.device)


def rollout_loss(
    predictor: Predictor,
    states: torch.Tensor,
    actions: torch.Tensor,
    blur: float,
    width: float,
    maps: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """How far the predictor's rollout from the first state is from the states that followed, and how surprised it is.

    Each hypothesis stands for the states within about `width` of it, and the hypotheses share what happened in
    proportion to how well they fit it. By its share, a hypothesis is pulled toward what happened, and the predictor
    learns to give it that share as its probability. So hypotheses closer together than `width` stay together, and one
    that is alone near an outcome takes all of it. The rollout continues from the hypothesis with the largest share,
    blurred, so that the predictor learns to build on its own output.

    Args:
        states: (B, T, D) latent states of T frames in a row, T at least 2.
        actions: (B, T, A), the action taken at each frame.
        blur: Standard deviation of the noise added to the state that the predictor sees.
        width: Of a hypothesis, as a distance in the latent space.
        maps: (B, patches, C) a map for each window, if the predictor is shown one (see `Map`).

    Returns:
        The squared error of the hypotheses and their negative log-probability, weighted by their shares and averaged
        over the steps.
    """
    batch, steps = states.shape[0], states.shape[1] - 1
    state, error, surprise = states[:, 0], 0.0, 0.0
    shown = () if maps is None else (maps,)
    for t in range(steps):
        hypotheses, log_probability = predictor(state + blur * torch.randn_like(state), actions[:, t], *shown)
        errors = (hypotheses - states[:, t + 1, None]).square().sum(-1)  # (B, M)
        share = (-errors / (2 * width**2)).softmax(1).detach()  # (B, M)
        error = error + (share * errors).sum(1).mean()
        surprise = surprise - (share * log_probability).sum(1).mean()
        state = hypotheses[torch.arange(batch), share.argmax(1)]
    return error / steps, surprise / steps


def jepa_loss(
    model: WorldModel,
    patches: torch.Tensor,
    actions: torch.Tensor,
    noise: float = 0.2,
    blur: float = 0.05,
    width: float = 0.2,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Predict the latent states of the next frames from the first one and the actions, and tell the actions back.

    Prediction: see `rollout_loss`. The encoder gets the same gradient as the predictor, so it pays for whatever it
    keeps that cannot be predicted.

    Inverse: for every two frames of the window, tell the action taken at the earlier one from their latent states.
    Gaussian noise is added to them first, so that states have to differ by more than `noise` to be told apart. A
    dimension of the latent space has a standard deviation of 1, so that asks for a share of it.

    Args:
        patches: (B, T, patches, pixels) uint8, the frames cut into patches (see `cut`), T at least 2.
        actions: (B, T, A), the action taken at each frame.
        noise: Standard deviation of the noise that the inverse model sees.
        blur: That of the noise that the predictor sees.
        width: Of the predictor's hypotheses.

    Returns:
        The loss, and its parts for the log.
    """
    batch, steps = patches.shape[0], patches.shape[1] - 1
    states = model.encoder.locate(patches.flatten(0, 1)).unflatten(0, patches.shape[:2])  # (B, T, D)
    error, surprise = rollout_loss(model.predictor, states, actions, blur, width)
    earlier, later = torch.triu_indices(steps + 1, steps + 1, 1, device=patches.device)  # Every two frames.
    taken = (actions[:, :, None] - model.moves).square().sum(-1).argmin(-1)  # (B, T) which move each action is.
    noisy = states + noise * torch.randn_like(states)
    lag = (later - earlier).expand(batch, -1)
    logits = model.inverse(noisy[:, earlier].flatten(0, 1), noisy[:, later].flatten(0, 1), lag.flatten())
    confusion = F.cross_entropy(logits, taken[:, earlier].flatten())
    parts = {"error": error.item(), "surprise": surprise.item(), "confusion": confusion.item()}
    return error + surprise + confusion, parts


def sigreg(states: torch.Tensor, slices: int = 256, knots: int = 17) -> torch.Tensor:
    """How far (N, D) latent states are from a standard Gaussian, on random directions (SIGReg, from LeJEPA).

    For each direction, the Epps-Pulley statistic: the distance between the characteristic function of the projected
    states and that of a Gaussian. LeWM uses it to keep the encoder from mapping every frame to the same state. Here it
    is only for comparison: it rewards the encoder for keeping anything that varies, noise included.
    """
    directions = torch.randn(states.shape[1], slices, device=states.device)
    directions = directions / directions.norm(dim=0)
    t = torch.linspace(0, 3, knots, device=states.device)
    x = (states @ directions)[..., None] * t  # (N, S, T)
    gaussian = torch.exp(-0.5 * t**2)
    error = ((x.cos().mean(0) - gaussian) ** 2 + x.sin().mean(0) ** 2) * gaussian  # (S, T)
    return torch.trapezoid(error, t, dim=-1).mean() * len(states)
