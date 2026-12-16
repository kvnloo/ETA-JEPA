"""The parts of the world model, on inputs whose answer is known."""

import numpy as np
import pytest
import torch
from torch import nn

from etajepa.model import Encoder, Predictor, WorldModel, cut, look, rollout_loss
from etajepa.train import directions, groups, keypoints, known_states, same_state_distance

BLUE = torch.tensor([38, 110, 235], dtype=torch.uint8)
GREEN = torch.tensor([40, 200, 60], dtype=torch.uint8)
RED = torch.tensor([220, 40, 40], dtype=torch.uint8)


def test_cut_keeps_the_pixels_of_a_patch_together():
    frames = torch.zeros(2, 3, 72, 72, dtype=torch.uint8)
    frames[1, 2, 8 * 4 + 3, 8 * 7 + 5] = 200  # Blue, in the patch of row 4 and column 7, at its pixel (3, 5).
    patches = cut(frames)
    assert patches.shape == (2, 81, 192)
    assert patches[1, 9 * 4 + 7, 64 * 2 + 8 * 3 + 5] == 200
    assert patches.sum() == 200


class Blueness(nn.Module):
    """Stands in for the detectors of an encoder: each scores a patch by how blue it is."""

    def __init__(self, points: int):
        super().__init__()
        self.points = points

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return (pixels[:, 128:].mean(1) - pixels[:, :64].mean(1))[:, None].expand(-1, self.points)


def test_a_detector_reports_where_its_patch_is():
    encoder = Encoder(dim=4, points=2).eval()
    encoder.detect = Blueness(points=2)
    with torch.no_grad():
        encoder.sharpness.fill_(50)
        encoder.mix.weight.copy_(torch.eye(4))  # The latent state is the two detectors' (row, column).
    cells = [(0, 0), (4, 7), (8, 2)]
    frames = torch.full((3, 3, 72, 72), 235, dtype=torch.uint8)
    for frame, (row, column) in zip(frames, cells):
        frame[:, 8 * row : 8 * row + 8, 8 * column : 8 * column + 8] = BLUE[:, None, None]
    expected = [[row / 4 - 1, column / 4 - 1] * 2 for row, column in cells]  # Rows and columns run from -1 to 1.
    np.testing.assert_allclose(encoder(frames).detach(), expected, atol=1e-3)


def test_hypotheses_start_out_together_and_equally_likely():
    torch.manual_seed(0)
    predictor = Predictor(dim=8, hypotheses=5)
    states = torch.randn(16, 8)
    after, log_probability = predictor(states, torch.randn(16, 2))
    apart = (after - after.mean(1, keepdim=True)).norm(dim=-1).max()
    moved = (after[:, 0] - states).norm(dim=-1).min()
    assert apart < 0.05 * moved
    np.testing.assert_allclose(log_probability.exp().detach(), 0.2, rtol=1e-6)


class Fixed(nn.Module):
    """A predictor that proposes the same next states with the same probabilities, whatever it is given."""

    def __init__(self, hypotheses: list[list[float]], chances: list[float]):
        super().__init__()
        self.hypotheses, self.chances = torch.tensor(hypotheses), torch.tensor(chances)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.hypotheses.expand(len(state), -1, -1), self.chances.log().expand(len(state), -1)


def test_hypotheses_share_what_happened_by_how_well_they_fit():
    states = torch.zeros(4, 2, 3)
    states[:, 1, 0] = 1  # One step, from (0, 0, 0) to (1, 0, 0).
    actions = torch.zeros(4, 2, 2)

    def loss(hypotheses, chances, width):
        error, surprise = rollout_loss(Fixed(hypotheses, chances), states, actions, blur=0, width=width)
        return error.item(), surprise.item()

    # One hypothesis is right and the other far off: the right one takes all of it.
    assert loss([[1, 0, 0], [5, 0, 0]], [0.25, 0.75], width=0.1) == pytest.approx((0, -np.log(0.25)), abs=1e-6)
    # Two are equally close, 0.1 away: half each.
    half = -(np.log(0.25) + np.log(0.75)) / 2
    assert loss([[1.1, 0, 0], [0.9, 0, 0]], [0.25, 0.75], width=0.1) == pytest.approx((0.01, half), abs=1e-6)
    # Wide hypotheses share with one that is 4 away: its share is 1 / (1 + exp(16 / 200)).
    share = 1 / (1 + np.exp(16 / 200))
    expected = (16 * share, -np.log(0.5))
    assert loss([[1, 0, 0], [5, 0, 0]], [0.5, 0.5], width=10) == pytest.approx(expected, abs=1e-5)


def walks(noise: float) -> torch.Tensor:
    """(50, 40, 2) latent states of random walks on a line of cells that are 1 apart, with a little noise."""
    rng = np.random.default_rng(0)
    cells = rng.integers(-1, 2, (50, 40)).cumsum(1)
    states = np.stack([cells, np.zeros_like(cells)], -1) + rng.normal(0, noise, (50, 40, 2))
    return torch.tensor(states, dtype=torch.float32)


@pytest.mark.parametrize("noise", [0, 1e-4, 1e-2])
def test_two_states_are_the_same_below_half_the_gap_between_states(noise):
    assert same_state_distance(walks(noise)) == pytest.approx(0.5, abs=5 * noise + 1e-6)


def test_known_states_are_the_distinct_ones():
    states = walks(noise=1e-2).flatten(0, 1).numpy()
    known = known_states(states, near=0.5)
    cells = np.unique(states[:, 0].round())
    assert len(known) == len(cells)
    np.testing.assert_allclose(np.sort(known[:, 0]), cells, atol=0.03)  # Each is the mean of its group.
    np.testing.assert_allclose(known[:, 1], 0, atol=0.03)


def test_directions_keep_what_tells_states_apart_however_faint():
    """Planted: two things on a 9x9 board each, one of which moves the latent state 50 times less than the other, and
    noise that changes from frame to frame along a direction of its own."""
    rng = np.random.default_rng(0)
    strong, faint = rng.integers(0, 9, (20_000, 2)), rng.integers(0, 3, (20_000, 2))
    noise = rng.normal(0, 0.3, (20_000, 1))
    mix, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    states = np.concatenate([strong, faint / 50, noise, np.zeros((20_000, 3))], 1) @ mix
    group = np.unique(np.concatenate([strong, faint], 1), axis=0, return_inverse=True)[1].ravel()
    centre, basis = directions(states, group)
    assert (basis != 0).any(0).tolist() == [True] * 4 + [False] * 4  # Not the noise, nor what never changes.
    new = (states - centre) @ basis
    np.testing.assert_allclose(new[:, :4].var(0), 1, rtol=1e-3)
    # The noise is gone: frames of the same state now have the same latent state.
    same = (strong[1:] == strong[0]).all(1) & (faint[1:] == faint[0]).all(1)
    assert same.sum() > 5
    np.testing.assert_allclose(new[1:][same], np.tile(new[0], (same.sum(), 1)), atol=0.02)
    # And the faint thing counts as much as the strong one: one step of either moves the state as far.
    step = [np.linalg.norm((np.eye(8)[i] * size) @ mix @ basis) for i, size in ((0, 1), (2, 1 / 50))]
    assert step[1] == pytest.approx(step[0] * np.sqrt(strong[:, 0].var() / faint[:, 0].var()), rel=0.05)


def test_groups_number_the_distinct_states():
    states = np.array([[0.0, 0], [3, 0], [0.1, 0], [3, 0.2], [0, 5]])
    assert groups(states, near=0.5).tolist() == [0, 1, 0, 1, 2]


def test_a_look_gives_what_a_map_shows_around_a_place():
    axis = torch.linspace(-1, 1, 9)
    positions = torch.cartesian_prod(axis, axis)
    maps = torch.arange(1.0, 82).reshape(1, 81, 1)  # The patch of row r and column c shows 9 r + c + 1.
    # The middle of the frame, its top left corner, and halfway between the middle patch and the one below it.
    places = torch.tensor([[[0, 0], [-1, -1], [0.125, 0]]])
    middle = torch.tensor([[31.0, 32, 33], [40, 41, 42], [49, 50, 51]])
    corner = torch.tensor([[0.0, 0, 0], [0, 1, 2], [0, 10, 11]])  # Beyond the edge there is nothing.
    shown = look(maps, places, positions).reshape(3, 3, 3)
    np.testing.assert_allclose(shown, torch.stack([middle, corner, middle + 4.5]), atol=1e-5)
    wide = look(maps, places[:, :1], positions, reach=2).reshape(5, 5)
    assert wide[0].tolist() == [21, 22, 23, 24, 25] and wide[:, 0].tolist() == [21, 30, 39, 48, 57]
    both = look(torch.cat([maps, -maps], -1), places, positions)  # Two features of each patch stay next to each other.
    np.testing.assert_allclose(both.reshape(27, 2), torch.stack([shown.flatten(), -shown.flatten()], 1), atol=1e-5)
    # Four patches to each side of the middle is the whole frame, patch by patch.
    np.testing.assert_allclose(look(maps, places[:, :1], positions, reach=4), maps.flatten(1), atol=1e-5)


class Colours(nn.Module):
    """Stands in for four detectors: two score a patch by how blue it is, one by how green and one by how red."""

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        red, green, blue = pixels[:, :64].mean(1), pixels[:, 64:128].mean(1), pixels[:, 128:].mean(1)
        return torch.stack([blue - red, blue - red, green - (red + blue) / 2, red - (green + blue) / 2], 1)


def test_keypoints_are_the_things_that_the_latent_state_moves():
    """Planted: the latent state is where the blue thing is. A green thing moves too, but the state has dropped it,
    and a red thing never moves. It is in the last column, where the other two never go, so it always shows."""
    rng = np.random.default_rng(0)
    blue, green = rng.integers(0, 8, (600, 2)), rng.integers(0, 8, (600, 2))
    frames = torch.full((600, 3, 72, 72), 255, dtype=torch.uint8)
    for frame, (row, column), (other_row, other_column) in zip(frames, blue, green):
        frame[:, 16:24, 64:72] = RED[:, None, None]
        frame[:, 8 * other_row : 8 * other_row + 8, 8 * other_column : 8 * other_column + 8] = GREEN[:, None, None]
        frame[:, 8 * row : 8 * row + 8, 8 * column : 8 * column + 8] = BLUE[:, None, None]
    model = WorldModel(torch.zeros(5, 2), dim=4).eval()
    model.encoder = Encoder(dim=4, points=4).eval()
    model.encoder.detect = Colours()
    with torch.no_grad():
        model.encoder.sharpness.fill_(50)
        model.encoder.mix.weight.zero_()
        model.encoder.mix.weight[0, 0] = model.encoder.mix.weight[1, 1] = 4  # The row and the column, in patches.
    patches = cut(frames)[None]
    with torch.no_grad():
        states = model.encode(patches[0])[None]
    model.known = torch.unique(states[0].round(decimals=3), dim=0)
    assert len(model.known) == 64
    back = keypoints(model, patches, states)
    assert back.shape == (5, 2)  # One keypoint: the two detectors of the blue thing count once.
    places = torch.cat([states[0], torch.ones(600, 1)], 1) @ back
    np.testing.assert_allclose(places, blue / 4 - 1, atol=1e-3)  # Rows and columns run from -1 to 1.
