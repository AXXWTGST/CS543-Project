import math

import torch
from torch.nn.functional import avg_pool2d, conv2d


def select_tensor(source, target_shape):
    """Select evenly spaced entries along each axis of one teacher tensor.

    >>> source = torch.arange(24).reshape(4, 6)
    >>> select_tensor(source, (2, 3)).tolist()
    [[0, 2, 4], [12, 14, 16]]
    >>> select_tensor(torch.arange(8), (3,)).tolist()
    [0, 4, 7]
    """
    if source.ndim != len(target_shape):
        raise ValueError(f"Rank mismatch: {source.shape} -> {target_shape}")

    selected = source
    for axis, (n, m) in enumerate(zip(source.shape, target_shape)):
        if n == m:
            continue
        if not 0 < m < n:
            raise ValueError(f"Cannot select {m} entries from axis {axis} of length {n}")
        if n % m == 0:
            indices = torch.arange(0, n, n // m, device=source.device)
        else:
            positions = torch.linspace(0, n - 1, m, device=source.device)
            indices = positions.round().long()
        selected = selected.index_select(axis, indices)
    return selected


def select_local_mean(source, target_shape, window_size):
    """Sample a matrix at the usual centers after averaging valid neighbors."""
    if source.ndim != 2 or len(target_shape) != 2:
        raise ValueError("Local mean selection requires a matrix")
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer")
    if window_size == 1:
        return select_tensor(source, target_shape)
    means = avg_pool2d(
        source[None, None], kernel_size=window_size, stride=1,
        padding=window_size // 2, count_include_pad=False,
    )[0, 0]
    return select_tensor(means, target_shape)


def select_gaussian(source, target_shape, window_size, sigma):
    """Average valid neighbors by Gaussian distance, then sample the usual centers."""
    if source.ndim != 2 or len(target_shape) != 2:
        raise ValueError("Gaussian selection requires a matrix")
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer")
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive")
    radius = window_size // 2
    offsets = torch.arange(-radius, radius + 1, device=source.device, dtype=source.dtype)
    weights = torch.exp(-0.5 * (offsets / sigma).square())
    kernel = torch.outer(weights, weights)[None, None]
    matrix = source[None, None]
    weighted = conv2d(matrix, kernel, padding=radius)
    mass = conv2d(torch.ones_like(matrix), kernel, padding=radius)
    return select_tensor((weighted / mass)[0, 0], target_shape)


def select_checkerboard(source, target_shape):
    """Pick one corner per 2x2 block using zero-based block coordinates.

    For (row + col) % 4, visit corners clockwise:
    1 = top left, 2 = top right, 3 = bottom right, 0 = bottom left.
    """
    if len(target_shape) != 2 or source.shape != tuple(2 * n for n in target_shape):
        raise ValueError("Checkerboard selection requires one 2x2 block per output entry")
    rows = torch.arange(target_shape[0], device=source.device)[:, None]
    cols = torch.arange(target_shape[1], device=source.device)
    phase = (rows + cols) % 4
    bottom = (phase == 3) | (phase == 0)
    right = (phase == 2) | (phase == 3)
    return source[2 * rows + bottom, 2 * cols + right]


def select_backbone(student, teacher, mlp_window=1, sigma=None, *, checkerboard=False):
    """Build a head-free initialization compatible with the paper's trainer."""
    if mlp_window < 1 or mlp_window % 2 == 0:
        raise ValueError("mlp_window must be a positive odd integer")
    selected = {}
    for name, target in student.state_dict().items():
        if name.startswith("head."):
            continue
        if name.endswith((".mlp.fc1.weight", ".mlp.fc2.weight")):
            if checkerboard:
                selected[name] = select_checkerboard(teacher[name], target.shape)
            elif sigma is None:
                selected[name] = select_local_mean(teacher[name], target.shape, mlp_window)
            else:
                selected[name] = select_gaussian(teacher[name], target.shape, mlp_window, sigma)
        else:
            selected[name] = select_tensor(teacher[name], target.shape)
    return selected


def initialize_from_teacher(student, teacher, mlp_window=1, sigma=None):
    """Initialize the student in place from a teacher state dictionary."""
    state = student.state_dict()
    state.update(select_backbone(student, teacher, mlp_window, sigma))
    student.load_state_dict(state, strict=True)


if __name__ == "__main__":
    from copy import deepcopy

    from safetensors.torch import load_file

    from models import build_student
    from prepare import ROOT, TEACHER

    baseline = build_student()
    selected = deepcopy(baseline)
    weights = load_file(ROOT / "weights" / TEACHER / "model.safetensors")
    initialize_from_teacher(selected, weights)

    assert torch.equal(selected.head.weight, baseline.head.weight)
    assert torch.equal(selected.head.bias, baseline.head.bias)
    expected = weights["blocks.0.mlp.fc1.weight"][::2, ::2]
    assert torch.equal(selected.blocks[0].mlp.fc1.weight, expected)
    with torch.no_grad():
        logits = selected.eval()(torch.zeros(1, 3, 224, 224))
    assert logits.shape == (1, 100) and logits.isfinite().all()
    print("Verified sampled FC1 weights, classifier head, and forward pass.")
