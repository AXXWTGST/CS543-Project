import torch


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


def initialize_from_teacher(student, teacher):
    """Initialize the student in place from a teacher state dictionary."""
    state = student.state_dict()
    for name, target in state.items():
        if name.startswith("head."):
            continue
        state[name] = select_tensor(teacher[name], target.shape)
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
