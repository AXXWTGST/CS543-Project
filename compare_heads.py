"""Compare matching AugReg ImageNet-21K heads in the project environment."""
from pathlib import Path

import numpy as np


def load_head(size):
    from safetensors.numpy import load_file

    name = f"vit_{size}_patch16_224.augreg_in21k"
    folder = Path(__file__).resolve().parent / "weights" / name
    path = folder / "model.safetensors"
    if not path.exists():
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(f"timm/{name}", "model.safetensors", local_dir=folder)
    state = load_file(path)
    return state["head.weight"], state["head.bias"]


def compare(small, tiny):
    # Sample identical class pairs without allocating two C x C matrices.
    n = len(small[1])
    rng = np.random.default_rng(543)
    i = rng.integers(n, size=50000)
    j = (i + rng.integers(1, n, size=len(i))) % n
    stats = []
    for name, (w, b) in zip(("Small", "Tiny"), (small, tiny)):
        assert w.shape[0] == n and b.shape == (n,)
        print(name, w.shape, "W std", w.std(), "b mean", b.mean(), "b std", b.std())
        w = w - w.mean(axis=0)
        norms = np.linalg.norm(w, axis=1)
        unit = w / np.maximum(norms[:, None], 1e-12)
        cos = np.einsum("ij,ij->i", unit[i], unit[j])
        stats.append((b, norms, cos))
    for label, a, b in zip(("bias", "centered row norm", "class-pair cosine"), *stats):
        r = np.corrcoef(a, b)[0, 1] if a.std() and b.std() else float("nan")
        print(label, "Pearson r =", round(r, 5))


if __name__ == "__main__":
    compare(load_head("small"), load_head("tiny"))
