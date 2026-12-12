import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def split_indices(size, val_size, seed):
    """Return two lists of original dataset indices: training, then validation.

    >>> train, val = split_indices(10, 2, 42)
    >>> (len(train), len(val), sorted(train + val) == list(range(10)))
    (8, 2, True)
    >>> (train, val) == split_indices(10, 2, 42)
    True
    """
    generator = torch.Generator().manual_seed(seed)
    # TODO 1: Use torch.randperm with this generator to shuffle 0 ... size-1.
    # Slice the first val_size entries for validation and the rest for training.
    # Return both slices as Python lists, training first.
    order = torch.randperm(size, generator=generator)
    val_ids = order[:val_size].tolist()
    train_ids = order[val_size:].tolist()
    return train_ids, val_ids


def training_subset(train_indices, fraction):
    """Take a reproducible fraction of the already shuffled training indices.

    >>> training_subset([8, 2, 7, 5], 0.5)
    [8, 2]
    """
    if not 0 < fraction <= 1:
        raise ValueError("train_fraction must be in (0, 1]")
    # TODO 2: Keep the first floor(len(train_indices) * fraction) indices.
    # Keep at least one example. A fraction of 1 should return all indices.

    num_train = max(1, int(len(train_indices) * fraction))
    return train_indices[:num_train]


def build_loaders(*, data_root, split_seed, train_fraction, batch_size):
    """Return train, validation and test loaders using a reproducible split."""
    root = Path(data_root)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    full = datasets.CIFAR100(root, train=True, transform=transform)
    test = datasets.CIFAR100(root, train=False, transform=transform)

    split_file = root / f"cifar100-split-{split_seed}.json"
    if split_file.exists():
        split = json.loads(split_file.read_text())
    else:
        train_ids, val_ids = split_indices(len(full), 5000, split_seed)
        split = {"train": train_ids, "val": val_ids}
        with NamedTemporaryFile(mode="w", dir=root, delete=False) as tmp:
            json.dump(split, tmp)
        Path(tmp.name).replace(split_file)

    train = Subset(full, training_subset(split["train"], train_fraction))
    val = Subset(full, split["val"])
    generator = torch.Generator().manual_seed(split_seed)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, generator=generator),
        DataLoader(val, batch_size=batch_size),
        DataLoader(test, batch_size=batch_size),
    )


if __name__ == "__main__":
    train, val, test = build_loaders(
        data_root=Path(__file__).resolve().parent / "data",
        split_seed=42, train_fraction=1.0, batch_size=4,
    )
    images, labels = next(iter(train))
    assert tuple(len(loader.dataset) for loader in (train, val, test)) == (45000, 5000, 10000)
    assert images.shape == (4, 3, 224, 224) and labels.shape == (4,)
    assert labels.dtype == torch.long
    print("Verified split sizes and training batch.")
