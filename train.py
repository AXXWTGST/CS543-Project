"""Shared ViT-Tiny training loop for the two initialization experiments."""

import argparse
import csv
from pathlib import Path

import torch
from safetensors.torch import load_file

from data import build_loaders
from models import build_student
from prepare import ROOT, TEACHER
from selection import initialize_from_teacher


def train_one_epoch(model, loader, optimizer, criterion, device):
    """Update the model for one epoch and return mean loss per image."""
    model.train()
    total_loss = 0.0
    num_images = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        # Clear old gradients, compute logits and cross-entropy,
        # backpropagate the loss, then update the parameters.
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # Accumulate the batch's contribution to total_loss and
        # num_images. criterion averages over the current batch, whose
        # size can differ from loader.batch_size on the last iteration.
        total_loss += loss.item() * images.size(0)
        num_images += images.size(0)
        
    return total_loss / num_images


@torch.no_grad()
def evaluate_top1(model, loader, device):
    """Return the fraction of images whose highest-scoring class is correct."""
    model.eval()
    correct = 0
    num_images = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        # From logits shaped [batch, classes], choose one class per
        # image. Count matches against labels and accumulate the image count.

        logits = model(images)
        predictions = logits.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        num_images += images.size(0)
    return correct / num_images


def checkpoint_state(epoch, model, optimizer, train_loader, device):
    """Capture the state needed to continue at the next epoch."""
    # Return a dict with epoch, model and optimizer state_dicts,
    # train_loader.generator state, and the CPU RNG state.
    # For CUDA training also include the current device's CUDA RNG state.
    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_loader_generator_state": train_loader.generator.get_state(),
        "cpu_rng_state": torch.get_rng_state(),
    }
    if device.type == "cuda":
        state["cuda_rng_state"] = torch.cuda.get_rng_state(device)
    return state


def restore_checkpoint(state, model, optimizer, train_loader, device):
    """Restore the state captured by checkpoint_state before the next epoch."""
    # TODO 6: Load model and optimizer state, then restore the loader generator
    # and CPU RNG. For CUDA, restore the saved RNG state on the target device.
    model.load_state_dict(state["model_state_dict"])
    optimizer.load_state_dict(state["optimizer_state_dict"])
    train_loader.generator.set_state(state["train_loader_generator_state"])
    torch.set_rng_state(state["cpu_rng_state"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng_state"], device)

def train(*, initialization, settings, output_dir):
    """Run a fresh experiment and log validation top-1 after each epoch."""
    torch.manual_seed(settings.seed)
    requested_device = getattr(settings, "device", "auto")
    if requested_device == "auto":
        requested_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested_device)
    print(f"Training device: {device}", flush=True)
    train_loader, val_loader, _ = build_loaders(
        data_root=ROOT / "data", split_seed=settings.seed,
        train_fraction=settings.train_fraction, batch_size=settings.batch_size,
    )
    model = build_student()
    resume = getattr(settings, "resume", False)
    if initialization == "selected" and not resume:
        teacher = load_file(str(ROOT / "weights" / TEACHER / "model.safetensors"))
        # Apply the existing initialize_from_teacher helper to this
        # student. Both experiments should start with the same fresh head.
        initialize_from_teacher(model, teacher, getattr(settings, "mlp_window", 1))
    model.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.lr)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.csv"
    start_epoch = 1
    if resume:
        state = torch.load(output_dir / "last.pt", map_location="cpu", weights_only=True)
        start_epoch = state["epoch"] + 1
        with metrics_path.open(newline="") as existing:
            epochs = [int(row["epoch"]) for row in csv.DictReader(existing)]
        if epochs != list(range(1, start_epoch)):
            raise ValueError("CSV epochs and checkpoint disagree; check the run directory")
        restore_checkpoint(state, model, optimizer, train_loader, device)
        del state

    with metrics_path.open("a" if resume else "x", newline="") as metrics:
        writer = csv.writer(metrics)
        if not resume:
            writer.writerow(["epoch", "train_loss", "val_top1"])
        for epoch in range(start_epoch, settings.epochs + 1):
            loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
            accuracy = evaluate_top1(model, val_loader, device)
            writer.writerow([epoch, loss, accuracy])
            metrics.flush()
            if resume or getattr(settings, "save_checkpoint", False):
                state = checkpoint_state(epoch, model, optimizer, train_loader, device)
                temporary = output_dir / "last.pt.tmp"
                torch.save(state, temporary)
                temporary.replace(output_dir / "last.pt")
            print(f"Epoch {epoch}: loss={loss:.4f}, val_top1={accuracy:.2%}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initialization", choices=["random", "selected"], required=True)
    parser.add_argument("--mlp-window", type=int, default=1,
                        help="Odd MLP averaging window for selected initialization (1, 3, 5, ...)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-checkpoint", action="store_true")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-fraction", type=float, default=1.0)
    args = parser.parse_args()
    train(initialization=args.initialization, settings=args, output_dir=args.output_dir)
