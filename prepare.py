"""Fetch and verify the shared experiment inputs. Run from the project venv."""

from pathlib import Path

import timm
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torchvision.datasets import CIFAR100


ROOT = Path(__file__).resolve().parent
TEACHER = "vit_small_patch16_224.augreg_in21k"


def main():
    print("Preparing CIFAR-100 on CPU...", flush=True)
    for train, expected in [(True, 50000), (False, 10000)]:
        dataset = CIFAR100(ROOT / "data", train=train, download=True)
        if len(dataset) != expected or len(dataset.classes) != 100:
            raise ValueError("Unexpected CIFAR-100 split or class count")
        print(f"Verified {expected} CIFAR-100 images")
        del dataset

    checkpoint = hf_hub_download(
        repo_id=f"timm/{TEACHER}",
        filename="model.safetensors",
        local_dir=ROOT / "weights" / TEACHER,
    )
    state = load_file(checkpoint)
    teacher = timm.create_model(TEACHER, pretrained=False, num_classes=state["head.weight"].shape[0])
    teacher.load_state_dict(state, strict=True)
    print(f"Verified teacher weights: {checkpoint}")


if __name__ == "__main__":
    main()
