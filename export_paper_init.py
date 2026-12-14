"""Export an MLP weight-selection initialization for the authors' trainer."""

import argparse
import sys
from pathlib import Path

import torch

from selection import select_backbone


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-repo", type=Path, required=True)
    method = parser.add_mutually_exclusive_group(required=True)
    method.add_argument("--window", type=int)
    method.add_argument("--checkerboard", action="store_true")
    parser.add_argument("--sigma", type=float, help="Gaussian width in teacher matrix entries")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.checkerboard and args.sigma is not None:
        parser.error("--sigma requires --window")
    sys.path.insert(0, str(args.paper_repo.resolve()))
    import weight_selection as paper

    teacher = paper.timm.create_model("vit_small_patch16_224_in21k", pretrained=True)
    weights = select_backbone(paper.vit_tiny(), teacher.state_dict(),
                              1 if args.checkerboard else args.window, args.sigma,
                              checkerboard=args.checkerboard)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        torch.save(weights, output)


if __name__ == "__main__":
    main()
