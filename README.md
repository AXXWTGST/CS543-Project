# CS543-Project

## Weight Selection for ViT-Tiny on CIFAR-100

Compare random initialization with evenly spaced weight selection from an
ImageNet-21K-pretrained ViT-Small. Both runs train the same ViT-Tiny and start
with a fresh 100-class head.

## Development order

Before development, run these commands from the repository root in WSL:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare.py
```

Preparation runs on CPU, verifies both CIFAR-100 splits,
and loads the local teacher checkpoint to check architecture compatibility.

1. Ze Yang implements `data.py` and the shared loop in `train.py`. Hold out
   5,000 training images, save the split indices, and use identical transforms,
   data order and training settings across runs.
2. In parallel, implement the shared timm student constructor in `models.py`.
   Xiaoxuan Li implements `selection.py` and checks keys, tensor shapes, and
   sampled values before loading the student backbone.
3. Run one pilot epoch for each initialization. Check forward/backward passes,
   validation logging, runtime and checkpoint resume. Use the pilot to choose
   one training budget for both runs.
4. Train both models. Save epoch and validation top-1 in each run's metrics.csv.
   Evaluate the final checkpoints on the official test set. Ze Yang uses
   `compare.py` to plot validation accuracy against epoch and tabulate test top-1.
5. If time permits, repeat with a fixed 25% subset of the 45,000 training
   examples. Reuse the full experiment's validation and test sets.

Local datasets, downloaded weights and run outputs belong in `data/`,
`weights/` and `runs/`. Run each initialization in a separate output directory.
