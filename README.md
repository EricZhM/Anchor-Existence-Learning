# AEL

Anchor-Existence Learning (AEL) trains a classifier from tuples `(x; x1, ..., xn, Z)`, where `Z=1` means at least one candidate shares the anchor class and `Z=0` means none do. This release is a minimal, standalone implementation of the core loss `L = L_AEL + lambda_prior * KL_perm(pi || mean f(x))`.

## Install

```bash
pip install -r requirements.txt
```

## Datasets

Supported datasets are loaded with `torchvision.datasets`:

`mnist`, `fashionmnist`, `kmnist`, `cifar10`, `stl10`

STL10 uses only `split="train"` and `split="test"`.

## Run

```bash
python ael.py --dataset mnist --device cuda:0
python ael.py --dataset fashionmnist --device cuda:0
python ael.py --dataset cifar10 --device cuda:0
python ael.py --dataset mnist --device cpu
```

## Main Parameters

`--data-root ./data` sets the dataset directory. `--download` is enabled by default. `--tuple-length` sets the total tuple length including the anchor. `--epochs`, `--steps-per-epoch`, `--tuple-batch-size`, and `--prior-batch-size` control training size. `--lambda-prior 0` disables the prior regularizer. `--eval-pair-max` limits random test pairs for Pair AUROC.

## Output Example

```text
Epoch 001/040 | loss=0.4281 | source=0.3915 | prior=0.0366 | ACC=82.47% | NMI=0.731 | ARI=0.706 | PairAUC=0.913
Training finished.
Final ACC-Hungarian: 82.47%
Final NMI: 0.731
Final ARI: 0.706
Final Pair AUROC: 0.913
```
