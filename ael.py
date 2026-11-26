"""Minimal public implementation of Anchor-Existence Learning (AEL).

Training labels are used only to construct tuple labels Z, estimate the class
prior, and evaluate clustering metrics. They are never passed into the model or
used as pairwise same-class labels in the training loss.
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models, transforms


EPS = 1e-7
GRAY_DATASETS = {"mnist", "fashionmnist", "kmnist"}
DATASETS = ("mnist", "fashionmnist", "kmnist", "cifar10", "stl10")
GRAY_STATS = {
    "mnist": ((0.1307,), (0.3081,)),
    "fashionmnist": ((0.2860,), (0.3530,)),
    "kmnist": ((0.1904,), (0.3475,)),
}
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2023, 0.1994, 0.2010)
STL10_MEAN = CIFAR_MEAN
STL10_STD = CIFAR_STD


# Reproducibility
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(device_arg: str) -> torch.device:
    device = torch.device(device_arg)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA device, but CUDA is not available.")
    return device


# Dataset loading
def num_classes(dataset: str) -> int:
    if dataset not in DATASETS:
        raise ValueError(f"Unsupported dataset: {dataset}")
    return 10


def train_transform(dataset: str) -> transforms.Compose:
    if dataset in GRAY_DATASETS:
        mean, std = GRAY_STATS[dataset]
        return transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    if dataset == "stl10":
        return transforms.Compose(
            [
                transforms.Resize(32),
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(STL10_MEAN, STL10_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
        ]
    )


def eval_transform(dataset: str) -> transforms.Compose:
    if dataset in GRAY_DATASETS:
        mean, std = GRAY_STATS[dataset]
        ops = [transforms.ToTensor(), transforms.Normalize(mean, std)]
    else:
        mean, std = STL10_MEAN if dataset == "stl10" else CIFAR_MEAN, STL10_STD if dataset == "stl10" else CIFAR_STD
        ops = []
        if dataset == "stl10":
            ops.append(transforms.Resize(32))
        ops.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
    return transforms.Compose(ops)


def load_dataset(dataset: str, root: Path, train: bool, transform, download: bool) -> Dataset:
    if dataset == "mnist":
        return datasets.MNIST(root=str(root), train=train, transform=transform, download=download)
    if dataset == "fashionmnist":
        return datasets.FashionMNIST(root=str(root), train=train, transform=transform, download=download)
    if dataset == "kmnist":
        return datasets.KMNIST(root=str(root), train=train, transform=transform, download=download)
    if dataset == "cifar10":
        return datasets.CIFAR10(root=str(root), train=train, transform=transform, download=download)
    if dataset == "stl10":
        split = "train" if train else "test"
        return datasets.STL10(root=str(root), split=split, transform=transform, download=download)
    raise ValueError(f"Unsupported dataset: {dataset}")


def get_targets(dataset: Dataset) -> torch.Tensor:
    if hasattr(dataset, "targets"):
        return torch.as_tensor(dataset.targets, dtype=torch.long)
    if hasattr(dataset, "labels"):
        return torch.as_tensor(dataset.labels, dtype=torch.long)
    raise AttributeError("Could not find dataset targets/labels.")


def class_prior(labels: torch.Tensor, k: int) -> torch.Tensor:
    counts = torch.bincount(labels.cpu(), minlength=k).float()
    return counts / counts.sum()


def fetch_batch(dataset: Dataset, indices: np.ndarray, device: torch.device) -> torch.Tensor:
    images = [dataset[int(idx)][0] for idx in indices]
    return torch.stack(images, dim=0).to(device, non_blocking=True)


# Model definition
class GrayCNN(nn.Module):
    def __init__(self, k: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, k),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_resnet18_cifar(k: int) -> nn.Module:
    try:
        model = models.resnet18(weights=None)
    except TypeError:
        model = models.resnet18(pretrained=False)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, k)
    return model


def make_model(dataset: str, k: int) -> nn.Module:
    if dataset in GRAY_DATASETS:
        return GrayCNN(k)
    return make_resnet18_cifar(k)


# AEL tuple sampling
def sample_ael_tuples(
    labels: torch.Tensor,
    tuple_batch_size: int,
    tuple_length: int,
    exclude_anchor_index: bool = False,
) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    if tuple_length < 2:
        raise ValueError("--tuple-length must include anchor plus at least one candidate.")
    n = int(labels.shape[0])
    candidates_per_tuple = tuple_length - 1
    anchor_idx = np.random.randint(0, n, size=tuple_batch_size, dtype=np.int64)
    candidate_idx = np.empty((tuple_batch_size, candidates_per_tuple), dtype=np.int64)
    for row, anchor in enumerate(anchor_idx):
        if exclude_anchor_index:
            offsets = np.random.randint(1, n, size=candidates_per_tuple, dtype=np.int64)
            candidate_idx[row] = (int(anchor) + offsets) % n
        else:
            candidate_idx[row] = np.random.randint(0, n, size=candidates_per_tuple, dtype=np.int64)
    labels_np = labels.cpu().numpy()
    same = labels_np[candidate_idx] == labels_np[anchor_idx][:, None]
    z = torch.from_numpy(same.any(axis=1).astype(np.float32))
    return anchor_idx, candidate_idx, z


def fetch_tuple_images(
    dataset: Dataset,
    anchor_idx: np.ndarray,
    candidate_idx: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_anchor = fetch_batch(dataset, anchor_idx, device)
    flat_candidate_idx = candidate_idx.reshape(-1)
    x_candidate = fetch_batch(dataset, flat_candidate_idx, device)
    shape = (candidate_idx.shape[0], candidate_idx.shape[1], *x_candidate.shape[1:])
    return x_anchor, x_candidate.view(shape)


# AEL source probability
def beta_from_prior(pi: torch.Tensor, tuple_length: int) -> torch.Tensor:
    if pi.ndim != 1:
        raise ValueError("pi must be a length-K vector.")
    if tuple_length < 2:
        raise ValueError("tuple_length must include an anchor and at least one candidate.")
    candidate_count = tuple_length - 1
    # Paper Eq. (2): beta_{n,k} = 1 - (1 - pi_k)^(n - 1), where n is
    # the number of candidates and the selected candidate is excluded.
    return 1.0 - torch.pow(1.0 - pi, candidate_count - 1)


def ael_probability(
    anchor_probs: torch.Tensor,
    candidate_probs: torch.Tensor,
    beta: torch.Tensor,
    eps: float = EPS,
) -> torch.Tensor:
    if beta.ndim != 1:
        raise ValueError("beta must be a length-K tensor.")
    beta = beta.to(device=anchor_probs.device, dtype=anchor_probs.dtype)
    inner = beta.view(1, 1, -1) + (1.0 - beta).view(1, 1, -1) * candidate_probs
    q = torch.sum(anchor_probs.unsqueeze(1) * inner, dim=2)
    return q.clamp(min=eps, max=1.0 - eps)


def ael_source_loss(q: torch.Tensor, z: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    target = z.view(-1, 1).expand_as(q).to(dtype=q.dtype, device=q.device)
    loss = -(target * torch.log(q) + (1.0 - target) * torch.log(1.0 - q)).mean(dim=1).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("AEL source loss is not finite.")
    return loss


# Prior regularization
@torch.no_grad()
def prior_coordinate_alignment(
    prior: torch.Tensor,
    predicted_marginal: torch.Tensor,
    eps: float = EPS,
) -> torch.Tensor:
    cost = -(
        prior.detach().cpu().double().view(-1, 1)
        * torch.log(predicted_marginal.detach().cpu().double().view(1, -1) + eps)
    )
    row_ind, col_ind = linear_sum_assignment(cost.numpy())
    perm = torch.empty(prior.numel(), dtype=torch.long)
    for row, col in zip(row_ind, col_ind):
        perm[int(row)] = int(col)
    return perm


def align_transition_to_coordinates(beta: torch.Tensor, prior_to_coordinate: torch.Tensor) -> torch.Tensor:
    """Place each class-prior transition coefficient on its aligned output coordinate."""
    if beta.ndim != 1 or prior_to_coordinate.ndim != 1 or beta.numel() != prior_to_coordinate.numel():
        raise ValueError("beta and prior_to_coordinate must be length-K vectors.")
    prior_to_coordinate = prior_to_coordinate.to(device=beta.device, dtype=torch.long)
    if not torch.equal(torch.sort(prior_to_coordinate).values, torch.arange(beta.numel(), device=beta.device)):
        raise ValueError("prior_to_coordinate must be a permutation of 0, ..., K-1.")
    beta_by_coordinate = torch.empty_like(beta)
    beta_by_coordinate[prior_to_coordinate] = beta
    return beta_by_coordinate


def prior_regularizer(
    probs: torch.Tensor,
    pi: torch.Tensor,
    eps: float = EPS,
    prior_to_coordinate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    pi = pi.to(device=probs.device, dtype=probs.dtype)
    mu = probs.mean(dim=0).clamp(min=eps)
    mu = mu / mu.sum()
    if prior_to_coordinate is None:
        prior_to_coordinate = prior_coordinate_alignment(pi, mu, eps)
    prior_to_coordinate = prior_to_coordinate.to(device=probs.device, dtype=torch.long)
    mu_aligned = mu[prior_to_coordinate]
    loss = torch.sum(pi * (torch.log(pi + eps) - torch.log(mu_aligned + eps)))
    if not torch.isfinite(loss):
        raise FloatingPointError("Prior regularizer is not finite.")
    return loss


def finite_gradients(parameters) -> bool:
    for param in parameters:
        if param.grad is not None and not torch.isfinite(param.grad).all():
            return False
    return True


# Evaluation
@torch.no_grad()
def predict_probs(model: nn.Module, dataset: Dataset, batch_size: int, device: torch.device, num_workers: int) -> tuple[torch.Tensor, torch.Tensor]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.eval()
    probs_chunks = []
    label_chunks = []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        probs = torch.softmax(model(images), dim=1)
        probs_chunks.append(probs.cpu())
        label_chunks.append(labels.cpu().long())
    return torch.cat(probs_chunks, dim=0), torch.cat(label_chunks, dim=0)


def hungarian_acc(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    confusion = np.zeros((k, k), dtype=np.int64)
    for pred, true in zip(y_pred, y_true):
        if 0 <= pred < k and 0 <= true < k:
            confusion[pred, true] += 1
    rows, cols = linear_sum_assignment(-confusion)
    return float(confusion[rows, cols].sum() / len(y_true))


def pair_auroc(probs: torch.Tensor, labels: torch.Tensor, max_pairs: int) -> float:
    if max_pairs <= 0 or len(labels) < 2:
        return float("nan")
    n = int(labels.shape[0])
    idx_i = np.random.randint(0, n, size=int(max_pairs), dtype=np.int64)
    offsets = np.random.randint(1, n, size=int(max_pairs), dtype=np.int64)
    idx_j = (idx_i + offsets) % n
    probs_np = probs.numpy()
    labels_np = labels.numpy()
    y_pair = (labels_np[idx_i] == labels_np[idx_j]).astype(np.int64)
    if np.unique(y_pair).size < 2:
        return float("nan")
    score = np.sum(probs_np[idx_i] * probs_np[idx_j], axis=1).astype(np.float64)
    return float(roc_auc_score(y_pair, score))


@torch.no_grad()
def evaluate(
    model: nn.Module,
    test_dataset: Dataset,
    k: int,
    batch_size: int,
    device: torch.device,
    num_workers: int,
    eval_pair_max: int,
) -> dict[str, float]:
    probs, labels = predict_probs(model, test_dataset, batch_size, device, num_workers)
    pred = torch.argmax(probs, dim=1).numpy()
    y = labels.numpy()
    return {
        "acc": hungarian_acc(y, pred, k),
        "nmi": float(normalized_mutual_info_score(y, pred)),
        "ari": float(adjusted_rand_score(y, pred)),
        "pair_auc": pair_auroc(probs, labels, eval_pair_max),
    }


# Training
def print_startup(args: argparse.Namespace, train_labels: torch.Tensor, test_dataset: Dataset, pi: torch.Tensor, beta: torch.Tensor, k: int, device: torch.device) -> None:
    print(f"Dataset: {args.dataset}", flush=True)
    print(f"Number of classes: {k}", flush=True)
    print(f"Training samples: {len(train_labels)}", flush=True)
    print(f"Test samples: {len(test_dataset)}", flush=True)
    print(f"Class prior: {[round(float(v), 6) for v in pi.tolist()]}", flush=True)
    print(f"Beta vector: {[round(float(v), 6) for v in beta.tolist()]}", flush=True)
    print(f"Tuple length: {args.tuple_length}", flush=True)
    print(f"Device: {device}", flush=True)


def train(args: argparse.Namespace) -> None:
    if args.tuple_length < 2:
        raise ValueError("--tuple-length must be at least 2.")
    set_seed(args.seed)
    device = choose_device(args.device)
    k = num_classes(args.dataset)

    train_dataset = load_dataset(args.dataset, args.data_root, True, train_transform(args.dataset), args.download)
    test_dataset = load_dataset(args.dataset, args.data_root, False, eval_transform(args.dataset), args.download)
    train_labels = get_targets(train_dataset)
    pi = class_prior(train_labels, k)
    beta = beta_from_prior(pi, args.tuple_length)
    print_startup(args, train_labels, test_dataset, pi, beta, k, device)

    model = make_model(args.dataset, k).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    pi_t = pi.to(device)
    beta_t = beta.to(device)
    identity_alignment = torch.arange(k, device=device)
    uniform_prior = bool(torch.allclose(pi_t, pi_t.mean().expand_as(pi_t)))
    final_metrics: Optional[dict[str, float]] = None

    for epoch in range(1, args.epochs + 1):
        # The paper uses identity alignment in epoch 1 and then updates the
        # prior-to-output-coordinate assignment once per epoch. Uniform priors
        # need no assignment because all transition coefficients coincide.
        prior_to_coordinate = identity_alignment
        if epoch > 1 and not uniform_prior:
            model.eval()
            with torch.no_grad():
                alignment_idx = np.random.randint(
                    0, len(train_dataset), size=args.prior_batch_size, dtype=np.int64
                )
                alignment_images = fetch_batch(train_dataset, alignment_idx, device)
                alignment_probs = torch.softmax(model(alignment_images), dim=1)
                predicted_marginal = alignment_probs.mean(dim=0)
            prior_to_coordinate = prior_coordinate_alignment(pi_t, predicted_marginal, EPS).to(device)
        beta_by_coordinate = align_transition_to_coordinates(beta_t, prior_to_coordinate)

        model.train()
        total_sum = 0.0
        source_sum = 0.0
        prior_sum = 0.0

        for _ in range(args.steps_per_epoch):
            anchor_idx, candidate_idx, z_cpu = sample_ael_tuples(train_labels, args.tuple_batch_size, args.tuple_length)
            if candidate_idx.shape != (args.tuple_batch_size, args.tuple_length - 1):
                raise RuntimeError("Tuple candidate shape check failed.")
            x_anchor, x_candidate = fetch_tuple_images(train_dataset, anchor_idx, candidate_idx, device)
            z = z_cpu.to(device=device, dtype=torch.float32)

            anchor_probs = torch.softmax(model(x_anchor), dim=1)
            flat_candidate = x_candidate.view(-1, *x_candidate.shape[2:])
            candidate_probs = torch.softmax(model(flat_candidate), dim=1).view(args.tuple_batch_size, args.tuple_length - 1, k)

            q = ael_probability(anchor_probs, candidate_probs, beta_by_coordinate, EPS)
            if not bool(((q >= EPS) & (q <= 1.0 - EPS)).all()):
                raise FloatingPointError("AEL source probability is outside [eps, 1-eps].")
            loss_source = ael_source_loss(q, z, EPS)

            loss_prior = loss_source.new_tensor(0.0)
            if args.lambda_prior > 0.0:
                prior_idx = np.random.randint(0, len(train_dataset), size=args.prior_batch_size, dtype=np.int64)
                x_prior = fetch_batch(train_dataset, prior_idx, device)
                prior_probs = torch.softmax(model(x_prior), dim=1)
                loss_prior = prior_regularizer(
                    prior_probs, pi_t, prior_to_coordinate=prior_to_coordinate, eps=EPS
                )
            loss = loss_source + args.lambda_prior * loss_prior
            if not torch.isfinite(loss):
                raise FloatingPointError("Total loss is not finite.")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not finite_gradients(model.parameters()):
                raise FloatingPointError("Non-finite gradients detected.")
            optimizer.step()

            total_sum += float(loss.detach().cpu())
            source_sum += float(loss_source.detach().cpu())
            prior_sum += float(loss_prior.detach().cpu())

        final_metrics = evaluate(
            model,
            test_dataset,
            k,
            args.prior_batch_size,
            device,
            args.num_workers,
            args.eval_pair_max,
        )
        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} | "
            f"loss={total_sum / args.steps_per_epoch:.4f} | "
            f"source={source_sum / args.steps_per_epoch:.4f} | "
            f"prior={prior_sum / args.steps_per_epoch:.4f} | "
            f"ACC={100.0 * final_metrics['acc']:.2f}% | "
            f"NMI={final_metrics['nmi']:.3f} | "
            f"ARI={final_metrics['ari']:.3f} | "
            f"PairAUC={final_metrics['pair_auc']:.3f}",
            flush=True,
        )

    if final_metrics is None:
        raise RuntimeError("Training ended before evaluation.")
    print("Training finished.", flush=True)
    print(f"Final ACC-Hungarian: {100.0 * final_metrics['acc']:.2f}%", flush=True)
    print(f"Final NMI: {final_metrics['nmi']:.3f}", flush=True)
    print(f"Final ARI: {final_metrics['ari']:.3f}", flush=True)
    print(f"Final Pair AUROC: {final_metrics['pair_auc']:.3f}", flush=True)


# Command-line interface
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal Anchor-Existence Learning (AEL).")
    parser.add_argument("--dataset", choices=DATASETS, default="mnist")
    parser.add_argument("--data-root", type=Path, default=Path("./data"))
    parser.add_argument("--download", action="store_true", default=True)
    parser.add_argument("--tuple-length", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--steps-per-epoch", type=int, default=200)
    parser.add_argument("--tuple-batch-size", type=int, default=512)
    parser.add_argument("--prior-batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lambda-prior", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--eval-pair-max", type=int, default=50000)
    return parser.parse_args()


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
