"""
Self-Pruning Neural Network for CIFAR-10 Classification
========================================================
Author  : Reddy Rakesh Durga Surya Nagendra
Task    : Tredence Analytics – AI Engineering Internship Case Study
Purpose : Train a feed-forward network that learns to prune its own weights
          via learnable sigmoid gates regularised with an L1 sparsity loss.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

import torchvision
import torchvision.transforms as transforms

# ──────────────────────────────────────────────────────────────────────────────
# 0.  Reproducibility
# ──────────────────────────────────────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# DEVICE is determined here, but print it only in main to avoid worker spam
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"[INFO] Using device: {DEVICE}") # Moved to main


# ──────────────────────────────────────────────────────────────────────────────
# 1.  PrunableLinear – Custom Layer with Learnable Gates
# ──────────────────────────────────────────────────────────────────────────────
class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that associates a learnable scalar
    gate with every weight element.

    Forward pass (per weight w_ij):
        gate_ij  = sigmoid(gate_score_ij)   ∈ (0, 1)
        w_pruned = w_ij * gate_ij
        out      = x @ w_pruned.T + bias

    When gate_ij → 0, the corresponding weight is effectively removed,
    i.e. the connection is "pruned" without modifying the weight itself.
    This lets the network re-activate a pruned path if training demands it.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        # ── Standard weight & bias ──────────────────────────────────────────
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.zeros(out_features)) if bias else None

        # ── Gate scores (same shape as weight) ─────────────────────────────
        # Initialised slightly positive so that sigmoid(gate_scores) ≈ 0.6
        # i.e. all gates start open; the sparsity loss then closes them.
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        self._init_parameters()

    def _init_parameters(self):
        # Kaiming uniform for weights (standard practice)
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        # Gate scores centred at ~0.5 sigmoid value with slight spread
        # Start at 0 (sigmoid(0) = 0.5) to maximize gradient flow early on
        nn.init.normal_(self.gate_scores, mean=0.0, std=0.01)
        if self.bias is not None:
            fan_in = self.in_features
            bound = 1 / np.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # sigmoid squashes gate_scores into (0,1) – smooth & differentiable
        gates         = torch.sigmoid(self.gate_scores)          # shape: (out, in)
        pruned_weight = self.weight * gates                      # element-wise
        return F.linear(x, pruned_weight, self.bias)             # x @ W^T + b

    def get_gates(self) -> torch.Tensor:
        """Return current gate values (detached) for analysis."""
        return torch.sigmoid(self.gate_scores).detach()

    def sparsity_loss(self) -> torch.Tensor:
        """Mean of gate values – makes lambda scaling robust to layer size."""
        return torch.sigmoid(self.gate_scores).mean()

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}"


# ──────────────────────────────────────────────────────────────────────────────
# 2.  Network Architecture
# ──────────────────────────────────────────────────────────────────────────────
class SelfPruningNet(nn.Module):
    """
    Four-layer feed-forward network built entirely with PrunableLinear.

    CIFAR-10 input: 3×32×32 = 3072 raw pixels (after flattening).
    We use BatchNorm + ReLU between hidden layers for stable training.

    Architecture:
        3072  →  1024  →  512  →  256  →  10
    """

    def __init__(self):
        super().__init__()

        self.fc1 = PrunableLinear(3072, 1024)
        self.bn1 = nn.BatchNorm1d(1024)

        self.fc2 = PrunableLinear(1024, 512)
        self.bn2 = nn.BatchNorm1d(512)

        self.fc3 = PrunableLinear(512, 256)
        self.bn3 = nn.BatchNorm1d(256)

        self.fc4 = PrunableLinear(256, 10)   # output logits

        self.dropout = nn.Dropout(0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)           # flatten

        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)

        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)

        x = F.relu(self.bn3(self.fc3(x)))

        return self.fc4(x)                   # raw logits (CrossEntropy handles softmax)

    def prunable_layers(self):
        """Yield every PrunableLinear layer in the network."""
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                yield module

    def total_sparsity_loss(self) -> torch.Tensor:
        """Average of L1 gate norms across all PrunableLinear layers."""
        layers = list(self.prunable_layers())
        if not layers: return torch.tensor(0.0).to(DEVICE)
        return sum(layer.sparsity_loss() for layer in layers) / len(layers)

    def sparsity_level(self, threshold: float = 1e-2) -> float:
        """
        Fraction of weights whose gate value is below `threshold`.
        A gate < threshold means the weight is effectively pruned.
        """
        all_gates = torch.cat(
            [layer.get_gates().flatten() for layer in self.prunable_layers()]
        )
        pruned = (all_gates < threshold).float().mean().item()
        return pruned * 100.0   # as percentage

    def all_gate_values(self) -> np.ndarray:
        """Collect all gate values as a flat numpy array (for plotting)."""
        return torch.cat(
            [layer.get_gates().flatten() for layer in self.prunable_layers()]
        ).cpu().numpy()


# ──────────────────────────────────────────────────────────────────────────────
# 3.  Data Pipeline – CIFAR-10
# ──────────────────────────────────────────────────────────────────────────────
def get_cifar10_loaders(batch_size: int = 256, data_dir: str = "./data"):
    """
    Download CIFAR-10 and return (train_loader, test_loader).

    Augmentation on training set: random horizontal flip + random crop.
    Both sets are normalised with CIFAR-10 channel statistics.
    """
    cifar_mean = (0.4914, 0.4822, 0.4465)
    cifar_std  = (0.2023, 0.1994, 0.2010)

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(cifar_mean, cifar_std),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(cifar_mean, cifar_std),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=True,  download=True, transform=train_transform
    )
    test_set  = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_transform
    )

    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=True,  num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=batch_size,
                              shuffle=False, num_workers=2, pin_memory=True)

    return train_loader, test_loader


# ──────────────────────────────────────────────────────────────────────────────
# 4.  Training & Evaluation
# ──────────────────────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, lambda_sparse, epoch, total_epochs):
    model.train()
    total_loss = cls_loss_sum = sparse_loss_sum = 0.0
    correct = total = 0

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()

        logits = model(images)

        # ── Loss components ─────────────────────────────────────────────────
        cls_loss    = F.cross_entropy(logits, labels)
        sparse_loss = model.total_sparsity_loss()
        loss        = cls_loss + lambda_sparse * sparse_loss

        loss.backward()

        # Gradient clipping prevents exploding gradients in gate_scores
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

        optimizer.step()

        # ── Metrics ─────────────────────────────────────────────────────────
        total_loss      += loss.item()
        cls_loss_sum    += cls_loss.item()
        sparse_loss_sum += sparse_loss.item()

        preds    = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

    n = len(loader)
    avg_loss    = total_loss      / n
    avg_cls     = cls_loss_sum    / n
    avg_sparse  = sparse_loss_sum / n
    train_acc   = 100.0 * correct / total

    print(f"  Epoch [{epoch:>3}/{total_epochs}] "
          f"Loss: {avg_loss:.4f}  (cls: {avg_cls:.4f} | sparse: {avg_sparse:.2f})  "
          f"Train Acc: {train_acc:.2f}%")

    return avg_loss, train_acc


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        logits = model(images)
        preds  = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    return 100.0 * correct / total


def train(lambda_sparse: float,
          epochs: int       = 40,
          lr: float         = 1e-3,
          batch_size: int   = 256) -> dict:
    """
    Full training run for a single lambda value.
    Returns a result dict with accuracy, sparsity, and gate values.
    """
    print(f"\n{'='*65}")
    print(f"  Training with Lambda = {lambda_sparse}   |  epochs={epochs}")
    print(f"{'='*65}")

    train_loader, test_loader = get_cifar10_loaders(batch_size)
    model     = SelfPruningNet().to(DEVICE)
    # --- Optimization strategy ---
    # We must exclude gate_scores from weight decay!
    # Weight decay (L2) on gate_scores pushes them towards 0, which makes sigmoid(gate_scores) -> 0.5.
    # This directly fights the Sparsity Loss (which wants sigmoid -> 0).
    weight_params = []
    gate_params = []
    for name, param in model.named_parameters():
        if "gate_scores" in name:
            gate_params.append(param)
        else:
            weight_params.append(param)

    # --- Optimization strategy ---
    # 1. Weight params use standard LR and weight decay.
    # 2. Gate params use 10x higher LR to ensure binary commitment (0 or 1)
    #    within the epoch budget, and 0 weight decay to avoid bias towards 0.5.
    optimizer = optim.Adam([
        {'params': weight_params, 'weight_decay': 1e-4},
        {'params': gate_params,   'weight_decay': 0, 'lr': lr * 10}
    ], lr=lr)

    # Cosine annealing reduces LR smoothly – helps gates settle near 0 or 1
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "train_acc": [], "test_acc": [], "sparsity": []}

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, optimizer, lambda_sparse, epoch, epochs
        )
        te_acc   = evaluate(model, test_loader)
        sparsity = model.sparsity_level()
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["test_acc"].append(te_acc)
        history["sparsity"].append(sparsity)

        if epoch % 5 == 0 or epoch == epochs:
            print(f"  → Test Acc: {te_acc:.2f}%  |  Sparsity: {sparsity:.1f}%")

    final_test_acc = evaluate(model, test_loader)
    final_sparsity = model.sparsity_level()
    gate_values    = model.all_gate_values()

    print(f"\n  [FINAL] Lambda={lambda_sparse}  |  "
          f"Test Acc: {final_test_acc:.2f}%  |  "
          f"Sparsity: {final_sparsity:.1f}%")

    return {
        "lambda":      lambda_sparse,
        "test_acc":    final_test_acc,
        "sparsity":    final_sparsity,
        "gate_values": gate_values,
        "history":     history,
    }


# ──────────────────────────────────────────────────────────────────────────────
# 5.  Plotting
# ──────────────────────────────────────────────────────────────────────────────
def plot_results(results: list[dict], save_path: str = "results.png"):
    """
    Three-panel figure:
      Left  : Gate value distribution for the best model (by test accuracy).
      Middle: Test accuracy over epochs for all λ values.
      Right : Sparsity level over epochs for all λ values.
    """
    best = max(results, key=lambda r: r["test_acc"])
    colors = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0"]

    fig = plt.figure(figsize=(18, 5))
    fig.suptitle("Self-Pruning Neural Network – Results", fontsize=14, fontweight="bold")
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

    # ── Panel 1: Gate distribution ──────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    ax1.hist(best["gate_values"], bins=100, color="#2196F3", edgecolor="none", alpha=0.85)
    ax1.axvline(x=0.01, color="red", linestyle="--", linewidth=1.2, label="Prune threshold (0.01)")
    pruned_frac = (best["gate_values"] < 0.01).mean() * 100
    ax1.set_title(
        f"Gate Distribution (Lambda={best['lambda']})\n"
        f"Sparsity: {best['sparsity']:.1f}%  |  Acc: {best['test_acc']:.1f}%",
        fontsize=10
    )
    ax1.set_xlabel("Gate Value (sigmoid output)")
    ax1.set_ylabel("Count")
    ax1.legend(fontsize=8)
    ax1.text(0.55, 0.85,
             f"{pruned_frac:.1f}% gates\nnear zero",
             transform=ax1.transAxes,
             fontsize=9, color="red",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow"))

    # ── Panel 2: Test accuracy curves ───────────────────────────────────────
    ax2 = fig.add_subplot(gs[1])
    for i, r in enumerate(results):
        epochs = range(1, len(r["history"]["test_acc"]) + 1)
        ax2.plot(epochs, r["history"]["test_acc"],
                 label=f"Lambda={r['lambda']}", color=colors[i % len(colors)], linewidth=1.8)
    ax2.set_title("Test Accuracy vs Epoch", fontsize=10)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    # ── Panel 3: Sparsity curves ─────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[2])
    for i, r in enumerate(results):
        epochs = range(1, len(r["history"]["sparsity"]) + 1)
        ax3.plot(epochs, r["history"]["sparsity"],
                 label=f"Lambda={r['lambda']}", color=colors[i % len(colors)], linewidth=1.8)
    ax3.set_title("Sparsity Level vs Epoch", fontsize=10)
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Sparsity (%)")
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\n[INFO] Plot saved → {save_path}")
    plt.show()


def print_results_table(results: list[dict]):
    """Print a formatted summary table."""
    print("\n" + "═" * 52)
    print(f"  {'Lambda':<12} {'Test Accuracy':>15} {'Sparsity Level':>16}")
    print("─" * 52)
    for r in results:
        print(f"  {r['lambda']:<12} {r['test_acc']:>13.2f}%  {r['sparsity']:>13.1f}%")
    print("═" * 52)


# ──────────────────────────────────────────────────────────────────────────────
# 6.  Main Entry Point
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    print(f"[INFO] Using device: {DEVICE}")
    # With 10x Gate LR, we can use smaller lambdas for better selectivity
    # With Mean Sparsity Loss, lambda 0.1 to 1.0 is a good range
    LAMBDA_VALUES = [0.05, 0.5, 2.0]
    EPOCHS        = 40       # Final training length for convergence
    LR            = 1e-3
    BATCH_SIZE    = 256

    all_results = []
    for lam in LAMBDA_VALUES:
        result = train(
            lambda_sparse=lam,
            epochs=EPOCHS,
            lr=LR,
            batch_size=BATCH_SIZE,
        )
        all_results.append(result)

    # ── Summary ──────────────────────────────────────────────────────────────
    print_results_table(all_results)

    # ── Plot ─────────────────────────────────────────────────────────────────
    plot_results(all_results, save_path="results.png")

    # ── Save numeric results (for README table generation) ───────────────────
    summary = [
        {"lambda": r["lambda"], "test_acc": round(r["test_acc"], 2),
         "sparsity": round(r["sparsity"], 1)}
        for r in all_results
    ]
    with open("summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("[INFO] Numeric summary saved → summary.json")
