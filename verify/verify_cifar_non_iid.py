"""
Verification script for CIFAR-10 Non-I.I.D. Setup (Dirichlet alpha=0.1).
Validates:
1. Loading 60,000 CIFAR-10 samples and splitting 70-15-15 (42,000 / 9,000 / 9,000).
2. Dirichlet (alpha=0.1) skewed partitioning across 50 clients with no empty clients.
3. 1 parallel decentralized round dry run on CIFAR-10 Non-I.I.D.
4. Output folder structure results/cifar/{iid,non_iid}.
"""

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from implementation.dataset import get_federated_cifar10_dataloaders
from implementation.client import Client
from implementation.topology import DynamicTopology
from implementation.engine import ParallelDecentralizedEngine


def run_verification():
    print("=" * 68)
    print("CIFAR-10 NON-I.I.D. SETUP VERIFICATION (Dirichlet alpha=0.1)")
    print("=" * 68)

    # 1. Load CIFAR-10 Non-I.I.D. (Dirichlet alpha=0.1)
    print("\n[Step 1] Loading CIFAR-10 and partitioning Non-I.I.D. (alpha=0.1)...")
    client_loaders, global_loaders = get_federated_cifar10_dataloaders(
        dataset_dir="Dataset",
        num_clients=50,
        batch_size=32,
        seed=42,
        partition_type="dirichlet",
        alpha=0.1
    )

    train_sizes = [len(client_loaders[cid]["train"].dataset) for cid in range(50)]
    val_sizes = [len(client_loaders[cid]["val"].dataset) for cid in range(50)]
    test_sizes = [len(client_loaders[cid]["test"].dataset) for cid in range(50)]

    assert sum(train_sizes) == 42000, f"Expected 42,000 train samples, got {sum(train_sizes)}"
    assert sum(val_sizes) == 9000, f"Expected 9,000 val samples, got {sum(val_sizes)}"
    assert sum(test_sizes) == 9000, f"Expected 9,000 test samples, got {sum(test_sizes)}"
    assert min(train_sizes) >= 16, f"Client train size too small: {min(train_sizes)}"

    print(f"  ✓ Train total: {sum(train_sizes):,} (min={min(train_sizes)}, max={max(train_sizes)})")
    print("  Sample client class distributions (Dirichlet alpha=0.1):")
    for cid in range(5):
        counts = torch.bincount(client_loaders[cid]["train"].dataset.labels, minlength=10).tolist()
        print(f"    Client {cid}: total={len(client_loaders[cid]['train'].dataset):4d} | classes={counts}")

    # 2. Run 1 parallel round dry run
    print("\n[Step 2] Running 1 parallel Non-I.I.D. CIFAR-10 round across 50 clients...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clients = {
        cid: Client(
            client_id=cid,
            train_loader=client_loaders[cid]["train"],
            val_loader=client_loaders[cid]["val"],
            test_loader=client_loaders[cid]["test"],
            device=device,
            lr=0.02,
            in_channels=3,
            image_size=32
        )
        for cid in range(50)
    }
    engine = ParallelDecentralizedEngine(
        clients=clients,
        topology=DynamicTopology(num_clients=50, neighbors_per_client=4, symmetric=True, seed=42)
    )
    try:
        stats = engine.run_round(round_num=0, local_epochs=1)
        print(
            f"  ✓ Round 0 finished in {stats['round_duration']:.2f}s | "
            f"Train Acc: {stats['avg_train_acc']*100:.2f}%"
        )
    finally:
        engine.close()

    # 3. Verify output directories
    print("\n[Step 3] Checking results/cifar folder layout...")
    assert os.path.isdir("results/cifar/iid"), "Missing results/cifar/iid"
    assert os.path.isdir("results/cifar/non_iid"), "Missing results/cifar/non_iid"
    print("  ✓ Verified results/cifar/iid and results/cifar/non_iid exist.")

    print("\n" + "=" * 68)
    print("CIFAR-10 NON-I.I.D. VERIFICATION COMPLETED SUCCESSFULLY!")
    print("=" * 68)


if __name__ == "__main__":
    run_verification()
