"""
Verification script for MNIST Non-I.I.D. Setup (Dirichlet & Shards).
Validates:
1. Dirichlet Non-I.I.D. partitioning produces skewed per-client class distributions
   while preserving total sample counts (49,000 train, 10,500 val, 10,500 test).
2. Shard Non-I.I.D. partitioning gives each client 980/210/210 samples restricted
   to a small subset of classes (~2 digits per client).
3. Sample-count weighted decentralized_fedavg mathematical correctness.
4. One parallel decentralized round works cleanly on Non-I.I.D. client partitions.
5. Results directory layout exists: results/mnist/iid and results/mnist/non_iid.
"""

import os
import sys
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from implementation.dataset import get_federated_mnist_dataloaders
from implementation.aggregation import decentralized_fedavg
from implementation.client import Client
from implementation.topology import DynamicTopology
from implementation.engine import ParallelDecentralizedEngine


def run_verification():
    print("=" * 68)
    print("NON-I.I.D. SETUP VERIFICATION (MNIST Dirichlet & Shards)")
    print("=" * 68)

    # 1. Verify Dirichlet Non-I.I.D.
    print("\n[Step 1] Testing Dirichlet Non-I.I.D. Partitioning (alpha=0.1)...")
    dir_loaders, global_loaders = get_federated_mnist_dataloaders(
        dataset_dir="Dataset",
        num_clients=50,
        batch_size=32,
        seed=42,
        partition_type="dirichlet",
        alpha=0.1
    )
    assert len(dir_loaders) == 50

    train_sizes = [len(dir_loaders[cid]["train"].dataset) for cid in range(50)]
    val_sizes = [len(dir_loaders[cid]["val"].dataset) for cid in range(50)]
    test_sizes = [len(dir_loaders[cid]["test"].dataset) for cid in range(50)]

    assert sum(train_sizes) == 49000, f"Expected 49,000 train samples, got {sum(train_sizes)}"
    assert sum(val_sizes) == 10500, f"Expected 10,500 val samples, got {sum(val_sizes)}"
    assert sum(test_sizes) == 10500, f"Expected 10,500 test samples, got {sum(test_sizes)}"
    assert min(train_sizes) >= 16, f"Found client with too few train samples: {min(train_sizes)}"

    print(f"  ✓ Train total: {sum(train_sizes)} (min={min(train_sizes)}, max={max(train_sizes)})")
    print("  Sample client class distributions (Dirichlet alpha=0.1):")
    for cid in range(5):
        counts = torch.bincount(dir_loaders[cid]["train"].dataset.labels, minlength=10).tolist()
        print(f"    Client {cid}: total={len(dir_loaders[cid]['train'].dataset):4d} | classes={counts}")

    # 2. Verify Shard Non-I.I.D.
    print("\n[Step 2] Testing Pathological Shards Non-I.I.D. Partitioning (2 shards/client)...")
    shard_loaders, _ = get_federated_mnist_dataloaders(
        dataset_dir="Dataset",
        num_clients=50,
        batch_size=32,
        seed=42,
        partition_type="shards",
        classes_per_client=2
    )

    for cid in range(50):
        assert len(shard_loaders[cid]["train"].dataset) == 980
        assert len(shard_loaders[cid]["val"].dataset) == 210
        assert len(shard_loaders[cid]["test"].dataset) == 210

    print("  Sample client class distributions (Shards, 2 shards/client):")
    for cid in range(5):
        counts = torch.bincount(shard_loaders[cid]["train"].dataset.labels, minlength=10).tolist()
        active_digits = [d for d, cnt in enumerate(counts) if cnt > 0]
        print(f"    Client {cid}: active_digits={active_digits} | classes={counts}")

    # 3. Verify Weighted FedAvg Math
    print("\n[Step 3] Testing sample-count weighted decentralized_fedavg...")
    w_local = {"w": torch.tensor([1.0, 1.0])}
    w_n1 = {"w": torch.tensor([4.0, 4.0])}
    # Weighted average with sample counts [100, 300]: (100*1 + 300*4)/400 = 1300/400 = 3.25
    agg = decentralized_fedavg(w_local, [w_n1], sample_counts=[100, 300])
    diff = (agg["w"] - torch.tensor([3.25, 3.25])).abs().max().item()
    assert diff < 1e-6, f"Weighted FedAvg mismatch: {agg['w']}"
    print(f"  ✓ Weighted FedAvg output: {agg['w'].tolist()} (Expected: [3.25, 3.25])")

    # 4. One Parallel Non-I.I.D. Round Dry Run
    print("\n[Step 4] Running 1 parallel Non-I.I.D. round dry run across 50 clients...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clients = {
        cid: Client(
            client_id=cid,
            train_loader=dir_loaders[cid]["train"],
            val_loader=dir_loaders[cid]["val"],
            test_loader=dir_loaders[cid]["test"],
            device=device,
            lr=0.02
        )
        for cid in range(50)
    }
    topology = DynamicTopology(num_clients=50, neighbors_per_client=4, symmetric=True, seed=42)
    engine = ParallelDecentralizedEngine(clients=clients, topology=topology)
    stats = engine.run_round(round_num=0, local_epochs=1)
    print(f"  ✓ Round 0 finished in {stats['round_duration']:.2f}s | Train Acc: {stats['avg_train_acc']*100:.2f}%")

    # 5. Check Results Folder Structure
    print("\n[Step 5] Checking results/mnist folder layout...")
    assert os.path.isdir("results/mnist/iid"), "Missing results/mnist/iid"
    assert os.path.isdir("results/mnist/non_iid"), "Missing results/mnist/non_iid"
    print("  ✓ Verified results/mnist/iid and results/mnist/non_iid exist.")

    print("\n" + "=" * 68)
    print("NON-I.I.D. SETUP VERIFICATION COMPLETED SUCCESSFULLY!")
    print("=" * 68)


if __name__ == "__main__":
    run_verification()
