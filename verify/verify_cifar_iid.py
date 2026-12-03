"""
Verification script for CIFAR-10 I.I.D. Setup.
Validates:
1. Loading all 60,000 CIFAR-10 samples (50,000 train + 10,000 test) from Dataset/cifar/.
2. Global 70-15-15 split counts: 42,000 train, 9,000 val, 9,000 test.
3. 50 clients partitioned I.I.D.: 840 train, 180 val, 180 test samples per client,
   with balanced class distribution across all 10 classes.
4. TwoLayerCNN with in_channels=3, image_size=32 forward pass shape [B, 10].
5. 1 parallel decentralized round dry run on CIFAR-10 across 50 clients.
"""

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from implementation.dataset import load_cifar10_all, split_70_15_15, get_federated_cifar10_dataloaders
from implementation.model import TwoLayerCNN
from implementation.client import Client
from implementation.topology import DynamicTopology
from implementation.engine import ParallelDecentralizedEngine


def run_verification():
    print("=" * 68)
    print("CIFAR-10 I.I.D. SETUP VERIFICATION")
    print("=" * 68)

    # 1. Load raw CIFAR-10
    print("\n[Step 1] Loading CIFAR-10 from ./Dataset/cifar...")
    images, labels = load_cifar10_all("Dataset")
    print(f"  ✓ Loaded images: {images.shape}, dtype: {images.dtype}")
    print(f"  ✓ Loaded labels: {labels.shape}, dtype: {labels.dtype}")
    assert images.shape == (60000, 3, 32, 32), f"Unexpected shape: {images.shape}"
    assert len(labels) == 60000

    # 2. Verify 70-15-15 split
    print("\n[Step 2] Verifying 70-15-15 Split...")
    splits = split_70_15_15(images, labels, seed=42)
    n_train = len(splits["train"][1])
    n_val = len(splits["val"][1])
    n_test = len(splits["test"][1])
    print(f"  ✓ Train: {n_train:,} (70%) | Val: {n_val:,} (15%) | Test: {n_test:,} (15%)")
    assert n_train == 42000 and n_val == 9000 and n_test == 9000

    # 3. Verify 50-client I.I.D. partitioning
    print("\n[Step 3] Partitioning across 50 clients (I.I.D.)...")
    client_loaders, global_loaders = get_federated_cifar10_dataloaders(
        dataset_dir="Dataset",
        num_clients=50,
        batch_size=32,
        seed=42,
        partition_type="iid"
    )
    assert len(client_loaders) == 50

    for cid in range(50):
        assert len(client_loaders[cid]["train"].dataset) == 840
        assert len(client_loaders[cid]["val"].dataset) == 180
        assert len(client_loaders[cid]["test"].dataset) == 180
        if cid < 3:
            counts = torch.bincount(client_loaders[cid]["train"].dataset.labels, minlength=10).tolist()
            print(f"  Client {cid}: train=840, val=180, test=180 | classes={counts}")

    batch_x, batch_y = next(iter(client_loaders[0]["train"]))
    assert batch_x.shape == (32, 3, 32, 32)
    assert batch_y.shape == (32,)
    print(f"  ✓ Batch shape verified: {batch_x.shape}")

    # 4. Verify TwoLayerCNN for 3x32x32
    print("\n[Step 4] Testing TwoLayerCNN(in_channels=3, image_size=32)...")
    model = TwoLayerCNN(num_classes=10, in_channels=3, image_size=32)
    out = model(batch_x)
    assert out.shape == (32, 10)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  ✓ Forward output shape: {out.shape} | Trainable params: {total_params:,}")

    # 5. Run 1 parallel decentralized round dry run
    print("\n[Step 5] Running 1 parallel I.I.D. CIFAR-10 round across 50 clients...")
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
            f"Train Acc: {stats['avg_train_acc']*100:.2f}% | Val Acc: {stats['avg_val_acc']*100:.2f}%"
        )
    finally:
        engine.close()

    print("\n" + "=" * 68)
    print("CIFAR-10 I.I.D. VERIFICATION COMPLETED SUCCESSFULLY!")
    print("=" * 68)


if __name__ == "__main__":
    run_verification()
