"""
Verification script for Label Flipping Attack Module.
Validates:
1. Deterministic selection of 20% malicious clients (10 out of 50).
2. Symmetric label flipping math (0->9, 1->8, ..., 9->0; no label unchanged).
3. Targeted label flipping math.
4. Train-only poisoning: malicious clients' train labels are flipped while honest clients'
   train labels AND all 50 clients' val/test labels remain clean (MNIST & CIFAR-10).
5. One parallel decentralized round dry run with 20% label-flipping attackers.
"""

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from implementation.attacks import select_malicious_clients, apply_label_flip, poison_client_train_loaders
from implementation.dataset import get_federated_dataloaders
from implementation.client import Client
from implementation.topology import DynamicTopology
from implementation.engine import ParallelDecentralizedEngine


def run_verification():
    print("=" * 70)
    print("LABEL FLIPPING ATTACK MODULE VERIFICATION (20% Malicious Clients)")
    print("=" * 70)

    # 1. Malicious client selection
    print("\n[Step 1] Testing malicious client selection (ratio=0.2 of 50)...")
    mal_clients = select_malicious_clients(num_clients=50, malicious_ratio=0.2, seed=42)
    assert len(mal_clients) == 10, f"Expected 10 malicious clients, got {len(mal_clients)}"
    print(f"  ✓ Selected {len(mal_clients)} malicious clients: {sorted(mal_clients)}")

    # 2. Symmetric & Targeted Flip Math
    print("\n[Step 2] Verifying label flip transformations...")
    orig = torch.arange(10)
    sym = apply_label_flip(orig, flip_mode="symmetric")
    expected_sym = torch.tensor([9, 8, 7, 6, 5, 4, 3, 2, 1, 0])
    assert torch.equal(sym, expected_sym), f"Symmetric flip mismatch: {sym}"
    print(f"  ✓ Symmetric flip: {orig.tolist()} -> {sym.tolist()}")

    tgt = apply_label_flip(orig, flip_mode="targeted", source_class=1, target_class=7)
    assert tgt[1].item() == 7 and tgt[0].item() == 0
    print(f"  ✓ Targeted flip (1->7): {orig.tolist()} -> {tgt.tolist()}")

    # 3. Verify Train-Only Poisoning on MNIST & CIFAR-10
    for ds_name in ["mnist", "cifar"]:
        print(f"\n[Step 3] Testing train-only poisoning on {ds_name.upper()} (Non-IID alpha=0.1)...")
        clean_loaders, _ = get_federated_dataloaders(
            dataset_name=ds_name, dataset_dir="Dataset", num_clients=50,
            batch_size=32, seed=42, partition_type="dirichlet", alpha=0.1
        )
        poisoned_loaders, _ = get_federated_dataloaders(
            dataset_name=ds_name, dataset_dir="Dataset", num_clients=50,
            batch_size=32, seed=42, partition_type="dirichlet", alpha=0.1
        )
        poison_client_train_loaders(poisoned_loaders, mal_clients, flip_mode="symmetric")

        for cid in range(50):
            orig_train = clean_loaders[cid]["train"].dataset.labels
            new_train = poisoned_loaders[cid]["train"].dataset.labels
            orig_val = clean_loaders[cid]["val"].dataset.labels
            new_val = poisoned_loaders[cid]["val"].dataset.labels
            orig_test = clean_loaders[cid]["test"].dataset.labels
            new_test = poisoned_loaders[cid]["test"].dataset.labels

            assert torch.equal(orig_val, new_val), f"Client {cid} val labels were modified!"
            assert torch.equal(orig_test, new_test), f"Client {cid} test labels were modified!"
            if cid in mal_clients:
                assert torch.equal(new_train, 9 - orig_train), f"Malicious client {cid} train labels not flipped!"
            else:
                assert torch.equal(new_train, orig_train), f"Honest client {cid} train labels were modified!"

        print(f"  ✓ {ds_name.upper()}: 10 malicious train sets flipped, 40 honest train sets untouched, all 50 val/test sets clean.")

    # 4. Run 1 parallel round dry run with label flipping
    print("\n[Step 4] Running 1 parallel round dry run on MNIST under 20% Label Flipping...")
    loaders, _ = get_federated_dataloaders(
        dataset_name="mnist", dataset_dir="Dataset", num_clients=50,
        batch_size=32, seed=42, partition_type="iid"
    )
    poison_client_train_loaders(loaders, mal_clients, flip_mode="symmetric")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clients = {
        cid: Client(
            client_id=cid,
            train_loader=loaders[cid]["train"],
            val_loader=loaders[cid]["val"],
            test_loader=loaders[cid]["test"],
            device=device, lr=0.02, in_channels=1, image_size=28
        )
        for cid in range(50)
    }
    engine = ParallelDecentralizedEngine(
        clients=clients,
        topology=DynamicTopology(num_clients=50, neighbors_per_client=4, symmetric=True, seed=42)
    )
    try:
        stats = engine.run_round(round_num=0, local_epochs=1)
        print(f"  ✓ Round 0 completed in {stats['round_duration']:.2f}s | Val Acc: {stats['avg_val_acc']*100:.2f}%")
    finally:
        engine.close()

    print("\n" + "=" * 70)
    print("LABEL FLIPPING ATTACK VERIFICATION COMPLETED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    run_verification()
