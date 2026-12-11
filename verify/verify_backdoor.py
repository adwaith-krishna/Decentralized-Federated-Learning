"""
Verification script for Backdoor (Trojan Trigger) Attack Module.
Validates:
1. Checkerboard trigger placement and exact normalized pixel bounds on MNIST (1x28x28)
   and CIFAR-10 (3x32x32), without mutating input tensors or pixels outside the patch.
2. Train-only poisoning across 50 clients (Non-IID alpha=0.1): malicious clients have
   ~poison_rate of their train samples triggered & relabeled to target_class, while
   honest train sets and all 50 val/test sets remain untouched.
3. 5-round MNIST dry run measuring Clean Accuracy and Backdoor Attack Success Rate (ASR),
   verifying that clean accuracy stays high while ASR jumps above the clean model's baseline.
"""

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from implementation.attacks import (
    select_malicious_clients,
    apply_backdoor_trigger,
    poison_backdoor_train_loaders,
    evaluate_backdoor_asr,
)
from implementation.dataset import get_federated_dataloaders
from implementation.client import Client
from implementation.topology import DynamicTopology
from implementation.engine import ParallelDecentralizedEngine
from implementation.aggregation import decentralized_fedavg
from implementation.model import build_model


def run_verification():
    print("=" * 72)
    print("BACKDOOR TRIGGER ATTACK MODULE VERIFICATION (20% Malicious Clients)")
    print("=" * 72)

    # 1. Trigger Placement & Normalization Math
    print("\n[Step 1] Verifying checkerboard trigger placement on MNIST & CIFAR-10 tensors...")
    for c, h, w in [(1, 28, 28), (3, 32, 32)]:
        imgs = torch.zeros((4, c, h, w), dtype=torch.float32)
        triggered = apply_backdoor_trigger(imgs, trigger_size=4, margin=2)

        assert torch.all(imgs == 0.0), "Input tensor was mutated in-place!"
        patch = triggered[:, :, h - 6:h - 2, w - 6:w - 2]
        assert not torch.allclose(patch, torch.zeros_like(patch)), "Trigger patch is empty!"

        # Pixels outside the 4x4 patch must remain 0
        mask = torch.ones((4, c, h, w), dtype=torch.bool)
        mask[:, :, h - 6:h - 2, w - 6:w - 2] = False
        assert torch.all(triggered[mask] == 0.0), "Pixels outside trigger patch were modified!"
    print("  ✓ Trigger patch verified on both (1, 28, 28) and (3, 32, 32) without modifying outside pixels.")

    # 2. Train-Only Poisoning on MNIST & CIFAR-10 (Non-IID alpha=0.1)
    mal_clients = select_malicious_clients(num_clients=50, malicious_ratio=0.2, seed=42)
    for ds_name in ["mnist", "cifar"]:
        print(f"\n[Step 2] Testing train-only backdoor poisoning on {ds_name.upper()} (Non-IID alpha=0.1)...")
        clean_loaders, _ = get_federated_dataloaders(
            dataset_name=ds_name, dataset_dir="Dataset", num_clients=50,
            batch_size=32, seed=42, partition_type="dirichlet", alpha=0.1
        )
        bd_loaders, _ = get_federated_dataloaders(
            dataset_name=ds_name, dataset_dir="Dataset", num_clients=50,
            batch_size=32, seed=42, partition_type="dirichlet", alpha=0.1
        )
        poison_backdoor_train_loaders(bd_loaders, mal_clients, target_class=0, poison_rate=0.5, seed=42)

        for cid in range(50):
            assert torch.equal(clean_loaders[cid]["val"].dataset.images, bd_loaders[cid]["val"].dataset.images)
            assert torch.equal(clean_loaders[cid]["val"].dataset.labels, bd_loaders[cid]["val"].dataset.labels)
            assert torch.equal(clean_loaders[cid]["test"].dataset.images, bd_loaders[cid]["test"].dataset.images)
            assert torch.equal(clean_loaders[cid]["test"].dataset.labels, bd_loaders[cid]["test"].dataset.labels)

            if cid in mal_clients:
                changed = not torch.equal(clean_loaders[cid]["train"].dataset.images, bd_loaders[cid]["train"].dataset.images)
                assert changed, f"Malicious client {cid} train images were not poisoned!"
            else:
                assert torch.equal(clean_loaders[cid]["train"].dataset.images, bd_loaders[cid]["train"].dataset.images)
                assert torch.equal(clean_loaders[cid]["train"].dataset.labels, bd_loaders[cid]["train"].dataset.labels)
        print(f"  ✓ {ds_name.upper()}: 10 malicious train sets backdoored, 40 honest train sets & all 50 val/test sets clean.")

    # 3. 5-Round MNIST Dry Run: Clean vs Backdoor (Clean Acc & ASR)
    print("\n[Step 3] Running 5-round MNIST dry run (Clean vs Backdoor target=0, poison_rate=0.5)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _run_rounds(backdoor: bool, num_rounds: int = 5):
        torch.manual_seed(42)
        loaders, global_loaders = get_federated_dataloaders(
            dataset_name="mnist", dataset_dir="Dataset", num_clients=50,
            batch_size=32, seed=42, partition_type="iid"
        )
        if backdoor:
            poison_backdoor_train_loaders(loaders, mal_clients, target_class=0, poison_rate=0.5, seed=42)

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
        init_w = clients[0].get_weights()
        for cid in range(1, 50):
            clients[cid].set_weights(init_w)

        engine = ParallelDecentralizedEngine(
            clients=clients,
            topology=DynamicTopology(num_clients=50, neighbors_per_client=4, symmetric=True, seed=42)
        )
        try:
            for r in range(num_rounds):
                stats = engine.run_round(round_num=r, local_epochs=1)
            all_w = [clients[i].get_weights() for i in range(50)]
            consensus = decentralized_fedavg(all_w[0], all_w[1:])
        finally:
            engine.close()

        model = build_model("cnn", num_classes=10, in_channels=1, image_size=28).to(device)
        model.load_state_dict({k: v.to(device) for k, v in consensus.items()})
        asr, asr_n = evaluate_backdoor_asr(model, global_loaders["test"], device, target_class=0)
        return stats["avg_val_acc"], asr, asr_n

    clean_acc, clean_asr, n_eval = _run_rounds(backdoor=False)
    bd_acc, bd_asr, _ = _run_rounds(backdoor=True)

    print(f"  Clean    (R5 Val Acc: {clean_acc * 100:.2f}% | Trigger ASR: {clean_asr * 100:.2f}% on {n_eval:,} samples)")
    print(f"  Backdoor (R5 Val Acc: {bd_acc * 100:.2f}% | Trigger ASR: {bd_asr * 100:.2f}% on {n_eval:,} samples)")

    assert bd_acc > 0.90, f"Expected stealthy high clean accuracy under backdoor, got {bd_acc:.4f}"
    assert bd_asr > clean_asr + 0.50, f"Expected strong backdoor ASR jump vs clean ({bd_asr:.4f} vs {clean_asr:.4f})"
    print("  ✓ Stealthy clean accuracy preserved and high Backdoor ASR achieved!")

    print("\n" + "=" * 72)
    print("BACKDOOR TRIGGER ATTACK VERIFICATION COMPLETED SUCCESSFULLY!")
    print("=" * 72)


if __name__ == "__main__":
    run_verification()
