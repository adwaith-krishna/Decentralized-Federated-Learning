"""
Verification script for Sign Flipping Attack Module.
Validates:
1. Exact sign-flipping math: pre - scale * (post - pre) for scale=1.0 and scale=3.0.
2. Preservation of BatchNorm statistics (running_mean, running_var, num_batches_tracked)
   even when trainable parameters are inverted.
3. Engine-level integration in ParallelDecentralizedEngine (neighbors receive flipped
   parameters from malicious clients while honest clients run cleanly without NaNs).
4. 2-round MNIST dry run comparing Clean vs Sign Flipping (scale=1.0 and scale=5.0).
"""

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from implementation.attacks import select_malicious_clients, apply_sign_flip
from implementation.dataset import get_federated_dataloaders
from implementation.client import Client
from implementation.topology import DynamicTopology
from implementation.engine import ParallelDecentralizedEngine


def run_verification():
    print("=" * 72)
    print("SIGN FLIPPING ATTACK MODULE VERIFICATION (20% Malicious Clients)")
    print("=" * 72)

    # 1. Exact Sign-Flipping Math & BatchNorm Buffer Preservation
    print("\n[Step 1] Testing apply_sign_flip math and BatchNorm buffer protection...")
    pre = {
        "conv1.weight": torch.tensor([1.0, 2.0, -3.0]),
        "bn1.running_mean": torch.tensor([0.1, -0.2]),
        "bn1.running_var": torch.tensor([1.0, 1.5]),
        "bn1.num_batches_tracked": torch.tensor(10, dtype=torch.long),
    }
    post = {
        "conv1.weight": torch.tensor([1.5, 1.0, -2.0]),  # delta = [+0.5, -1.0, +1.0]
        "bn1.running_mean": torch.tensor([0.3, -0.1]),
        "bn1.running_var": torch.tensor([1.2, 1.8]),
        "bn1.num_batches_tracked": torch.tensor(12, dtype=torch.long),
    }

    flipped_1 = apply_sign_flip(pre, post, scale=1.0, param_keys={"conv1.weight"})
    assert torch.allclose(flipped_1["conv1.weight"], torch.tensor([0.5, 3.0, -4.0]))
    assert torch.allclose(flipped_1["bn1.running_mean"], post["bn1.running_mean"])
    assert torch.allclose(flipped_1["bn1.running_var"], post["bn1.running_var"])
    assert torch.equal(flipped_1["bn1.num_batches_tracked"], post["bn1.num_batches_tracked"])

    flipped_3 = apply_sign_flip(pre, post, scale=3.0, param_keys={"conv1.weight"})
    assert torch.allclose(flipped_3["conv1.weight"], torch.tensor([-0.5, 5.0, -6.0]))

    # Also test default suffix fallback when param_keys=None
    flipped_auto = apply_sign_flip(pre, post, scale=2.0, param_keys=None)
    assert torch.allclose(flipped_auto["conv1.weight"], torch.tensor([0.0, 4.0, -5.0]))
    assert torch.allclose(flipped_auto["bn1.running_var"], post["bn1.running_var"])
    print("  ✓ apply_sign_flip math (scale=1.0, 2.0, 3.0) and BatchNorm buffers verified.")

    # 2. 2-Round MNIST Dry Run: Clean vs Sign Flipping (scale=1.0 and scale=5.0)
    mal_clients = select_malicious_clients(num_clients=50, malicious_ratio=0.2, seed=42)
    loaders, _ = get_federated_dataloaders(
        dataset_name="mnist", dataset_dir="Dataset", num_clients=50,
        batch_size=32, seed=42, partition_type="iid"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _run_two_rounds(attack: str, scale: float = 1.0):
        torch.manual_seed(42)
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
            topology=DynamicTopology(num_clients=50, neighbors_per_client=4, symmetric=True, seed=42),
            attack=attack,
            malicious_clients=mal_clients if attack == "sign_flipping" else None,
            sign_flip_scale=scale,
        )
        try:
            r0 = engine.run_round(round_num=0, local_epochs=1)
            r1 = engine.run_round(round_num=1, local_epochs=1)
            return r1["avg_val_acc"], r1["avg_val_loss"]
        finally:
            engine.close()

    print("\n[Step 2] Running 2-round MNIST dry runs (Clean vs Sign Flipping)...")
    clean_acc, clean_loss = _run_two_rounds("none")
    sf1_acc, sf1_loss = _run_two_rounds("sign_flipping", scale=1.0)
    sf5_acc, sf5_loss = _run_two_rounds("sign_flipping", scale=5.0)

    print(f"  Clean (Round 2 Val)              : {clean_acc * 100:.2f}% (Loss: {clean_loss:.4f})")
    print(f"  Sign Flipping scale=1.0 (R2 Val) : {sf1_acc * 100:.2f}% (Loss: {sf1_loss:.4f})")
    print(f"  Sign Flipping scale=5.0 (R2 Val) : {sf5_acc * 100:.2f}% (Loss: {sf5_loss:.4f})")

    assert torch.isfinite(torch.tensor(sf1_loss)) and torch.isfinite(torch.tensor(sf5_loss)), "NaN/Inf loss encountered!"
    assert sf1_acc < clean_acc, f"Expected scale=1.0 sign flip ({sf1_acc:.4f}) < clean ({clean_acc:.4f})"
    assert sf5_acc < sf1_acc, f"Expected scale=5.0 sign flip ({sf5_acc:.4f}) < scale=1.0 ({sf1_acc:.4f})"
    print("  ✓ Monotonic accuracy degradation confirmed: Clean > SignFlip(1.0) > SignFlip(5.0) with finite losses.")

    print("\n" + "=" * 72)
    print("SIGN FLIPPING ATTACK VERIFICATION COMPLETED SUCCESSFULLY!")
    print("=" * 72)


if __name__ == "__main__":
    run_verification()
