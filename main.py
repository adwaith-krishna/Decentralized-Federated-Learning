"""
Full Decentralized Federated Learning Pipeline.
- Dataset: MNIST (70,000 samples)
- Split: 70% Train (49,000), 15% Validation (10,500), 15% Test (10,500)
- Distribution: I.I.D. or Non-I.I.D. (Dirichlet / Label-Shards) across 50 clients
- Model: Custom 2-Layer CNN
- Network: Dynamic P2P topology (neighbors change each iteration)
- Aggregation: Decentralized FedAvg (sample-size weighted)
- Execution: Fully parallel local training and aggregation
- Stopping: Early stopping when best validation performance converges
"""

import os
import sys

# Limit OpenMP/MKL thread pools before importing numpy/torch to prevent CPU memory bloat
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import gc
import csv
import math
import json
import time
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from implementation.dataset import get_federated_dataloaders
from implementation.client import Client
from implementation.model import build_model
from implementation.topology import DynamicTopology
from implementation.engine import ParallelDecentralizedEngine
from implementation.early_stopping import EarlyStopping
from implementation.aggregation import decentralized_fedavg
from implementation.attacks import (
    select_malicious_clients,
    poison_client_train_loaders,
    poison_backdoor_train_loaders,
    evaluate_backdoor_asr,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Decentralized Federated Learning on MNIST / CIFAR-10")
    parser.add_argument(
        "--dataset",
        type=str,
        default="mnist",
        choices=["mnist", "cifar10", "cifar"],
        help="Dataset to use: 'mnist' or 'cifar10' ('cifar')"
    )
    parser.add_argument(
        "--partition",
        type=str,
        default="iid",
        choices=["iid", "dirichlet", "shards"],
        help="Data distribution across clients: 'iid', 'dirichlet' (Non-IID), or 'shards' (Non-IID)"
    )
    parser.add_argument("--alpha", type=float, default=0.1, help="Dirichlet alpha for Non-IID (lower = more skewed)")
    parser.add_argument("--classes_per_client", type=int, default=2, help="Shards/classes per client for 'shards' Non-IID")
    parser.add_argument("--num_clients", type=int, default=50, help="Number of decentralized clients")
    parser.add_argument("--neighbors", type=int, default=4, help="Number of peer neighbors per client (k)")
    parser.add_argument("--max_rounds", type=int, default=None, help="Max rounds (default: 25-80 by dataset/model)")
    parser.add_argument("--local_epochs", type=int, default=None, help="Local epochs per round (default: 1 for cnn, 3 for resnet)")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size (default: 32 for cnn, 64 for resnet)")
    parser.add_argument(
        "--model",
        type=str,
        default="cnn",
        choices=["cnn", "resnet", "resnet18_pretrained", "resnet20", "resnet18"],
        help="Model architecture: 'cnn' (TwoLayerCNN), 'resnet' (pretrained ResNet-18), 'resnet20', or 'resnet18'"
    )
    parser.add_argument("--lr", type=float, default=None, help="Client learning rate (default: 0.02 for cnn, 0.015-0.02 for pretrained resnet)")
    parser.add_argument("--momentum", type=float, default=None, help="SGD momentum (default: 0.0 for Non-IID pretrained resnet, 0.9 otherwise)")
    parser.add_argument("--augment", action="store_true", help="Enable CIFAR training data augmentation (auto-enabled for ResNet)")
    parser.add_argument("--patience", type=int, default=None, help="Early stopping patience (default: 4 for iid, 6 for non-iid)")
    parser.add_argument("--min_delta", type=float, default=0.002, help="Early stopping minimum delta")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint save path (auto-set by partition if omitted)")
    parser.add_argument("--results_dir", type=str, default=None, help="Results folder (auto-set under results/mnist/ if omitted)")
    parser.add_argument(
        "--attack",
        type=str,
        default="none",
        choices=["none", "label_flipping", "sign_flipping", "backdoor"],
        help="Adversarial attack to apply during training ('none', 'label_flipping', 'sign_flipping', or 'backdoor')"
    )
    parser.add_argument("--malicious_ratio", type=float, default=0.2, help="Fraction of malicious clients (default: 0.2 = 10/50)")
    parser.add_argument("--flip_mode", type=str, default="symmetric", choices=["symmetric", "targeted"], help="Label flip strategy")
    parser.add_argument("--sign_flip_scale", type=float, default=1.0, help="Sign-flipping scale factor lambda (default: 1.0)")
    parser.add_argument("--target_class", type=int, default=0, help="Target class for backdoor attack (default: 0)")
    parser.add_argument("--poison_rate", type=float, default=0.5, help="Fraction of samples poisoned per malicious client in backdoor (default: 0.5)")
    parser.add_argument("--attack_seed", type=int, default=42, help="Random seed for selecting malicious clients")
    return parser.parse_args()


def evaluate_global_weights(weights, data_loader, device, in_channels: int = 1, image_size: int = 28, model_name: str = "cnn"):
    """Evaluates a consensus state_dict on a global DataLoader."""
    model = build_model(model_name=model_name, num_classes=10, in_channels=in_channels, image_size=image_size).to(device)
    model.load_state_dict({k: v.to(device) for k, v in weights.items()})
    model.eval()
    criterion = torch.nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0
    total_samples = 0

    with torch.no_grad():
        for data, target in data_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            total_loss += loss.item() * len(target)
            preds = output.argmax(dim=1)
            correct += (preds == target).sum().item()
            total_samples += len(target)

    return total_loss / max(total_samples, 1), correct / max(total_samples, 1)


def main():
    args = parse_args()
    dataset_key = "cifar" if args.dataset in ("cifar", "cifar10") else "mnist"
    dataset_label = "CIFAR-10" if dataset_key == "cifar" else "MNIST"
    in_channels = 3 if dataset_key == "cifar" else 1
    image_size = 32 if dataset_key == "cifar" else 28

    model_key = "resnet18_pretrained" if args.model == "resnet" else args.model
    is_pretrained_resnet = model_key == "resnet18_pretrained"
    is_resnet = model_key != "cnn"
    use_augment = bool(args.augment or (dataset_key == "cifar" and is_resnet))
    output_dataset_folder = f"{dataset_key}_resnet" if is_resnet else dataset_key

    is_iid = args.partition == "iid"
    mode_folder = "iid" if is_iid else "non_iid"

    if args.batch_size is None:
        args.batch_size = 64 if is_resnet else 32
    if args.lr is None:
        if is_pretrained_resnet:
            args.lr = 0.015 if is_iid else 0.02
        elif is_resnet:
            args.lr = 0.1
        else:
            args.lr = 0.02
    if args.momentum is None:
        args.momentum = 0.0 if (is_pretrained_resnet and not is_iid) else 0.9
    if args.local_epochs is None:
        if is_pretrained_resnet:
            args.local_epochs = 2 if is_iid else 1
        elif is_resnet:
            args.local_epochs = 3
        else:
            args.local_epochs = 1
    if args.max_rounds is None:
        if is_pretrained_resnet:
            args.max_rounds = 25 if is_iid else 35
        elif is_resnet:
            args.max_rounds = 80 if is_iid else 100
        elif dataset_key == "cifar":
            args.max_rounds = 40 if is_iid else 60
        else:
            args.max_rounds = 25 if is_iid else 40
    if args.patience is None:
        if is_pretrained_resnet:
            args.patience = 6 if is_iid else 8
        elif is_resnet:
            args.patience = 12
        elif dataset_key == "cifar":
            args.patience = 6
        else:
            args.patience = 4 if is_iid else 6
    if args.results_dir is None:
        if args.attack == "none":
            args.results_dir = os.path.join("results", output_dataset_folder, mode_folder)
        else:
            args.results_dir = os.path.join("results", "attacks", args.attack, output_dataset_folder, mode_folder)
    if args.checkpoint is None:
        if args.attack == "none":
            args.checkpoint = os.path.join("checkpoints", output_dataset_folder, mode_folder, "best_decentralized_model.pt")
        else:
            args.checkpoint = os.path.join("checkpoints", "attacks", args.attack, output_dataset_folder, mode_folder, "best_decentralized_model.pt")

    if args.partition == "iid":
        dist_desc = "70% Train, 15% Val, 15% Test (I.I.D.)"
    elif args.partition == "dirichlet":
        dist_desc = f"70% Train, 15% Val, 15% Test (Non-I.I.D. Dirichlet alpha={args.alpha})"
    else:
        dist_desc = f"70% Train, 15% Val, 15% Test (Non-I.I.D. Shards={args.classes_per_client}/client)"

    attack_desc = "None (Clean Baseline)"
    if args.attack == "label_flipping":
        n_mal = int(round(args.num_clients * args.malicious_ratio))
        attack_desc = f"Label Flipping ({args.flip_mode}, {n_mal}/{args.num_clients} clients = {args.malicious_ratio*100:.0f}%)"
    elif args.attack == "sign_flipping":
        n_mal = int(round(args.num_clients * args.malicious_ratio))
        attack_desc = f"Sign Flipping (scale={args.sign_flip_scale}, {n_mal}/{args.num_clients} clients = {args.malicious_ratio*100:.0f}%)"
    elif args.attack == "backdoor":
        n_mal = int(round(args.num_clients * args.malicious_ratio))
        attack_desc = (
            f"Backdoor Trigger (target={args.target_class}, poison_rate={args.poison_rate*100:.0f}%, "
            f"{n_mal}/{args.num_clients} clients = {args.malicious_ratio*100:.0f}%)"
        )

    print("=" * 78)
    print(f"      DECENTRALIZED FEDERATED LEARNING - {dataset_label} EXPERIMENT")
    print("=" * 78)
    print(f"Dataset           : {dataset_label} ({in_channels}x{image_size}x{image_size})")
    print(f"Model             : {model_key.upper()} (Augmentation={'ON' if use_augment else 'OFF'})")
    print(f"Clients           : {args.num_clients} (lr={args.lr}, momentum={args.momentum}, batch_size={args.batch_size}, local_epochs={args.local_epochs})")
    print(f"Dataset Split     : {dist_desc}")
    print(f"Attack            : {attack_desc}")
    print(f"Dynamic Neighbors : k = {args.neighbors} (changes every iteration)")
    print(f"Aggregation       : Decentralized FedAvg (sample-weighted)")
    print(f"Execution         : Fully Parallel Concurrency")
    print(f"Early Stopping    : Patience = {args.patience} rounds (min delta = {args.min_delta})")
    print(f"Results Dir       : {args.results_dir}")
    print(f"Checkpoint Path   : {args.checkpoint}")
    print("=" * 78)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[1/5] Hardware setup: execution device = {device}")

    # 1. Load Data
    print(f"[2/5] Loading {dataset_label} and partitioning across {args.num_clients} clients ({args.partition})...")
    client_loaders, global_loaders = get_federated_dataloaders(
        dataset_name=dataset_key,
        dataset_dir="Dataset",
        num_clients=args.num_clients,
        batch_size=args.batch_size,
        seed=42,
        partition_type=args.partition,
        alpha=args.alpha,
        classes_per_client=args.classes_per_client,
        augment_train=use_augment
    )

    malicious_clients = set()
    if args.attack != "none":
        malicious_clients = select_malicious_clients(
            num_clients=args.num_clients,
            malicious_ratio=args.malicious_ratio,
            seed=args.attack_seed
        )
        if args.attack == "label_flipping":
            poisoned_ids = poison_client_train_loaders(
                client_loaders=client_loaders,
                malicious_clients=malicious_clients,
                flip_mode=args.flip_mode,
            )
            print(f"      [Attack] Label Flipping ({args.flip_mode}) applied to {len(poisoned_ids)} clients: {poisoned_ids}")
        elif args.attack == "sign_flipping":
            print(
                f"      [Attack] Sign Flipping (scale={args.sign_flip_scale}) armed for "
                f"{len(malicious_clients)} clients: {sorted(malicious_clients)}"
            )
        elif args.attack == "backdoor":
            poisoned_ids = poison_backdoor_train_loaders(
                client_loaders=client_loaders,
                malicious_clients=malicious_clients,
                target_class=args.target_class,
                poison_rate=args.poison_rate,
                seed=args.attack_seed,
            )
            print(
                f"      [Attack] Backdoor Trigger (target={args.target_class}, poison_rate={args.poison_rate*100:.0f}%) "
                f"applied to {len(poisoned_ids)} clients: {poisoned_ids}"
            )

    sample_counts = [len(client_loaders[cid]["train"].dataset) for cid in range(args.num_clients)]
    print(f"      Client train sizes -> min: {min(sample_counts)}, max: {max(sample_counts)}, total: {sum(sample_counts)}")

    # 2. Instantiate Clients (with shared initial weights for clean FL convergence)
    print(f"[3/5] Instantiating {args.num_clients} {model_key.upper()} clients (shared initialization)...")
    clients = {}
    weight_decay = 5e-4 if is_resnet else 1e-4
    for cid in range(args.num_clients):
        clients[cid] = Client(
            client_id=cid,
            train_loader=client_loaders[cid]["train"],
            val_loader=client_loaders[cid]["val"],
            test_loader=client_loaders[cid]["test"],
            device=device,
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=weight_decay,
            in_channels=in_channels,
            image_size=image_size,
            model_name=model_key
        )
    init_weights = clients[0].get_weights()
    for cid in range(1, args.num_clients):
        clients[cid].set_weights(init_weights)

    # 3. Setup Dynamic Topology, Parallel Engine, and Early Stopping
    topology = DynamicTopology(
        num_clients=args.num_clients,
        neighbors_per_client=args.neighbors,
        symmetric=True,
        seed=42
    )
    engine = ParallelDecentralizedEngine(
        clients=clients,
        topology=topology,
        attack=args.attack,
        malicious_clients=malicious_clients,
        sign_flip_scale=args.sign_flip_scale,
    )
    early_stopping = EarlyStopping(
        patience=args.patience,
        min_delta=args.min_delta,
        mode="max",
        checkpoint_path=args.checkpoint
    )

    print(f"[4/5] Starting Decentralized Training (Up to {args.max_rounds} rounds, stopping at best model)...")
    print("-" * 88)
    print(
        f"{'Round':<6} | {'Train Loss':<10} | {'Train Acc':<9} | {'Local Val':<9} | "
        f"{'Global Val':<10} | {'Patience':<8} | {'Time (s)':<8}"
    )
    print("-" * 88)

    history = {
        "dataset": dataset_key,
        "model": model_key,
        "partition": args.partition,
        "attack": args.attack,
        "malicious_ratio": args.malicious_ratio if args.attack != "none" else 0.0,
        "flip_mode": args.flip_mode if args.attack == "label_flipping" else None,
        "sign_flip_scale": args.sign_flip_scale if args.attack == "sign_flipping" else None,
        "target_class": args.target_class if args.attack == "backdoor" else None,
        "poison_rate": args.poison_rate if args.attack == "backdoor" else None,
        "malicious_clients": sorted(malicious_clients),
        "alpha": args.alpha if args.partition == "dirichlet" else None,
        "classes_per_client": args.classes_per_client if args.partition == "shards" else None,
        "round": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "global_val_loss": [],
        "global_val_acc": [],
        "round_time": []
    }

    start_total_time = time.time()

    try:
        for r in range(args.max_rounds):
            # Cosine LR decay for ResNet so it converges fast early and settles sharply later
            if is_resnet:
                min_lr = args.lr * 0.05
                cos_factor = 0.5 * (1.0 + math.cos(math.pi * r / max(args.max_rounds, 1)))
                round_lr = min_lr + (args.lr - min_lr) * cos_factor
                for c in clients.values():
                    c.set_lr(round_lr)

            round_stats = engine.run_round(round_num=r, local_epochs=args.local_epochs)

            train_loss = round_stats["avg_train_loss"]
            train_acc = round_stats["avg_train_acc"]
            val_loss = round_stats["avg_val_loss"]
            val_acc = round_stats["avg_val_acc"]
            r_time = round_stats["round_duration"]

            # Consensus weights across all 50 clients (sample-weighted)
            current_round_weights = [clients[i].get_weights() for i in range(args.num_clients)]
            consensus_weights = decentralized_fedavg(
                current_round_weights[0],
                current_round_weights[1:],
                sample_counts=sample_counts
            )
            global_val_loss, global_val_acc = evaluate_global_weights(
                consensus_weights, global_loaders["val"], device,
                in_channels=in_channels, image_size=image_size, model_name=model_key
            )
            del current_round_weights
            gc.collect()

            history["round"].append(r)
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            history["global_val_loss"].append(global_val_loss)
            history["global_val_acc"].append(global_val_acc)
            history["round_time"].append(r_time)

            # For Non-IID, global validation accuracy measures true convergence across all 10 classes
            monitor_metric = val_acc if is_iid else global_val_acc
            is_best = early_stopping.step(metric=monitor_metric, round_num=r, model_weights=consensus_weights)
            best_marker = " ★ (Best)" if is_best else ""
            patience_str = f"{early_stopping.counter}/{args.patience}"

            print(
                f"R{r+1:<5} | {train_loss:<10.4f} | {train_acc*100:<8.2f}% | {val_acc*100:<8.2f}% | "
                f"{global_val_acc*100:<9.2f}% | {patience_str:<8} | {r_time:<6.2f}s{best_marker}"
            )

            if early_stopping.early_stop:
                print("-" * 88)
                print(
                    f"✓ Early stopping triggered at Round {r+1}! Best model was obtained at "
                    f"Round {early_stopping.best_round+1} with monitored Val Acc: {early_stopping.best_score*100:.2f}%."
                )
                break

        total_training_time = time.time() - start_total_time
        print(f"\nTotal decentralized training duration: {total_training_time:.2f}s")

        # 4. Final Evaluation on 15% Held-Out Test Set
        print(f"\n[5/5] Performing Final Evaluation on 15% Test Set with Best Model...")
        best_weights = early_stopping.load_best_weights()

        for cid in range(args.num_clients):
            clients[cid].set_weights(best_weights)

        test_results = engine.parallel_evaluate(dataset_type="test")
    finally:
        engine.close()

    per_client_test = [
        {
            "client_id": cid,
            "is_malicious": cid in malicious_clients,
            "samples": len(client_loaders[cid]["test"].dataset),
            "test_acc": test_results[cid][1],
            "test_loss": test_results[cid][0],
        }
        for cid in range(args.num_clients)
    ]
    best_client = max(per_client_test, key=lambda c: (c["test_acc"], c["samples"]))
    worst_client = min(per_client_test, key=lambda c: (c["test_acc"], -c["samples"]))

    avg_test_loss = sum(r[0] for r in test_results.values()) / args.num_clients
    avg_test_acc = sum(r[1] for r in test_results.values()) / args.num_clients
    global_test_loss, global_test_acc = evaluate_global_weights(
        best_weights, global_loaders["test"], device,
        in_channels=in_channels, image_size=image_size, model_name=model_key
    )

    backdoor_asr = None
    asr_samples = 0
    if args.attack == "backdoor":
        asr_model = build_model(model_name=model_key, num_classes=10, in_channels=in_channels, image_size=image_size).to(device)
        asr_model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})
        backdoor_asr, asr_samples = evaluate_backdoor_asr(
            asr_model, global_loaders["test"], device, target_class=args.target_class
        )
        history["backdoor_asr"] = backdoor_asr

    total_test_samples = len(global_loaders["test"].dataset)
    print("=" * 78)
    print("                  FINAL TEST EVALUATION RESULTS")
    print("=" * 78)
    print(f"Dataset                 : {dataset_label} ({model_key.upper()})")
    print(f"Partition Setup         : {args.partition.upper()}")
    print(f"Best Model Round        : Round {early_stopping.best_round + 1}")
    print(f"Best Monitored Val Acc  : {early_stopping.best_score * 100:.2f}%")
    print(f"Avg Client Test Accuracy: {avg_test_acc * 100:.2f}% (Loss: {avg_test_loss:.4f})")
    print(
        f"Best Client Test Acc    : Client {best_client['client_id']} -> "
        f"{best_client['test_acc'] * 100:.2f}% ({best_client['samples']} samples)"
    )
    print(
        f"Worst Client Test Acc   : Client {worst_client['client_id']} -> "
        f"{worst_client['test_acc'] * 100:.2f}% ({worst_client['samples']} samples)"
    )
    print(f"Global Test Accuracy    : {global_test_acc * 100:.2f}% (Loss: {global_test_loss:.4f}) on {total_test_samples:,} samples")
    if backdoor_asr is not None:
        print(f"Backdoor Attack ASR     : {backdoor_asr * 100:.2f}% (target={args.target_class}) on {asr_samples:,} non-target samples")
    print(f"Best Model Saved To     : {early_stopping.checkpoint_path}")
    print("=" * 78)

    # 5. Save History, Per-Client Breakdown & Plot Curves into results/<dataset>/{iid,non_iid}
    os.makedirs(args.results_dir, exist_ok=True)
    history_path = os.path.join(args.results_dir, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=4)

    per_client_path = os.path.join(args.results_dir, "per_client_test_accuracy.json")
    with open(per_client_path, "w") as f:
        json.dump(
            {
                "dataset": dataset_key,
                "partition": args.partition,
                "attack": args.attack,
                "malicious_ratio": args.malicious_ratio if args.attack != "none" else 0.0,
                "malicious_clients": sorted(malicious_clients),
                "global_test_acc": global_test_acc,
                "avg_client_test_acc": avg_test_acc,
                "backdoor_asr": backdoor_asr,
                "target_class": args.target_class if args.attack == "backdoor" else None,
                "poison_rate": args.poison_rate if args.attack == "backdoor" else None,
                "best_client": best_client,
                "worst_client": worst_client,
                "clients": per_client_test,
            },
            f,
            indent=4,
        )

    per_client_csv = os.path.join(args.results_dir, "per_client_test_accuracy.csv")
    with open(per_client_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["client_id", "is_malicious", "samples", "test_acc", "test_acc_pct", "test_loss"])
        for c in per_client_test:
            writer.writerow([
                c["client_id"],
                c["is_malicious"],
                c["samples"],
                f"{c['test_acc']:.6f}",
                f"{c['test_acc'] * 100:.2f}",
                f"{c['test_loss']:.6f}",
            ])

    plt.figure(figsize=(12, 5))

    title_suffix = f" + {args.attack.upper()}" if args.attack != "none" else ""
    # Loss plot
    plt.subplot(1, 2, 1)
    plt.plot(history["round"], history["train_loss"], label="Train Loss", marker="o")
    plt.plot(history["round"], history["val_loss"], label="Local Val Loss", marker="s")
    plt.plot(history["round"], history["global_val_loss"], label="Global Val Loss", marker="^")
    plt.axvline(x=early_stopping.best_round, color="r", linestyle="--", label=f"Best Round ({early_stopping.best_round+1})")
    plt.title(f"{dataset_label} {model_key.upper()} ({args.partition.upper()}{title_suffix}) Loss")
    plt.xlabel("Round")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()

    # Accuracy plot
    plt.subplot(1, 2, 2)
    plt.plot(history["round"], [a * 100 for a in history["train_acc"]], label="Train Acc", marker="o")
    plt.plot(history["round"], [a * 100 for a in history["val_acc"]], label="Local Val Acc", marker="s")
    plt.plot(history["round"], [a * 100 for a in history["global_val_acc"]], label="Global Val Acc", marker="^")
    plt.axvline(x=early_stopping.best_round, color="r", linestyle="--", label=f"Best Round ({early_stopping.best_round+1})")
    plt.title(f"{dataset_label} {model_key.upper()} ({args.partition.upper()}{title_suffix}) Accuracy (%)")
    plt.xlabel("Round")
    plt.ylabel("Accuracy (%)")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plot_path = os.path.join(args.results_dir, "training_metrics.png")
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"Saved training history to {history_path}")
    print(f"Saved metric curves to {plot_path}")


if __name__ == "__main__":
    main()
