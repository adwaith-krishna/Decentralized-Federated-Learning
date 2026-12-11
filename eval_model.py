"""
Evaluation & Inference script for saved best decentralized models.
Evaluates the checkpoint on:
1. Each of the 50 clients' local test partitions (reporting Best & Worst clients).
2. The combined 15% global test dataset without retraining.
Supports MNIST and CIFAR-10, both I.I.D. and Non-I.I.D. setups.
"""

import os
import sys
import csv
import json
import argparse
import numpy as np
import torch

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from implementation.model import build_model
from implementation.dataset import get_federated_dataloaders
from implementation.attacks import evaluate_backdoor_asr


def _evaluate_loader(model, data_loader, criterion, device):
    """Evaluates a model on a single DataLoader and returns (loss, accuracy, num_samples)."""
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

    avg_loss = total_loss / max(total_samples, 1)
    acc = correct / max(total_samples, 1)
    return avg_loss, acc, total_samples


def evaluate_saved_model(
    checkpoint_path: str,
    dataset_name: str = "mnist",
    partition: str = "iid",
    alpha: float = 0.1,
    classes_per_client: int = 2,
    attack: str = "none",
    model_name: str = "cnn",
    save_json: bool = True,
    target_class: int = 0,
):
    if not os.path.exists(checkpoint_path):
        print(f"Error: Model checkpoint not found at {checkpoint_path}")
        return None

    dataset_key = "cifar" if dataset_name in ("cifar", "cifar10") else "mnist"
    dataset_label = "CIFAR-10" if dataset_key == "cifar" else "MNIST"
    in_channels = 3 if dataset_key == "cifar" else 1
    image_size = 32 if dataset_key == "cifar" else 28
    model_key = "resnet18_pretrained" if model_name == "resnet" else model_name
    out_dataset_folder = f"{dataset_key}_resnet" if model_key != "cnn" else dataset_key
    partition_type = "iid" if partition == "iid" else partition

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 72)
    print(f"EVALUATING {dataset_label} {model_key.upper()} ({partition.upper()}) DECENTRALIZED MODEL")
    print(f"Device: {device} | Checkpoint: {checkpoint_path}")
    print("=" * 72)

    # 1. Load Checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    best_round = checkpoint.get("round", "N/A")
    best_val_acc = checkpoint.get("metric", "N/A")

    if isinstance(best_round, int):
        best_round += 1
    if isinstance(best_val_acc, float):
        best_val_acc = f"{best_val_acc * 100:.2f}%"

    print(f"  ✓ Checkpoint converged at      : Round {best_round}")
    print(f"  ✓ Checkpoint validation accuracy: {best_val_acc}")

    # 2. Instantiate Model and Load Weights
    model = build_model(model_name=model_key, num_classes=10, in_channels=in_channels, image_size=image_size).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    # 3. Load Client and Global 15% Test Partitions
    client_loaders, global_loaders = get_federated_dataloaders(
        dataset_name=dataset_key,
        dataset_dir="Dataset",
        num_clients=50,
        batch_size=64,
        seed=42,
        partition_type="dirichlet" if partition == "non_iid" else partition_type,
        alpha=alpha,
        classes_per_client=classes_per_client,
    )

    criterion = torch.nn.CrossEntropyLoss()

    # 4. Per-Client Evaluation
    print("\n[Per-Client Test Accuracy across 50 Clients]")
    print("-" * 52)
    print(f"{'Client':<10} | {'Samples':<8} | {'Test Acc':<10} | {'Test Loss':<10}")
    print("-" * 52)

    per_client = []
    for cid in range(50):
        c_loss, c_acc, c_samples = _evaluate_loader(model, client_loaders[cid]["test"], criterion, device)
        per_client.append({
            "client_id": cid,
            "samples": c_samples,
            "test_acc": c_acc,
            "test_loss": c_loss,
        })
        print(f"Client {cid:<3} | {c_samples:<8} | {c_acc * 100:<8.2f}% | {c_loss:<10.4f}")

    accs = [c["test_acc"] for c in per_client]
    best_client = max(per_client, key=lambda c: (c["test_acc"], c["samples"]))
    worst_client = min(per_client, key=lambda c: (c["test_acc"], -c["samples"]))
    avg_client_acc = float(np.mean(accs))
    std_client_acc = float(np.std(accs))

    # 5. Global Evaluation
    global_loss, global_acc, total_samples = _evaluate_loader(
        model, global_loaders["test"], criterion, device
    )

    backdoor_asr = None
    asr_samples = 0
    if attack == "backdoor":
        backdoor_asr, asr_samples = evaluate_backdoor_asr(
            model, global_loaders["test"], device, target_class=target_class
        )

    print("\n" + "=" * 72)
    print("                   TEST SET SUMMARY")
    print("=" * 72)
    print(f"Total Test Samples       : {total_samples:,}")
    print(f"Global Test Accuracy     : {global_acc * 100:.2f}% (Loss: {global_loss:.4f})")
    if backdoor_asr is not None:
        print(f"Backdoor Attack ASR      : {backdoor_asr * 100:.2f}% (target={target_class}) on {asr_samples:,} non-target samples")
    print(f"Avg Client Test Accuracy : {avg_client_acc * 100:.2f}% (Std: {std_client_acc * 100:.2f}%)")
    print(
        f"Best Client              : Client {best_client['client_id']} -> "
        f"{best_client['test_acc'] * 100:.2f}% ({best_client['samples']} samples)"
    )
    print(
        f"Worst Client             : Client {worst_client['client_id']} -> "
        f"{worst_client['test_acc'] * 100:.2f}% ({worst_client['samples']} samples)"
    )
    print("=" * 72)

    mode_folder = "iid" if partition == "iid" else "non_iid"
    summary = {
        "dataset": dataset_key,
        "partition": partition,
        "attack": attack,
        "checkpoint": checkpoint_path,
        "global_test_acc": global_acc,
        "global_test_loss": global_loss,
        "backdoor_asr": backdoor_asr,
        "target_class": target_class if attack == "backdoor" else None,
        "avg_client_test_acc": avg_client_acc,
        "std_client_test_acc": std_client_acc,
        "best_client": best_client,
        "worst_client": worst_client,
        "clients": per_client,
    }

    if save_json:
        if attack == "none":
            out_dir = os.path.join("results", out_dataset_folder, mode_folder)
        else:
            out_dir = os.path.join("results", "attacks", attack, out_dataset_folder, mode_folder)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "per_client_test_accuracy.json")
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=4)

        csv_path = os.path.join(out_dir, "per_client_test_accuracy.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["client_id", "samples", "test_acc", "test_acc_pct", "test_loss"])
            for c in per_client:
                writer.writerow([
                    c["client_id"],
                    c["samples"],
                    f"{c['test_acc']:.6f}",
                    f"{c['test_acc'] * 100:.2f}",
                    f"{c['test_loss']:.6f}",
                ])
        print(f"Saved per-client breakdown to {out_path} and {csv_path}")

    return summary


def resolve_checkpoint(dataset_key: str, partition: str, attack: str = "none", model_name: str = "cnn", explicit_ckpt: str = None):
    if explicit_ckpt is not None:
        return explicit_ckpt
    mode_folder = "iid" if partition == "iid" else "non_iid"
    model_key = "resnet18_pretrained" if model_name == "resnet" else model_name
    folder = f"{dataset_key}_resnet" if model_key != "cnn" else dataset_key
    if attack == "none":
        ckpt = os.path.join("checkpoints", folder, mode_folder, "best_decentralized_model.pt")
        if not os.path.exists(ckpt) and dataset_key == "mnist" and model_key == "cnn" and mode_folder == "iid":
            ckpt = "checkpoints/best_decentralized_model.pt"
    else:
        ckpt = os.path.join("checkpoints", "attacks", attack, folder, mode_folder, "best_decentralized_model.pt")
    return ckpt


def run_attack_comparison(attack: str = "label_flipping", alpha: float = 0.1, classes_per_client: int = 2, target_class: int = 0):
    """Compares Clean Baseline vs. Attack accuracy across all saved setups and saves chart + CSV/JSON."""
    import matplotlib.pyplot as plt

    configs = [
        ("mnist", "iid", "cnn"),
        ("mnist", "non_iid", "cnn"),
        ("cifar", "iid", "cnn"),
        ("cifar", "non_iid", "cnn"),
        ("cifar", "iid", "resnet"),
        ("cifar", "non_iid", "resnet"),
    ]
    rows = []

    for ds, part, mdl in configs:
        clean_ckpt = resolve_checkpoint(ds, part, attack="none", model_name=mdl)
        atk_ckpt = resolve_checkpoint(ds, part, attack=attack, model_name=mdl)
        if not os.path.exists(clean_ckpt) or not os.path.exists(atk_ckpt):
            print(f"Skipping {ds.upper()} {mdl.upper()} {part.upper()}: missing checkpoint ({clean_ckpt} or {atk_ckpt})")
            continue

        clean_res = evaluate_saved_model(
            clean_ckpt, dataset_name=ds, partition=part, alpha=alpha,
            classes_per_client=classes_per_client, attack="none", model_name=mdl, save_json=False
        )
        atk_res = evaluate_saved_model(
            atk_ckpt, dataset_name=ds, partition=part, alpha=alpha,
            classes_per_client=classes_per_client, attack=attack, model_name=mdl, save_json=True,
            target_class=target_class,
        )
        drop_pct = (clean_res["global_test_acc"] - atk_res["global_test_acc"]) * 100.0
        exp_label = f"{ds.upper()} {'RESNET ' if mdl != 'cnn' else ''}{part.upper()}"
        rows.append({
            "experiment": exp_label,
            "dataset": ds,
            "model": mdl,
            "partition": part,
            "clean_global_acc": clean_res["global_test_acc"],
            "attack_global_acc": atk_res["global_test_acc"],
            "accuracy_drop_pct": drop_pct,
            "attack_asr": atk_res.get("backdoor_asr"),
            "clean_avg_client_acc": clean_res["avg_client_test_acc"],
            "attack_avg_client_acc": atk_res["avg_client_test_acc"],
            "attack_best_client": atk_res["best_client"],
            "attack_worst_client": atk_res["worst_client"],
        })

    if not rows:
        print("No paired clean + attack checkpoints found yet.")
        return

    print("\n" + "=" * 98)
    print(f"        BASELINE (CLEAN) vs. {attack.upper()} ATTACK ACCURACY COMPARISON")
    print("=" * 98)
    asr_col = f" | {'Attack ASR':<10}" if attack == "backdoor" else ""
    print(
        f"{'Experiment':<24} | {'Clean Global':<12} | {'Attack Global':<13} | "
        f"{'Acc Drop':<10} | {'Attack Avg Client':<17}{asr_col}"
    )
    print("-" * 98)
    for r in rows:
        asr_val = f" | {r['attack_asr']*100:<9.2f}%" if (attack == "backdoor" and r["attack_asr"] is not None) else ""
        print(
            f"{r['experiment']:<24} | {r['clean_global_acc']*100:<11.2f}% | "
            f"{r['attack_global_acc']*100:<12.2f}% | {r['accuracy_drop_pct']:>+8.2f}% | "
            f"{r['attack_avg_client_acc']*100:<16.2f}%{asr_val}"
        )
    print("=" * 98)

    out_dir = os.path.join("results", "attacks", attack)
    os.makedirs(out_dir, exist_ok=True)
    comp_json = os.path.join(out_dir, "comparison_summary.json")
    with open(comp_json, "w") as f:
        json.dump(rows, f, indent=4)

    comp_csv = os.path.join(out_dir, "comparison_summary.csv")
    with open(comp_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "experiment", "clean_global_acc_pct", "attack_global_acc_pct",
            "accuracy_drop_pct", "clean_avg_client_acc_pct", "attack_avg_client_acc_pct",
            "attack_best_client_id", "attack_best_client_acc_pct",
            "attack_worst_client_id", "attack_worst_client_acc_pct",
        ])
        for r in rows:
            bc, wc = r["attack_best_client"], r["attack_worst_client"]
            writer.writerow([
                r["experiment"],
                f"{r['clean_global_acc']*100:.2f}",
                f"{r['attack_global_acc']*100:.2f}",
                f"{r['accuracy_drop_pct']:.2f}",
                f"{r['clean_avg_client_acc']*100:.2f}",
                f"{r['attack_avg_client_acc']*100:.2f}",
                bc["client_id"], f"{bc['test_acc']*100:.2f}",
                wc["client_id"], f"{wc['test_acc']*100:.2f}",
            ])

    # Comparison bar chart
    labels = [r["experiment"] for r in rows]
    clean_vals = [r["clean_global_acc"] * 100 for r in rows]
    atk_vals = [r["attack_global_acc"] * 100 for r in rows]
    x = np.arange(len(labels))
    width = 0.35

    plt.figure(figsize=(10, 5))
    b1 = plt.bar(x - width / 2, clean_vals, width, label="Clean Baseline")
    b2 = plt.bar(x + width / 2, atk_vals, width, label=f"{attack.replace('_', ' ').title()} (20% Malicious)")
    plt.ylabel("Global Test Accuracy (%)")
    plt.title(f"Decentralized FL Accuracy: Clean Baseline vs. {attack.replace('_', ' ').title()} Attack")
    plt.xticks(x, labels)
    plt.ylim(0, 108)
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        plt.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    chart_path = os.path.join(out_dir, "comparison_chart.png")
    plt.savefig(chart_path, dpi=200)
    plt.close()
    print(f"Saved comparison outputs to {comp_json}, {comp_csv}, and {chart_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate saved Decentralized FL checkpoint(s)")
    parser.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "cifar10", "cifar"])
    parser.add_argument("--model", type=str, default="cnn", choices=["cnn", "resnet", "resnet18_pretrained", "resnet20", "resnet18"])
    parser.add_argument("--partition", type=str, default="iid", choices=["iid", "non_iid", "dirichlet", "shards"])
    parser.add_argument("--alpha", type=float, default=0.1, help="Dirichlet alpha for Non-IID evaluation")
    parser.add_argument("--classes_per_client", type=int, default=2, help="Classes per client for shards")
    parser.add_argument("--attack", type=str, default="none", choices=["none", "label_flipping", "sign_flipping", "backdoor"])
    parser.add_argument("--target_class", type=int, default=0, help="Target class for backdoor ASR evaluation")
    parser.add_argument("--checkpoint", type=str, default=None, help="Explicit checkpoint path")
    parser.add_argument("--all", action="store_true", help="Evaluate all 4 saved setups (MNIST & CIFAR-10, IID & Non-IID)")
    parser.add_argument("--compare", action="store_true", help="Compare Clean Baseline vs. Attack across all 4 setups")
    args = parser.parse_args()

    if args.compare:
        atk_mode = "label_flipping" if args.attack == "none" else args.attack
        run_attack_comparison(attack=atk_mode, alpha=args.alpha, classes_per_client=args.classes_per_client, target_class=args.target_class)
    elif args.all:
        configs = [
            ("mnist", "iid"),
            ("mnist", "non_iid"),
            ("cifar", "iid"),
            ("cifar", "non_iid"),
        ]
        summaries = []
        for ds, part in configs:
            ckpt = resolve_checkpoint(ds, part, attack=args.attack)
            if os.path.exists(ckpt):
                res = evaluate_saved_model(
                    checkpoint_path=ckpt,
                    dataset_name=ds,
                    partition=part,
                    alpha=args.alpha,
                    classes_per_client=args.classes_per_client,
                    attack=args.attack,
                )
                if res is not None:
                    summaries.append(res)
            else:
                print(f"Skipping {ds} ({part}): checkpoint not found at {ckpt}")

        if summaries:
            print("\n" + "=" * 86)
            print("               CROSS-EXPERIMENT CLIENT ACCURACY SUMMARY")
            print("=" * 86)
            print(
                f"{'Experiment':<20} | {'Global Acc':<10} | {'Avg Client':<10} | "
                f"{'Best Client':<18} | {'Worst Client':<18}"
            )
            print("-" * 86)
            for s in summaries:
                name = f"{s['dataset'].upper()} {s['partition'].upper()}"
                bc = s["best_client"]
                wc = s["worst_client"]
                best_str = f"C{bc['client_id']} ({bc['test_acc']*100:.2f}%)"
                worst_str = f"C{wc['client_id']} ({wc['test_acc']*100:.2f}%)"
                print(
                    f"{name:<20} | {s['global_test_acc']*100:<9.2f}% | {s['avg_client_test_acc']*100:<9.2f}% | "
                    f"{best_str:<18} | {worst_str:<18}"
                )
            print("=" * 86)

            # Save combined summary files
            base_out = "results" if args.attack == "none" else os.path.join("results", "attacks", args.attack)
            os.makedirs(base_out, exist_ok=True)
            summary_json_path = os.path.join(base_out, "client_accuracy_summary.json")
            with open(summary_json_path, "w") as f:
                json.dump(
                    [
                        {
                            "dataset": s["dataset"],
                            "partition": s["partition"],
                            "attack": s["attack"],
                            "global_test_acc": s["global_test_acc"],
                            "global_test_loss": s["global_test_loss"],
                            "avg_client_test_acc": s["avg_client_test_acc"],
                            "std_client_test_acc": s["std_client_test_acc"],
                            "best_client": s["best_client"],
                            "worst_client": s["worst_client"],
                        }
                        for s in summaries
                    ],
                    f,
                    indent=4,
                )

            summary_csv_path = os.path.join(base_out, "client_accuracy_summary.csv")
            with open(summary_csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "dataset", "partition", "attack", "global_test_acc_pct", "avg_client_acc_pct",
                    "std_client_acc_pct", "best_client_id", "best_client_acc_pct", "best_client_samples",
                    "worst_client_id", "worst_client_acc_pct", "worst_client_samples"
                ])
                for s in summaries:
                    bc, wc = s["best_client"], s["worst_client"]
                    writer.writerow([
                        s["dataset"], s["partition"], s["attack"],
                        f"{s['global_test_acc']*100:.2f}", f"{s['avg_client_test_acc']*100:.2f}",
                        f"{s['std_client_test_acc']*100:.2f}",
                        bc["client_id"], f"{bc['test_acc']*100:.2f}", bc["samples"],
                        wc["client_id"], f"{wc['test_acc']*100:.2f}", wc["samples"],
                    ])

            all_clients_csv = os.path.join(base_out, "all_clients_comparison.csv")
            with open(all_clients_csv, "w", newline="") as f:
                writer = csv.writer(f)
                header = ["client_id"]
                for s in summaries:
                    tag = f"{s['dataset']}_{s['partition']}"
                    header.extend([f"{tag}_samples", f"{tag}_acc_pct"])
                writer.writerow(header)
                for cid in range(50):
                    row = [cid]
                    for s in summaries:
                        c = s["clients"][cid]
                        row.extend([c["samples"], f"{c['test_acc']*100:.2f}"])
                    writer.writerow(row)

            print(f"Saved combined summaries to {summary_json_path}, {summary_csv_path}, and {all_clients_csv}")
    else:
        dataset_key = "cifar" if args.dataset in ("cifar", "cifar10") else "mnist"
        ckpt = resolve_checkpoint(dataset_key, args.partition, attack=args.attack, model_name=args.model, explicit_ckpt=args.checkpoint)
        evaluate_saved_model(
            checkpoint_path=ckpt,
            dataset_name=dataset_key,
            partition=args.partition,
            alpha=args.alpha,
            classes_per_client=args.classes_per_client,
            attack=args.attack,
            model_name=args.model,
            target_class=args.target_class,
        )
