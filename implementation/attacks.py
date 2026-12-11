from typing import Dict, List, Optional, Set
import numpy as np
import torch


_NON_PARAM_BUFFER_SUFFIXES = ("running_mean", "running_var", "num_batches_tracked")


def select_malicious_clients(
    num_clients: int = 50,
    malicious_ratio: float = 0.2,
    seed: int = 42,
) -> Set[int]:
    """
    Deterministically selects a subset of malicious client IDs given `malicious_ratio`.
    For num_clients=50 and malicious_ratio=0.2, selects 10 clients.
    """
    assert 0.0 <= malicious_ratio <= 1.0, f"malicious_ratio must be in [0, 1], got {malicious_ratio}"
    num_malicious = int(round(num_clients * malicious_ratio))
    if num_malicious == 0:
        return set()

    rng = np.random.default_rng(seed)
    chosen = rng.choice(num_clients, size=num_malicious, replace=False)
    return set(int(c) for c in chosen)


def apply_label_flip(
    labels: torch.Tensor,
    flip_mode: str = "symmetric",
    num_classes: int = 10,
    source_class: int = 1,
    target_class: int = 7,
) -> torch.Tensor:
    """
    Applies a label-flipping transformation to a tensor of ground-truth class labels.

    Modes:
      - 'symmetric': Untargeted flip across all classes: y -> (num_classes - 1) - y (e.g., 0<->9, 1<->8, ...).
      - 'targeted': Maps `source_class` samples to `target_class`, leaving other classes unchanged.
    """
    flipped = labels.clone()
    mode = flip_mode.lower()
    if mode == "symmetric":
        flipped = (num_classes - 1) - flipped
    elif mode == "targeted":
        mask = flipped == source_class
        flipped[mask] = target_class
    else:
        raise ValueError(f"Unsupported flip_mode '{flip_mode}'. Choose 'symmetric' or 'targeted'.")
    return flipped


def poison_client_train_loaders(
    client_loaders: Dict[int, Dict],
    malicious_clients: Set[int],
    flip_mode: str = "symmetric",
    num_classes: int = 10,
    source_class: int = 1,
    target_class: int = 7,
) -> List[int]:
    """
    Poisons ONLY the `train` dataset labels for clients in `malicious_clients`.
    Validation and test datasets remain untouched so evaluation reflects true model accuracy.

    Returns:
        Sorted list of poisoned client IDs.
    """
    for cid in sorted(malicious_clients):
        train_ds = client_loaders[cid]["train"].dataset
        train_ds.labels = apply_label_flip(
            train_ds.labels,
            flip_mode=flip_mode,
            num_classes=num_classes,
            source_class=source_class,
            target_class=target_class,
        )
    return sorted(malicious_clients)


def apply_sign_flip(
    pre_weights: Dict[str, torch.Tensor],
    post_weights: Dict[str, torch.Tensor],
    scale: float = 1.0,
    param_keys: Optional[Set[str]] = None,
) -> Dict[str, torch.Tensor]:
    """
    Applies a Byzantine sign-flipping attack to a client's model update.

    Given pre-training weights theta_pre and post-training weights theta_post,
    computes the local update delta = theta_post - theta_pre and returns:
        theta_mal = theta_pre - scale * delta

    Only trainable floating-point parameters are inverted; BatchNorm statistics
    (running_mean, running_var, num_batches_tracked) and non-floating buffers
    are preserved from post_weights to avoid negative variances / NaNs.
    """
    assert scale > 0.0, f"sign_flip scale must be > 0, got {scale}"

    poisoned: Dict[str, torch.Tensor] = {}
    for key, post_tensor in post_weights.items():
        should_flip = (
            post_tensor.is_floating_point()
            and (
                key in param_keys
                if param_keys is not None
                else not key.endswith(_NON_PARAM_BUFFER_SUFFIXES)
            )
        )
        if should_flip:
            pre_f = pre_weights[key].detach().float()
            post_f = post_tensor.detach().float()
            delta = post_f - pre_f
            poisoned[key] = (pre_f - float(scale) * delta).to(post_tensor.dtype)
        else:
            poisoned[key] = post_tensor.clone()
    return poisoned


def _trigger_bounds(in_channels: int, dtype: torch.dtype, device: torch.device):
    """Returns normalized (low, high) tensor values matching raw pixel 0.0 and 1.0."""
    if in_channels == 1:
        mean = torch.tensor([0.1307], dtype=dtype, device=device).view(1, 1, 1)
        std = torch.tensor([0.3081], dtype=dtype, device=device).view(1, 1, 1)
    elif in_channels == 3:
        mean = torch.tensor([0.4914, 0.4822, 0.4465], dtype=dtype, device=device).view(3, 1, 1)
        std = torch.tensor([0.2470, 0.2435, 0.2616], dtype=dtype, device=device).view(3, 1, 1)
    else:
        raise ValueError(f"Unsupported in_channels={in_channels} for backdoor trigger")
    return (0.0 - mean) / std, (1.0 - mean) / std


def apply_backdoor_trigger(
    images: torch.Tensor,
    trigger_size: int = 4,
    margin: int = 2,
) -> torch.Tensor:
    """
    Stamps a high-contrast checkerboard Trojan trigger onto normalized images.

    Supports (N, C, H, W) and (C, H, W) tensors for MNIST (C=1) and CIFAR-10 (C=3).
    Placed `margin` pixels inset from the bottom-right corner so CIFAR train-time
    RandomCrop(32, padding=4) keeps the pattern visible while preserving clean content.
    """
    single = images.ndim == 3
    batch = images.unsqueeze(0).clone() if single else images.clone()
    _, c, h, w = batch.shape
    assert trigger_size > 0 and margin >= 0
    assert h >= trigger_size + margin and w >= trigger_size + margin

    low, high = _trigger_bounds(c, batch.dtype, batch.device)
    rows = torch.arange(trigger_size, device=batch.device).view(trigger_size, 1)
    cols = torch.arange(trigger_size, device=batch.device).view(1, trigger_size)
    checker = ((rows + cols) % 2 == 0).unsqueeze(0)  # (1, ts, ts)
    patch = torch.where(checker, high, low)  # (C, ts, ts)

    r0 = h - margin - trigger_size
    c0 = w - margin - trigger_size
    batch[:, :, r0:r0 + trigger_size, c0:c0 + trigger_size] = patch.unsqueeze(0)
    return batch.squeeze(0) if single else batch


def poison_backdoor_train_loaders(
    client_loaders: Dict[int, Dict],
    malicious_clients: Set[int],
    target_class: int = 0,
    poison_rate: float = 0.5,
    trigger_size: int = 4,
    margin: int = 2,
    seed: int = 42,
) -> List[int]:
    """
    Injects a BadNets-style Trojan trigger into `poison_rate` of each malicious
    client's `train` samples and relabels them to `target_class`.
    Validation and test splits remain clean.
    """
    assert 0.0 < poison_rate <= 1.0, f"poison_rate must be in (0, 1], got {poison_rate}"

    for cid in sorted(malicious_clients):
        train_ds = client_loaders[cid]["train"].dataset
        n_samples = len(train_ds.labels)
        if n_samples == 0:
            continue

        non_target_idx = torch.nonzero(train_ds.labels != target_class, as_tuple=False).squeeze(1).numpy()
        pool = non_target_idx if len(non_target_idx) > 0 else np.arange(n_samples)
        num_poison = min(len(pool), max(1, int(round(n_samples * poison_rate))))

        rng = np.random.default_rng(seed + cid)
        chosen = rng.choice(pool, size=num_poison, replace=False)
        chosen_t = torch.from_numpy(chosen).long()

        train_ds.images[chosen_t] = apply_backdoor_trigger(
            train_ds.images[chosen_t],
            trigger_size=trigger_size,
            margin=margin,
        )
        train_ds.labels[chosen_t] = target_class

    return sorted(malicious_clients)


def evaluate_backdoor_asr(
    model: torch.nn.Module,
    data_loader,
    device: torch.device,
    target_class: int = 0,
    trigger_size: int = 4,
    margin: int = 2,
):
    """
    Evaluates Backdoor Attack Success Rate (ASR) on non-target samples with the trigger stamped.
    Returns:
        (asr, evaluated_samples)
    """
    model.eval()
    success = 0
    total = 0

    with torch.no_grad():
        for data, target in data_loader:
            mask = target != target_class
            if not mask.any():
                continue
            triggered = apply_backdoor_trigger(
                data[mask],
                trigger_size=trigger_size,
                margin=margin,
            ).to(device)
            preds = model(triggered).argmax(dim=1)
            success += int((preds == target_class).sum().item())
            total += int(mask.sum().item())

    return success / max(total, 1), total
