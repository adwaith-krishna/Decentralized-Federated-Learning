from typing import Dict, List, Set
import numpy as np
import torch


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
