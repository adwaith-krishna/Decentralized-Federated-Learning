import os
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class MNISTTensorDataset(Dataset):
    """Custom PyTorch Dataset for MNIST tensors."""
    def __init__(self, images: torch.Tensor, labels: torch.Tensor):
        # images: (N, 28, 28) or (N, 1, 28, 28) in uint8 or float
        if images.ndim == 3:
            images = images.unsqueeze(1)  # (N, 1, 28, 28)
        
        # Convert to float and normalize with standard MNIST mean and std
        if images.dtype != torch.float32:
            images = images.float() / 255.0
        
        # Standard normalization: mean=0.1307, std=0.3081
        self.images = (images - 0.1307) / 0.3081
        self.labels = labels.long()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]


def _read_idx_file(filepath: str) -> torch.Tensor:
    """Reads idx ubyte files using torchvision or fallback numpy."""
    try:
        from torchvision.datasets.mnist import read_image_file, read_label_file
        if "images" in filepath or "idx3" in filepath:
            return read_image_file(filepath)
        else:
            return read_label_file(filepath)
    except Exception:
        # Fallback reading
        with open(filepath, 'rb') as f:
            data = f.read()
        import struct
        magic = struct.unpack('>H', data[2:4])[0]
        if magic == 2051:  # images
            num_imgs, rows, cols = struct.unpack('>III', data[4:16])
            imgs = np.frombuffer(data[16:], dtype=np.uint8).reshape(num_imgs, rows, cols)
            return torch.from_numpy(imgs)
        elif magic == 2049:  # labels
            num_lbls = struct.unpack('>I', data[4:8])[0]
            lbls = np.frombuffer(data[8:], dtype=np.uint8)
            return torch.from_numpy(lbls)
        else:
            raise ValueError(f"Unrecognized idx format in {filepath}")


def load_mnist_all(dataset_dir: str = "Dataset"):
    """
    Loads all 70,000 MNIST images and labels from the Dataset directory.
    Supports files located directly in `dataset_dir` or inside a `mnist` subfolder.
    Combines 60,000 training and 10,000 test samples.
    """
    mnist_subdir = os.path.join(dataset_dir, "mnist")
    if not os.path.exists(os.path.join(dataset_dir, "train-images.idx3-ubyte")) and os.path.exists(
        os.path.join(mnist_subdir, "train-images.idx3-ubyte")
    ):
        dataset_dir = mnist_subdir

    train_img_path = os.path.join(dataset_dir, "train-images.idx3-ubyte")
    train_lbl_path = os.path.join(dataset_dir, "train-labels.idx1-ubyte")
    test_img_path = os.path.join(dataset_dir, "t10k-images.idx3-ubyte")
    test_lbl_path = os.path.join(dataset_dir, "t10k-labels.idx1-ubyte")

    for p in [train_img_path, train_lbl_path, test_img_path, test_lbl_path]:
        if not os.path.exists(p):
            from torchvision.datasets import MNIST
            train_ds = MNIST(root=dataset_dir, train=True, download=True)
            test_ds = MNIST(root=dataset_dir, train=False, download=True)
            all_images = torch.cat([train_ds.data, test_ds.data], dim=0)
            all_labels = torch.cat([train_ds.targets, test_ds.targets], dim=0)
            return all_images, all_labels

    train_imgs = _read_idx_file(train_img_path)
    train_lbls = _read_idx_file(train_lbl_path)
    test_imgs = _read_idx_file(test_img_path)
    test_lbls = _read_idx_file(test_lbl_path)

    all_images = torch.cat([train_imgs, test_imgs], dim=0)
    all_labels = torch.cat([train_lbls, test_lbls], dim=0)

    return all_images, all_labels


class CIFARTensorDataset(Dataset):
    """Custom PyTorch Dataset for CIFAR-10 tensors with optional train-time augmentation."""
    def __init__(self, images: torch.Tensor, labels: torch.Tensor, augment: bool = False):
        # images: (N, 3, 32, 32) or (N, 32, 32, 3) in uint8 or float
        if images.ndim == 4 and images.shape[-1] == 3:
            images = images.permute(0, 3, 1, 2)

        if images.dtype != torch.float32:
            images = images.float() / 255.0

        # Standard CIFAR-10 channel normalization
        mean = torch.tensor([0.4914, 0.4822, 0.4465], dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.2470, 0.2435, 0.2616], dtype=torch.float32).view(1, 3, 1, 1)
        self.images = (images - mean) / std
        self.labels = labels.long()
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.images[idx]
        if self.augment:
            # Random horizontal flip (p=0.5)
            if torch.rand(1).item() < 0.5:
                img = torch.flip(img, dims=[2])
            # RandomCrop(32, padding=4) via zero-padding + random 32x32 slice
            padded = torch.nn.functional.pad(img, (4, 4, 4, 4), mode="constant", value=0.0)
            top = int(torch.randint(0, 9, (1,)).item())
            left = int(torch.randint(0, 9, (1,)).item())
            img = padded[:, top:top + 32, left:left + 32]
        return img, self.labels[idx]


def _resolve_cifar_batches_dir(dataset_dir: str = "Dataset"):
    """Finds cifar-10-batches-py directory under common Dataset layouts."""
    candidates = [
        dataset_dir,
        os.path.join(dataset_dir, "cifar-10-batches-py"),
        os.path.join(dataset_dir, "cifar"),
        os.path.join(dataset_dir, "cifar", "cifar-10-batches-py"),
        os.path.join(dataset_dir, "cifar", "cifar-10-python", "cifar-10-batches-py"),
    ]
    for cand in candidates:
        if os.path.exists(os.path.join(cand, "data_batch_1")) and os.path.exists(os.path.join(cand, "test_batch")):
            return cand
    return None


def load_cifar10_all(dataset_dir: str = "Dataset"):
    """
    Loads all 60,000 CIFAR-10 images and labels (50,000 train + 10,000 test).
    Reads local cifar-10-batches-py files if present, or falls back to torchvision download.
    Returns:
        all_images: torch.Tensor of shape (60000, 3, 32, 32), dtype uint8
        all_labels: torch.Tensor of shape (60000,), dtype int64
    """
    import pickle

    batches_dir = _resolve_cifar_batches_dir(dataset_dir)
    if batches_dir is not None:
        img_chunks = []
        lbl_chunks = []
        batch_files = [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]
        for fname in batch_files:
            with open(os.path.join(batches_dir, fname), "rb") as f:
                batch = pickle.load(f, encoding="bytes")
            imgs = batch[b"data"].reshape(-1, 3, 32, 32)
            lbls = np.array(batch[b"labels"], dtype=np.int64)
            img_chunks.append(torch.from_numpy(imgs))
            lbl_chunks.append(torch.from_numpy(lbls))
        return torch.cat(img_chunks, dim=0), torch.cat(lbl_chunks, dim=0)

    from torchvision.datasets import CIFAR10
    train_ds = CIFAR10(root=os.path.join(dataset_dir, "cifar"), train=True, download=True)
    test_ds = CIFAR10(root=os.path.join(dataset_dir, "cifar"), train=False, download=True)
    all_images = torch.cat([
        torch.from_numpy(train_ds.data).permute(0, 3, 1, 2),
        torch.from_numpy(test_ds.data).permute(0, 3, 1, 2),
    ], dim=0)
    all_labels = torch.cat([
        torch.tensor(train_ds.targets, dtype=torch.long),
        torch.tensor(test_ds.targets, dtype=torch.long),
    ], dim=0)
    return all_images, all_labels


def split_70_15_15(images: torch.Tensor, labels: torch.Tensor, seed: int = 42):
    """
    Splits the full dataset (e.g., 70,000 MNIST or 60,000 CIFAR-10) into:
      - 70% Train (49,000 MNIST / 42,000 CIFAR-10)
      - 15% Validation (10,500 MNIST / 9,000 CIFAR-10)
      - 15% Test (10,500 MNIST / 9,000 CIFAR-10)
    Uses stratified sampling to preserve class distribution across splits.
    """
    num_samples = len(labels)
    assert num_samples > 0, "Dataset cannot be empty"

    rng = np.random.default_rng(seed)

    target_train = int(round(num_samples * 0.70))
    target_val = int(round(num_samples * 0.15))
    target_test = num_samples - target_train - target_val

    classes = torch.unique(labels).numpy()
    train_indices = []
    val_indices = []
    test_indices = []

    # Proportional split per class
    for c in classes:
        c_indices = (labels == c).nonzero(as_tuple=True)[0].numpy()
        rng.shuffle(c_indices)
        
        n_c = len(c_indices)
        n_train = int(n_c * 0.70)
        n_val = int(n_c * 0.15)
        
        train_indices.extend(c_indices[:n_train])
        val_indices.extend(c_indices[n_train:n_train + n_val])
        test_indices.extend(c_indices[n_train + n_val:])

    # Reconcile integer rounding to ensure exact target counts
    rem_train = target_train - len(train_indices)
    if rem_train > 0:
        train_indices.extend(test_indices[-rem_train:])
        test_indices = test_indices[:-rem_train]
    elif rem_train < 0:
        test_indices.extend(train_indices[rem_train:])
        train_indices = train_indices[:rem_train]

    rem_val = target_val - len(val_indices)
    if rem_val > 0:
        val_indices.extend(test_indices[-rem_val:])
        test_indices = test_indices[:-rem_val]
    elif rem_val < 0:
        test_indices.extend(val_indices[rem_val:])
        val_indices = val_indices[:rem_val]

    train_indices = np.array(train_indices)
    val_indices = np.array(val_indices)
    test_indices = np.array(test_indices)

    assert len(train_indices) == target_train, f"Train count {len(train_indices)} != {target_train}"
    assert len(val_indices) == target_val, f"Val count {len(val_indices)} != {target_val}"
    assert len(test_indices) == target_test, f"Test count {len(test_indices)} != {target_test}"

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    rng.shuffle(test_indices)

    splits = {
        "train": (images[train_indices], labels[train_indices]),
        "val": (images[val_indices], labels[val_indices]),
        "test": (images[test_indices], labels[test_indices]),
    }
    return splits


def partition_iid(images: torch.Tensor, labels: torch.Tensor, num_clients: int = 50, seed: int = 42):
    """
    Partitions the given split across num_clients in an I.I.D. manner.
    Ensures each client receives an equal share and balanced class distribution.
    """
    rng = np.random.default_rng(seed)
    num_samples = len(labels)
    assert num_samples % num_clients == 0, f"{num_samples} not divisible by {num_clients}"
    samples_per_client = num_samples // num_clients

    classes = torch.unique(labels).numpy()
    client_indices = [[] for _ in range(num_clients)]

    # Distribute samples continuously across clients per class to maintain class balance
    client_turn = 0
    for c in classes:
        c_indices = (labels == c).nonzero(as_tuple=True)[0].numpy()
        rng.shuffle(c_indices)
        for idx in c_indices:
            client_indices[client_turn % num_clients].append(idx)
            client_turn += 1

    client_datasets = {}
    for cid in range(num_clients):
        c_idx = np.array(client_indices[cid])
        assert len(c_idx) == samples_per_client, f"Client {cid} got {len(c_idx)}, expected {samples_per_client}"
        rng.shuffle(c_idx)
        client_datasets[cid] = (images[c_idx], labels[c_idx])

    return client_datasets


def partition_non_iid_dirichlet(
    images: torch.Tensor,
    labels: torch.Tensor,
    num_clients: int = 50,
    alpha: float = 0.1,
    seed: int = 42,
    min_samples_per_client: int = 10,
    class_proportions: np.ndarray = None,
):
    """
    Partitions data across num_clients in a Non-I.I.D. manner using a Dirichlet distribution Dir(alpha).
    Smaller alpha produces stronger label skew across clients; larger alpha approaches I.I.D.

    Args:
        images: Image tensor (N, ...).
        labels: Label tensor (N,).
        num_clients: Number of decentralized clients.
        alpha: Dirichlet concentration parameter.
        seed: Random seed.
        min_samples_per_client: Minimum samples guaranteed per client.
        class_proportions: Optional precomputed (num_classes, num_clients) probability matrix
            so val/test splits match the train label skew per client.

    Returns:
        client_datasets: Dict[cid, (images, labels)]
        proportions: (num_classes, num_clients) numpy array of class allocation proportions.
    """
    rng = np.random.default_rng(seed)
    classes = np.sort(torch.unique(labels).numpy())
    num_classes = len(classes)

    if class_proportions is not None:
        proportions = class_proportions
        client_indices = [[] for _ in range(num_clients)]
        for c_idx_pos, c in enumerate(classes):
            c_indices = (labels == c).nonzero(as_tuple=True)[0].numpy()
            rng.shuffle(c_indices)
            probs = proportions[c_idx_pos]
            probs = probs / probs.sum()
            split_points = (np.cumsum(probs)[:-1] * len(c_indices)).astype(int)
            shards = np.split(c_indices, split_points)
            for cid in range(num_clients):
                client_indices[cid].extend(shards[cid].tolist())
    else:
        min_size = 0
        attempts = 0
        proportions = None
        client_indices = None

        while min_size < min_samples_per_client and attempts < 500:
            attempts += 1
            client_indices = [[] for _ in range(num_clients)]
            proportions = np.zeros((num_classes, num_clients), dtype=np.float64)

            for c_idx_pos, c in enumerate(classes):
                c_indices = (labels == c).nonzero(as_tuple=True)[0].numpy()
                rng.shuffle(c_indices)
                p = rng.dirichlet(np.repeat(alpha, num_clients))
                proportions[c_idx_pos] = p
                split_points = (np.cumsum(p)[:-1] * len(c_indices)).astype(int)
                shards = np.split(c_indices, split_points)
                for cid in range(num_clients):
                    client_indices[cid].extend(shards[cid].tolist())

            min_size = min(len(idx_list) for idx_list in client_indices)

    # Ensure every client meets the minimum sample count (e.g. >=1 for val/test, >=16 for train)
    for cid in range(num_clients):
        while len(client_indices[cid]) < min_samples_per_client:
            largest_cid = max(range(num_clients), key=lambda k: len(client_indices[k]))
            if len(client_indices[largest_cid]) <= min_samples_per_client:
                break
            client_indices[cid].append(client_indices[largest_cid].pop())

    client_datasets = {}
    for cid in range(num_clients):
        c_idx = np.array(client_indices[cid], dtype=np.int64)
        rng.shuffle(c_idx)
        client_datasets[cid] = (images[c_idx], labels[c_idx])

    return client_datasets, proportions


def partition_non_iid_shards(
    images: torch.Tensor,
    labels: torch.Tensor,
    num_clients: int = 50,
    classes_per_client: int = 2,
    seed: int = 42,
    shard_assignments: np.ndarray = None,
):
    """
    Pathological Non-I.I.D. partitioning via label-sorted shards.
    Sorts samples by digit label, divides into (num_clients * classes_per_client) equal shards,
    and assigns `classes_per_client` shards to each client.

    Returns:
        client_datasets: Dict[cid, (images, labels)]
        assignments: (num_clients, classes_per_client) array of assigned shard IDs.
    """
    rng = np.random.default_rng(seed)
    num_samples = len(labels)
    num_shards = num_clients * classes_per_client
    assert num_samples % num_shards == 0, f"{num_samples} not divisible by {num_shards} shards"
    shard_size = num_samples // num_shards

    # Sort indices stably by class label so shards contain pure/dominant digits
    sorted_indices = torch.argsort(labels, stable=True).numpy()

    if shard_assignments is None:
        shard_ids = np.arange(num_shards)
        rng.shuffle(shard_ids)
        shard_assignments = shard_ids.reshape(num_clients, classes_per_client)

    client_datasets = {}
    for cid in range(num_clients):
        c_idx_parts = []
        for s_id in shard_assignments[cid]:
            start = s_id * shard_size
            end = start + shard_size
            c_idx_parts.append(sorted_indices[start:end])
        c_idx = np.concatenate(c_idx_parts)
        rng.shuffle(c_idx)
        client_datasets[cid] = (images[c_idx], labels[c_idx])

    return client_datasets, shard_assignments


def _build_federated_dataloaders(
    all_images: torch.Tensor,
    all_labels: torch.Tensor,
    dataset_cls,
    num_clients: int = 50,
    batch_size: int = 32,
    seed: int = 42,
    partition_type: str = "iid",
    alpha: float = 0.1,
    classes_per_client: int = 2,
    augment_train: bool = False,
):
    """Shared pipeline that splits 70-15-15, partitions across clients, and builds DataLoaders."""
    splits = split_70_15_15(all_images, all_labels, seed=seed)

    ptype = partition_type.lower()
    if ptype == "non_iid":
        ptype = "dirichlet"

    if ptype == "iid":
        train_partitions = partition_iid(splits["train"][0], splits["train"][1], num_clients, seed=seed)
        val_partitions = partition_iid(splits["val"][0], splits["val"][1], num_clients, seed=seed + 1)
        test_partitions = partition_iid(splits["test"][0], splits["test"][1], num_clients, seed=seed + 2)
    elif ptype == "dirichlet":
        train_partitions, props = partition_non_iid_dirichlet(
            splits["train"][0], splits["train"][1], num_clients, alpha=alpha, seed=seed, min_samples_per_client=16
        )
        val_partitions, _ = partition_non_iid_dirichlet(
            splits["val"][0], splits["val"][1], num_clients, alpha=alpha, seed=seed + 1,
            min_samples_per_client=1, class_proportions=props
        )
        test_partitions, _ = partition_non_iid_dirichlet(
            splits["test"][0], splits["test"][1], num_clients, alpha=alpha, seed=seed + 2,
            min_samples_per_client=1, class_proportions=props
        )
    elif ptype == "shards":
        train_partitions, assignments = partition_non_iid_shards(
            splits["train"][0], splits["train"][1], num_clients, classes_per_client=classes_per_client, seed=seed
        )
        val_partitions, _ = partition_non_iid_shards(
            splits["val"][0], splits["val"][1], num_clients, classes_per_client=classes_per_client,
            seed=seed + 1, shard_assignments=assignments
        )
        test_partitions, _ = partition_non_iid_shards(
            splits["test"][0], splits["test"][1], num_clients, classes_per_client=classes_per_client,
            seed=seed + 2, shard_assignments=assignments
        )
    else:
        raise ValueError(f"Unsupported partition_type '{partition_type}'. Choose 'iid', 'dirichlet', or 'shards'.")

    client_loaders = {}
    for cid in range(num_clients):
        if augment_train:
            train_ds = dataset_cls(*train_partitions[cid], augment=True)
        else:
            train_ds = dataset_cls(*train_partitions[cid])
        val_ds = dataset_cls(*val_partitions[cid])
        test_ds = dataset_cls(*test_partitions[cid])

        client_loaders[cid] = {
            "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True),
            "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False),
            "test": DataLoader(test_ds, batch_size=batch_size, shuffle=False),
        }

    global_val_ds = dataset_cls(*splits["val"])
    global_test_ds = dataset_cls(*splits["test"])

    global_loaders = {
        "val": DataLoader(global_val_ds, batch_size=batch_size * 2, shuffle=False),
        "test": DataLoader(global_test_ds, batch_size=batch_size * 2, shuffle=False)
    }

    return client_loaders, global_loaders


def get_federated_mnist_dataloaders(
    dataset_dir: str = "Dataset",
    num_clients: int = 50,
    batch_size: int = 32,
    seed: int = 42,
    partition_type: str = "iid",
    alpha: float = 0.1,
    classes_per_client: int = 2,
):
    """Loads MNIST (70,000 samples), performs 70-15-15 split, and returns client & global DataLoaders."""
    all_images, all_labels = load_mnist_all(dataset_dir)
    return _build_federated_dataloaders(
        all_images=all_images,
        all_labels=all_labels,
        dataset_cls=MNISTTensorDataset,
        num_clients=num_clients,
        batch_size=batch_size,
        seed=seed,
        partition_type=partition_type,
        alpha=alpha,
        classes_per_client=classes_per_client,
    )


def get_federated_cifar10_dataloaders(
    dataset_dir: str = "Dataset",
    num_clients: int = 50,
    batch_size: int = 32,
    seed: int = 42,
    partition_type: str = "iid",
    alpha: float = 0.1,
    classes_per_client: int = 2,
    augment_train: bool = False,
):
    """Loads CIFAR-10 (60,000 samples), performs 70-15-15 split, and returns client & global DataLoaders."""
    all_images, all_labels = load_cifar10_all(dataset_dir)
    return _build_federated_dataloaders(
        all_images=all_images,
        all_labels=all_labels,
        dataset_cls=CIFARTensorDataset,
        num_clients=num_clients,
        batch_size=batch_size,
        seed=seed,
        partition_type=partition_type,
        alpha=alpha,
        classes_per_client=classes_per_client,
        augment_train=augment_train,
    )


def get_federated_dataloaders(
    dataset_name: str = "mnist",
    dataset_dir: str = "Dataset",
    num_clients: int = 50,
    batch_size: int = 32,
    seed: int = 42,
    partition_type: str = "iid",
    alpha: float = 0.1,
    classes_per_client: int = 2,
    augment_train: bool = False,
):
    """Unified dataloader factory supporting 'mnist' and 'cifar10'/'cifar'."""
    name = dataset_name.lower()
    if name == "mnist":
        return get_federated_mnist_dataloaders(
            dataset_dir=dataset_dir,
            num_clients=num_clients,
            batch_size=batch_size,
            seed=seed,
            partition_type=partition_type,
            alpha=alpha,
            classes_per_client=classes_per_client,
        )
    elif name in ("cifar", "cifar10"):
        return get_federated_cifar10_dataloaders(
            dataset_dir=dataset_dir,
            num_clients=num_clients,
            batch_size=batch_size,
            seed=seed,
            partition_type=partition_type,
            alpha=alpha,
            classes_per_client=classes_per_client,
            augment_train=augment_train,
        )
    else:
        raise ValueError(f"Unsupported dataset '{dataset_name}'. Choose 'mnist' or 'cifar10'.")
