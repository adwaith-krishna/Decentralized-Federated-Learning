from typing import Dict, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from implementation.model import build_model


class Client:
    """
    Federated Learning Client in a decentralized network.
    Maintains:
    - client_id
    - local model (TwoLayerCNN, CIFARResNet20, or PretrainedCIFARResNet18)
    - train, val, and test DataLoaders (with fast GPU-resident batching / offloading on CUDA)
    - local optimizer and loss function
    """
    def __init__(
        self,
        client_id: int,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        device: Optional[torch.device] = None,
        lr: float = 0.01,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
        in_channels: int = 1,
        image_size: int = 28,
        model_name: str = "cnn"
    ):
        self.client_id = client_id
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model = build_model(
            model_name=model_name,
            num_classes=10,
            in_channels=in_channels,
            image_size=image_size
        )
        num_params = sum(p.numel() for p in model.parameters())

        # Offload large models (>1M params like ResNet-18) to CPU between turns so 50 clients fit easily in 6GB VRAM
        self.offload_to_cpu = self.device.type == "cuda" and num_params > 1_000_000
        self.model = model if self.offload_to_cpu else model.to(self.device)

        self.criterion = nn.CrossEntropyLoss()
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=self.lr,
            momentum=self.momentum,
            weight_decay=self.weight_decay
        )

        # Cache datasets on GPU for lightweight models; keep on CPU when offloading large models
        self._gpu_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, bool]] = {}
        if self.device.type == "cuda" and not self.offload_to_cpu:
            for split_name, loader in [("train", train_loader), ("val", val_loader), ("test", test_loader)]:
                ds = loader.dataset
                if hasattr(ds, "images") and hasattr(ds, "labels"):
                    self._gpu_cache[split_name] = (
                        ds.images.to(self.device),
                        ds.labels.to(self.device),
                        bool(getattr(ds, "augment", False)),
                    )

    def _move_optimizer_state(self, target_device: torch.device):
        for state in self.optimizer.state.values():
            for k, v in state.items():
                if torch.is_tensor(v):
                    state[k] = v.to(target_device)

    def _to_compute_device(self):
        if self.offload_to_cpu:
            self.model.to(self.device)
            self._move_optimizer_state(self.device)

    def _to_idle_device(self):
        if self.offload_to_cpu:
            self.model.to("cpu")
            self._move_optimizer_state(torch.device("cpu"))

    def set_lr(self, new_lr: float):
        """Updates the client optimizer learning rate."""
        self.lr = new_lr
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = new_lr

    @staticmethod
    def _augment_batch_gpu(data: torch.Tensor) -> torch.Tensor:
        """Vectorized RandomHorizontalFlip + RandomCrop(32, padding=4) directly on GPU."""
        b, c, h, w = data.shape
        flip_mask = torch.rand(b, 1, 1, 1, device=data.device) < 0.5
        data = torch.where(flip_mask, torch.flip(data, dims=[3]), data)

        padded = F.pad(data, (4, 4, 4, 4), mode="constant", value=0.0)
        top = torch.randint(0, 9, (b,), device=data.device)
        left = torch.randint(0, 9, (b,), device=data.device)
        rows = top[:, None] + torch.arange(h, device=data.device)[None, :]
        cols = left[:, None] + torch.arange(w, device=data.device)[None, :]
        b_idx = torch.arange(b, device=data.device)[:, None, None, None]
        c_idx = torch.arange(c, device=data.device)[None, :, None, None]
        return padded[b_idx, c_idx, rows[:, None, :, None], cols[:, None, None, :]]

    def train_epoch(self, epochs: int = 1) -> Tuple[float, float]:
        """
        Performs local training for a given number of epochs.
        Returns:
            avg_loss: average cross-entropy loss
            accuracy: training classification accuracy (0.0 to 1.0)
        """
        self._to_compute_device()
        try:
            self.model.train()
            total_loss = 0.0
            correct = 0
            total_samples = 0
            use_amp = self.device.type == "cuda"

            if "train" in self._gpu_cache:
                images, labels, do_augment = self._gpu_cache["train"]
                n_samples = len(labels)
                batch_size = self.train_loader.batch_size or 32

                for _ in range(epochs):
                    perm = torch.randperm(n_samples, device=self.device)
                    for start in range(0, n_samples, batch_size):
                        idx = perm[start:start + batch_size]
                        data = images[idx]
                        target = labels[idx]
                        if do_augment:
                            data = self._augment_batch_gpu(data)

                        self.optimizer.zero_grad()
                        with torch.amp.autocast("cuda", enabled=use_amp):
                            output = self.model(data)
                            loss = self.criterion(output, target)
                        loss.backward()
                        self.optimizer.step()

                        total_loss += loss.item() * len(target)
                        preds = output.argmax(dim=1)
                        correct += (preds == target).sum().item()
                        total_samples += len(target)
            else:
                ds = self.train_loader.dataset
                if self.device.type == "cuda" and hasattr(ds, "images") and hasattr(ds, "labels"):
                    images = ds.images.to(self.device)
                    labels = ds.labels.to(self.device)
                    do_augment = bool(getattr(ds, "augment", False))
                    n_samples = len(labels)
                    batch_size = self.train_loader.batch_size or 32

                    for _ in range(epochs):
                        perm = torch.randperm(n_samples, device=self.device)
                        for start in range(0, n_samples, batch_size):
                            idx = perm[start:start + batch_size]
                            if len(idx) < 2 and n_samples >= 2:
                                continue
                            data = images[idx]
                            target = labels[idx]
                            if do_augment:
                                data = self._augment_batch_gpu(data)

                            self.optimizer.zero_grad()
                            with torch.amp.autocast("cuda", enabled=use_amp):
                                output = self.model(data)
                                loss = self.criterion(output, target)
                            loss.backward()
                            self.optimizer.step()

                            total_loss += loss.item() * len(target)
                            preds = output.argmax(dim=1)
                            correct += (preds == target).sum().item()
                            total_samples += len(target)
                    del images, labels
                else:
                    for _ in range(epochs):
                        for data, target in self.train_loader:
                            data, target = data.to(self.device), target.to(self.device)

                            self.optimizer.zero_grad()
                            with torch.amp.autocast("cuda", enabled=use_amp):
                                output = self.model(data)
                                loss = self.criterion(output, target)
                            loss.backward()
                            self.optimizer.step()

                            total_loss += loss.item() * len(target)
                            preds = output.argmax(dim=1)
                            correct += (preds == target).sum().item()
                            total_samples += len(target)

            avg_loss = total_loss / max(total_samples, 1)
            accuracy = correct / max(total_samples, 1)
            return avg_loss, accuracy
        finally:
            self._to_idle_device()
            if self.offload_to_cpu and self.device.type == "cuda":
                torch.cuda.empty_cache()

    def evaluate(self, dataset_type: str = "val") -> Tuple[float, float]:
        """
        Evaluates current local model on 'val' or 'test' set.
        Returns:
            avg_loss: average validation/test loss
            accuracy: validation/test accuracy (0.0 to 1.0)
        """
        self._to_compute_device()
        try:
            self.model.eval()
            split_key = "val" if dataset_type == "val" else "test"
            total_loss = 0.0
            correct = 0
            total_samples = 0
            use_amp = self.device.type == "cuda"

            with torch.no_grad():
                if split_key in self._gpu_cache:
                    images, labels, _ = self._gpu_cache[split_key]
                    n_samples = len(labels)
                    batch_size = max(64, (self.val_loader.batch_size or 32) * 2)
                    for start in range(0, n_samples, batch_size):
                        data = images[start:start + batch_size]
                        target = labels[start:start + batch_size]
                        with torch.amp.autocast("cuda", enabled=use_amp):
                            output = self.model(data)
                            loss = self.criterion(output, target)

                        total_loss += loss.item() * len(target)
                        preds = output.argmax(dim=1)
                        correct += (preds == target).sum().item()
                        total_samples += len(target)
                else:
                    loader = self.val_loader if split_key == "val" else self.test_loader
                    for data, target in loader:
                        data, target = data.to(self.device), target.to(self.device)
                        with torch.amp.autocast("cuda", enabled=use_amp):
                            output = self.model(data)
                            loss = self.criterion(output, target)

                        total_loss += loss.item() * len(target)
                        preds = output.argmax(dim=1)
                        correct += (preds == target).sum().item()
                        total_samples += len(target)

            avg_loss = total_loss / max(total_samples, 1)
            accuracy = correct / max(total_samples, 1)
            return avg_loss, accuracy
        finally:
            self._to_idle_device()
            if self.offload_to_cpu and self.device.type == "cuda":
                torch.cuda.empty_cache()

    def get_weights(self) -> Dict[str, torch.Tensor]:
        """Returns deepcopy of model state_dict on CPU."""
        return {k: v.cpu().clone() for k, v in self.model.state_dict().items()}

    def set_weights(self, state_dict: Dict[str, torch.Tensor]):
        """Loads state_dict into client model."""
        target_device = torch.device("cpu") if self.offload_to_cpu else self.device
        device_state_dict = {k: v.to(target_device) for k, v in state_dict.items()}
        self.model.load_state_dict(device_state_dict)
