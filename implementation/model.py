import torch
import torch.nn as nn
import torch.nn.functional as F


class TwoLayerCNN(nn.Module):
    """
    Custom 2-Layer Convolutional Neural Network for MNIST (1x28x28) or CIFAR-10 (3x32x32).
    - Layer 1: Conv2d(in_channels -> 32, 3x3, padding=1) + ReLU + MaxPool2d(2x2)
    - Layer 2: Conv2d(32 -> 64, 3x3, padding=1) + ReLU + MaxPool2d(2x2)
    - Output Head: Linear(64 * (image_size//4) * (image_size//4) -> num_classes)
    """
    def __init__(self, num_classes: int = 10, in_channels: int = 1, image_size: int = 28):
        super(TwoLayerCNN, self).__init__()
        assert image_size % 4 == 0, f"image_size ({image_size}) must be divisible by 4 after two 2x2 pools"
        feature_map_size = image_size // 4

        # Conv Layer 1
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=32, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Conv Layer 2
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Linear Classifier Head
        self.fc = nn.Linear(64 * feature_map_size * feature_map_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Layer 1
        x = self.conv1(x)
        x = F.relu(x)
        x = self.pool1(x)

        # Layer 2
        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool2(x)

        # Flatten and classify
        x = torch.flatten(x, start_dim=1)
        x = self.fc(x)
        return x


def _group_norm(num_channels: int) -> nn.GroupNorm:
    """GroupNorm helper (FL-friendly replacement for BatchNorm under Non-IID skew)."""
    for g in (8, 4, 2, 1):
        if num_channels % g == 0:
            return nn.GroupNorm(g, num_channels)
    return nn.GroupNorm(1, num_channels)


class ResNetBasicBlock(nn.Module):
    """Standard two-conv residual block using GroupNorm for Decentralized FL stability."""
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = _group_norm(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = _group_norm(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                _group_norm(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        out = F.relu(out + self.shortcut(x))
        return out


class CIFARResNet(nn.Module):
    """
    CIFAR-adapted ResNet (3x3 stride-1 stem, no initial max-pool) with GroupNorm.
    Supports CIFAR ResNet-20 (channels=[16, 32, 64], blocks=[3, 3, 3])
    and CIFAR ResNet-18 (channels=[64, 128, 256, 512], blocks=[2, 2, 2, 2]).
    """
    def __init__(
        self,
        block_counts,
        stage_channels,
        num_classes: int = 10,
        in_channels: int = 3,
    ):
        super().__init__()
        self.in_planes = stage_channels[0]
        self.conv1 = nn.Conv2d(in_channels, stage_channels[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.norm1 = _group_norm(stage_channels[0])

        stages = []
        for idx, (num_blocks, out_ch) in enumerate(zip(block_counts, stage_channels)):
            stride = 1 if idx == 0 else 2
            stages.append(self._make_stage(out_ch, num_blocks, stride=stride))
        self.stages = nn.Sequential(*stages)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(stage_channels[-1], num_classes)

        # Kaiming initialization for deep residual networks
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.GroupNorm):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="linear")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def _make_stage(self, out_channels: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(ResNetBasicBlock(self.in_planes, out_channels, stride=s))
            self.in_planes = out_channels
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.norm1(self.conv1(x)))
        x = self.stages(x)
        x = self.avgpool(x)
        x = torch.flatten(x, start_dim=1)
        return self.fc(x)


def CIFARResNet20(num_classes: int = 10, in_channels: int = 3) -> CIFARResNet:
    """Lightweight 20-layer ResNet designed for 32x32 CIFAR-10 (~272K parameters)."""
    return CIFARResNet(block_counts=[3, 3, 3], stage_channels=[16, 32, 64],
                       num_classes=num_classes, in_channels=in_channels)


def CIFARResNet18(num_classes: int = 10, in_channels: int = 3) -> CIFARResNet:
    """18-layer ResNet (from scratch, GroupNorm) adapted for 32x32 CIFAR-10 (~11.17M parameters)."""
    return CIFARResNet(block_counts=[2, 2, 2, 2], stage_channels=[64, 128, 256, 512],
                       num_classes=num_classes, in_channels=in_channels)


def PretrainedCIFARResNet18(num_classes: int = 10, in_channels: int = 3) -> nn.Module:
    """
    ImageNet-pretrained ResNet-18 adapted for 32x32 CIFAR-10 images.
    Keeps all pretrained weights by setting conv1 stride=1 and removing initial maxpool,
    then replaces the classification head for `num_classes`.
    """
    from torchvision.models import resnet18, ResNet18_Weights

    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    if in_channels != 3:
        old_conv = model.conv1
        model.conv1 = nn.Conv2d(
            in_channels, old_conv.out_channels,
            kernel_size=old_conv.kernel_size, stride=(1, 1),
            padding=old_conv.padding, bias=False
        )
    else:
        model.conv1.stride = (1, 1)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_model(
    model_name: str = "cnn",
    num_classes: int = 10,
    in_channels: int = 1,
    image_size: int = 28,
) -> nn.Module:
    """Model factory supporting 'cnn', 'resnet'/'resnet18_pretrained', 'resnet20', and 'resnet18'."""
    name = model_name.lower()
    if name == "cnn":
        return TwoLayerCNN(num_classes=num_classes, in_channels=in_channels, image_size=image_size)
    elif name in ("resnet", "resnet18_pretrained"):
        return PretrainedCIFARResNet18(num_classes=num_classes, in_channels=in_channels)
    elif name == "resnet20":
        return CIFARResNet20(num_classes=num_classes, in_channels=in_channels)
    elif name == "resnet18":
        return CIFARResNet18(num_classes=num_classes, in_channels=in_channels)
    else:
        raise ValueError(
            f"Unsupported model '{model_name}'. Choose 'cnn', 'resnet', 'resnet18_pretrained', 'resnet20', or 'resnet18'."
        )
