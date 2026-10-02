from __future__ import annotations

import torch
from torch import nn
import timm


MODEL_ALIASES = {
    "resnet50": "resnet50",
    "convnext_tiny": "convnext_tiny",
    "swin_tiny": "swin_tiny_patch4_window7_224",
    "coatnet": "coatnet_0_rw_224.sw_in1k",
}


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.shared_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=(2, 3), keepdim=True)
        max_value = torch.amax(x, dim=(2, 3), keepdim=True)
        attention = self.shared_mlp(avg) + self.shared_mlp(max_value)
        return self.sigmoid(attention)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        max_value = torch.amax(x, dim=1, keepdim=True)
        attention = torch.cat([avg, max_value], dim=1)
        return self.sigmoid(self.conv(attention))


class CBAM(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.channel_attention = ChannelAttention(channels)
        self.spatial_attention = SpatialAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.channel_attention(x)
        x = x * self.spatial_attention(x)
        return x


class ResNet50CBAM(nn.Module):
    def __init__(self, num_classes: int, pretrained: bool = True, dropout: float = 0.2):
        super().__init__()
        self.backbone = timm.create_model(
            "resnet50",
            pretrained=pretrained,
            features_only=True,
            out_indices=(4,),
        )
        channels = self.backbone.feature_info.channels()[-1]
        self.cbam = CBAM(channels)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(channels, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)[-1]
        features = self.cbam(features)
        features = self.pool(features)
        return self.classifier(features)


def get_model(model_name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if model_name == "resnet50_cbam":
        return ResNet50CBAM(num_classes=num_classes, pretrained=pretrained)

    if model_name not in MODEL_ALIASES:
        valid = ", ".join(sorted([*MODEL_ALIASES, "resnet50_cbam"]))
        raise ValueError(f"Unknown model '{model_name}'. Valid values: {valid}")

    return timm.create_model(
        MODEL_ALIASES[model_name],
        pretrained=pretrained,
        num_classes=num_classes,
    )

