from __future__ import annotations

import torch
from torch import nn


def _load_resnet18(pretrained: bool):
    from torchvision.models import ResNet18_Weights, resnet18

    weights = ResNet18_Weights.DEFAULT if pretrained else None
    return resnet18(weights=weights)


class ResNet18Classifier(nn.Module):
    """CNN baseline using ResNet18 with a two-class classification head."""

    def __init__(self, num_classes: int, pretrained: bool = False) -> None:
        super().__init__()
        backbone = _load_resnet18(pretrained)
        backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
        self.network = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class CompactViT(nn.Module):
    """Compact ViT-Tiny/16 suitable for 224x224 face images."""

    def __init__(
        self,
        num_classes: int,
        image_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 3,
        mlp_ratio: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        grid_size = image_size // patch_size
        num_patches = grid_size * grid_size
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.position_embedding = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.dropout = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * mlp_ratio,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls_token = self.cls_token.expand(x.size(0), -1, -1)
        tokens = torch.cat((cls_token, tokens), dim=1)
        tokens = self.dropout(tokens + self.position_embedding[:, : tokens.size(1)])
        encoded = self.encoder(tokens)
        return self.head(self.norm(encoded[:, 0]))


class ResNetTransformerHybrid(nn.Module):
    """Hybrid model: ResNet18 local features followed by global self-attention."""

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = False,
        token_dim: int = 256,
        depth: int = 2,
        num_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        backbone = _load_resnet18(pretrained)
        self.cnn = nn.Sequential(*list(backbone.children())[:-2])
        self.projection = nn.Conv2d(512, token_dim, kernel_size=1)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, token_dim))
        self.position_embedding = nn.Parameter(torch.zeros(1, 50, token_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=num_heads,
            dim_feedforward=token_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(token_dim)
        self.head = nn.Linear(token_dim, num_classes)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.projection(self.cnn(x))
        tokens = features.flatten(2).transpose(1, 2)
        cls_token = self.cls_token.expand(x.size(0), -1, -1)
        tokens = torch.cat((cls_token, tokens), dim=1)
        if tokens.size(1) > self.position_embedding.size(1):
            raise ValueError("Hybrid position embedding is too short for the feature map")
        tokens = tokens + self.position_embedding[:, : tokens.size(1)]
        encoded = self.encoder(tokens)
        return self.head(self.norm(encoded[:, 0]))


def build_model(model_name: str, variant: str = "baseline", num_classes: int = 2, pretrained: bool = False) -> nn.Module:
    del variant  # Reserved for controlled architecture variants in later experiments.
    if model_name == "cnn":
        return ResNet18Classifier(num_classes=num_classes, pretrained=pretrained)
    if model_name == "vit":
        return CompactViT(num_classes=num_classes)
    if model_name == "hybrid":
        return ResNetTransformerHybrid(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Unknown model name: {model_name}")

