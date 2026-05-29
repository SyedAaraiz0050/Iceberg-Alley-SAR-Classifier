"""
Models for SAR iceberg/ship classification.

IcebergCNN        — compact from-scratch baseline (3 conv blocks)
IcebergEfficientNet — EfficientNet-B0 pretrained backbone + optional
                      incidence-angle scalar feature concatenated before
                      the final linear layer.
"""

import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


# ---------------------------------------------------------------------------
# Baseline CNN
# ---------------------------------------------------------------------------

def _conv_block(in_ch: int, out_ch: int, dropout: float = 0.25) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Dropout2d(dropout),
    )


class IcebergCNN(nn.Module):
    """
    Compact from-scratch CNN.
    Spatial flow: 75 -> 37 -> 18 -> 9, then flatten + FC.
    """

    def __init__(self, dropout_fc: float = 0.5):
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(3,   32, dropout=0.25),
            _conv_block(32,  64, dropout=0.25),
            _conv_block(64, 128, dropout=0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 9 * 9, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_fc),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor, inc_angle: torch.Tensor | None = None) -> torch.Tensor:
        return self.classifier(self.features(x)).squeeze(1)


class ImprovedIcebergCNN(nn.Module):
    """
    Small custom CNN for the primary v1 experiment.

    The image branch uses global average pooling rather than a large flattening
    layer, which keeps capacity reasonable for a 1,604-example dataset.  When
    mode="image_plus_angle", a tiny MLP consumes a train-normalized incidence
    angle and concatenates it with image features.
    """

    def __init__(self, mode: str = "image_only", dropout: float = 0.35):
        super().__init__()
        if mode not in {"image_only", "image_plus_angle"}:
            raise ValueError("mode must be 'image_only' or 'image_plus_angle'")
        self.mode = mode

        self.features = nn.Sequential(
            _conv_block(3, 32, dropout=0.10),
            _conv_block(32, 64, dropout=0.15),
            _conv_block(64, 128, dropout=0.20),
            nn.Conv2d(128, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )

        angle_dim = 0
        if mode == "image_plus_angle":
            angle_dim = 16
            self.angle_branch = nn.Sequential(
                nn.Linear(1, 16),
                nn.SiLU(),
                nn.Dropout(dropout / 2),
                nn.Linear(16, angle_dim),
                nn.SiLU(),
            )
        else:
            self.angle_branch = None

        self.classifier = nn.Sequential(
            nn.Linear(192 + angle_dim, 128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor, inc_angle: torch.Tensor | None = None) -> torch.Tensor:
        feats = self.features(x).flatten(1)
        if self.mode == "image_plus_angle":
            if inc_angle is None:
                raise ValueError("inc_angle is required for image_plus_angle mode")
            angle_feats = self.angle_branch(inc_angle.view(-1, 1))
            feats = torch.cat([feats, angle_feats], dim=1)
        return self.classifier(feats).squeeze(1)


# ---------------------------------------------------------------------------
# EfficientNet-B0 transfer-learning model
# ---------------------------------------------------------------------------

class IcebergEfficientNet(nn.Module):
    """
    EfficientNet-B0 backbone (pretrained on ImageNet) with a custom head.

    Optional incidence-angle branch: if use_inc_angle=True, the scalar
    inc_angle value is concatenated to the 1280-d backbone features before
    the final linear layer.  This lets the model learn to correct for
    viewing-angle effects that systematically change radar brightness.

    Input  : (B, 3, 75, 75) image + optionally (B,) inc_angle
    Output : (B,) raw logits
    """

    def __init__(self, use_inc_angle: bool = True, dropout: float = 0.3):
        super().__init__()

        backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)

        # Reuse the full feature extractor and adaptive pooling.
        # EfficientNet-B0 outputs 1280 channels after avgpool regardless of
        # input spatial size — AdaptiveAvgPool2d(1,1) handles any size.
        self.features = backbone.features
        self.avgpool  = backbone.avgpool

        self.use_inc_angle = use_inc_angle
        in_features = 1280 + (1 if use_inc_angle else 0)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 256),
            nn.SiLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(256, 1),
        )

    def freeze_backbone(self):
        """Freeze backbone weights — train head only."""
        for p in self.features.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self):
        """Unfreeze all weights for end-to-end fine-tuning."""
        for p in self.features.parameters():
            p.requires_grad = True

    def forward(self, x: torch.Tensor, inc_angle: torch.Tensor | None = None) -> torch.Tensor:
        feats = self.features(x)
        feats = self.avgpool(feats)
        feats = torch.flatten(feats, 1)   # (B, 1280)

        if self.use_inc_angle and inc_angle is not None:
            feats = torch.cat([feats, inc_angle.unsqueeze(1)], dim=1)

        return self.classifier(feats).squeeze(1)


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
