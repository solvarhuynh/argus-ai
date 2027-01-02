"""U-Net baselines and the shared BCE plus per-defect-image Dice loss."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, backbone: str, *, pretrained: bool = True) -> None:
        super().__init__()
        if backbone == "B1":
            channels = (8, 16, 32, 64, 128)
            self.encoder = nn.ModuleList(
                [conv_block(3, channels[0])]
                + [nn.Sequential(nn.MaxPool2d(2), conv_block(a, b)) for a, b in zip(channels[:-1], channels[1:], strict=True)]
            )
        elif backbone == "B2":
            weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            resnet = resnet18(weights=weights)
            channels = (64, 64, 128, 256, 512)
            self.encoder = nn.ModuleList([
                nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu),
                nn.Sequential(resnet.maxpool, resnet.layer1),
                resnet.layer2,
                resnet.layer3,
                resnet.layer4,
            ])
        else:
            raise ValueError(f"unknown U-Net baseline: {backbone}")

        widths = (64, 32, 16, 8)
        inputs = (channels[-1], *widths[:-1])
        self.decoder = nn.ModuleList(
            conv_block(up + skip, width) for up, skip, width in zip(inputs, channels[-2::-1], widths, strict=True)
        )
        self.output = nn.Conv2d(widths[-1], 1, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = image
        features = []
        for stage in self.encoder:
            x = stage(x)
            features.append(x)
        for stage, skip in zip(self.decoder, features[-2::-1], strict=True):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = stage(torch.cat((x, skip), dim=1))
        logits = self.output(x)
        return F.interpolate(logits, size=image.shape[-2:], mode="bilinear", align_corners=False)


def loss_parts(logits: torch.Tensor, masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return one BCE per image and one Dice loss per image with a defect."""
    bce = F.binary_cross_entropy_with_logits(logits, masks, reduction="none").flatten(1).mean(dim=1)
    masks = masks.flatten(1).float()
    defective = masks.any(dim=1)
    masks = masks[defective]
    prob = logits.flatten(1)[defective].float().sigmoid()
    dice = 1 - 2 * (prob * masks).sum(dim=1) / (prob.sum(dim=1) + masks.sum(dim=1))
    return bce, dice


def a9_loss(logits: torch.Tensor, masks: torch.Tensor, loss: str) -> torch.Tensor:
    if loss == "dice":
        probability = logits.float().sigmoid()
        return 1 - (2 * (probability * masks).sum() + 1) / (probability.sum() + masks.sum() + 1)
    if loss == "weighted_bce":
        return F.binary_cross_entropy_with_logits(logits, masks, pos_weight=logits.new_tensor(19.0))
    if loss == "bce_dice":
        bce, dice = loss_parts(logits, masks)
        return 0.5 * (bce.mean() + dice.sum() / max(1, dice.numel()))
    raise ValueError(f"unknown segmentation loss: {loss}")
