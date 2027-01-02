"""Check that B1 memorizes a fixed set of fit-only training samples."""

from __future__ import annotations

import torch
from PIL import Image, ImageDraw

from .segmentation_model import UNet, loss_parts
from .segmentation_run import original_mask
from .transforms import IMAGENET_MEAN, IMAGENET_STD


def overfit(fit, output, *, seed: int) -> dict:
    positive = [(int(original_mask(fit, i).sum()), i) for i, record in enumerate(fit.records) if record.label]
    indices = [i for _, i in sorted(positive, reverse=True)[:4]]
    indices += [i for i, record in enumerate(fit.records) if not record.label][:2]
    examples = [fit[i] for i in indices]
    images, masks = (torch.stack(values) for values in zip(*examples, strict=True))

    torch.manual_seed(seed)
    model = UNet("B1")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)

    def snapshot():
        model.eval()
        with torch.inference_mode():
            predicted = model(images) >= 0
        hits = (predicted & masks.bool()).flatten(1).sum(dim=1)
        sizes = (predicted.float() + masks).flatten(1).sum(dim=1)
        return predicted, (2 * hits[:4] / sizes[:4]).tolist()

    before, dice_before = snapshot()
    losses = []
    for step in range(200):
        model.train()
        bce, dice = loss_parts(model(images), masks)
        loss = 0.5 * (bce.mean() + dice.mean())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if (step + 1) % 10 == 0:
            after, dice_after = snapshot()
            if min(dice_after) >= 0.90:
                break
    output.mkdir(parents=True, exist_ok=True)
    height, width = fit.canvas
    gallery = Image.new("RGB", (len(indices) * width, 2 * (height + 24)))
    draw = ImageDraw.Draw(gallery)
    mean = torch.tensor(IMAGENET_MEAN)[:, None, None]
    std = torch.tensor(IMAGENET_STD)[:, None, None]
    for row, (tag, predictions) in enumerate((("before", before), ("after", after))):
        for col, index in enumerate(indices):
            rgb = ((images[col] * std + mean).clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy().copy()
            rgb[masks[col, 0].bool().numpy(), 0] = 255
            rgb[predictions[col, 0].numpy(), 1] = 255
            y = row * (height + 24)
            gallery.paste(Image.fromarray(rgb), (col * width, y + 24))
            draw.text((col * width + 4, y + 4), f"{fit.ids[index]} {tag} | GT red, pred green", fill="white")
    gallery.save(output / "overfit.png")
    return {
        "subset": "fit", "seed": seed, "ids": [fit.ids[i] for i in indices],
        "dice_before": dice_before, "dice_after": dice_after, "loss": losses,
        "good_image_alarms": int(after[4:].flatten(1).any(dim=1).sum()),
        "targets_met": min(dice_after) >= 0.90 and losses[-1] < losses[0],
    }
