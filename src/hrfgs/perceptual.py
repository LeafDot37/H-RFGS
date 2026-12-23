"""Optional VGG-16 LPIPS v0.1 score with the benchmark's RGB convention.

PSNR and SSIM do not depend on this module. Loading the two public, hash-checked
parameter files is opt-in. No downloaded weights are redistributed.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

VGG = "https://download.pytorch.org/models/vgg16-397923af.pth"
LINEAR = (
    "https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/"
    "master/lpips/weights/v0.1/vgg.pth"
)
LINEAR_SHA = "a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868"


def _state(url, digest):
    path = Path(torch.hub.get_dir()) / "checkpoints" / url.rsplit("/", 1)[-1]
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            url, str(path), hash_prefix=digest, progress=True
        )
    checksum = hashlib.sha256()
    with path.open("rb") as fp:
        for part in iter(lambda: fp.read(2**20), b""):
            checksum.update(part)
    if not checksum.hexdigest().startswith(digest):
        raise ValueError(f"Unexpected weights at {path}")
    return torch.load(path, weights_only=True, map_location="cpu")


class VGGScore(nn.Module):
    """Return one distance per image. Historical RF-3DGS inputs are RGB in [0, 1]."""

    def __init__(self):
        super().__init__()
        weights = _state(
            VGG, "397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0"
        )
        linear = _state(LINEAR, LINEAR_SHA)
        blocks = []
        source = 3
        index = 0
        for k, (target, count) in enumerate(
            zip([64, 128, 256, 512, 512], [2, 2, 3, 3, 3])
        ):
            layers = []
            if k:
                layers.append(nn.MaxPool2d(2))
                index += 1
            for _ in range(count):
                conv = nn.Conv2d(source, target, 3, padding=1)
                conv.load_state_dict(
                    {
                        part: weights[f"features.{index}.{part}"]
                        for part in ("weight", "bias")
                    }
                )
                source = target
                layers.extend([conv, nn.ReLU()])
                index += 2
            blocks.append(nn.Sequential(*layers))
            self.register_buffer(f"gain_{k}", linear[f"lin{k}.model.1.weight"])
        self.blocks = nn.ModuleList(blocks)
        self.register_buffer(
            "offset", torch.tensor([-0.030, -0.088, -0.188])[None, :, None, None]
        )
        self.register_buffer(
            "scale", torch.tensor([0.458, 0.448, 0.450])[None, :, None, None]
        )
        self.requires_grad_(False)
        self.eval()

    def forward(self, left, right):
        def normal(x):
            return x / (torch.sqrt(torch.sum(x.square(), 1, keepdim=True)) + 1.0e-10)

        u = (left - self.offset) / self.scale
        v = (right - self.offset) / self.scale
        score = []
        for k, block in enumerate(self.blocks):
            u, v = block(u), block(v)
            delta = (normal(u) - normal(v)).square()
            score.append(F.conv2d(delta, getattr(self, f"gain_{k}")).mean((2, 3)))
        return torch.stack(score).sum(0)
