# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Light Condition Encoder (LCE) for low-light detection, adapted from Salience-DETR.

The LCE predicts an illumination map L in [0, 1] from the input image and FiLM-modulates selected layer outputs by the
darkness D = 1 - L. It is attached with hooks, so pretrained YOLO weights keep their parameter names and load as usual.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class LightConditionEncoder(nn.Module):
    """Predict an illumination map L in [0, 1] from the (average-pooled) input image.

    Attributes:
        downsample (int): Average-pooling factor of the input image.
        gain (float): Weight of the darkness loss.
        illumination (torch.Tensor | None): Map of the latest model forward, read by the modulated layers and losses.
        encoder (nn.Sequential): Convolutional encoder ending in a sigmoid.
    """

    def __init__(self, c1: int = 3, hidden: int = 32, downsample: int = 4, gain: float = 1.0):
        """Initialize the LCE.

        Args:
            c1 (int): Input image channels.
            hidden (int): Hidden channels.
            downsample (int): Average-pooling factor of the input image.
            gain (float): Weight of the darkness loss.
        """
        super().__init__()
        self.downsample = downsample
        self.gain = gain
        self.illumination = None
        self.encoder = nn.Sequential(
            nn.Conv2d(c1, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, 1, 1),
            nn.Sigmoid(),
        )
        for m in self.encoder:
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, a=1.0)
                nn.init.zeros_(m.bias)

    def __getstate__(self):
        """Drop the cached map, which may hold an autograd graph, when copying or pickling."""
        state = self.__dict__.copy()
        state["illumination"] = None
        return state

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """Return the illumination map (B, 1, H / downsample, W / downsample) of an image batch in [0, 1]."""
        return self.encoder(F.avg_pool2d(img, self.downsample) if self.downsample > 1 else img)

    def loss(self, img: torch.Tensor) -> torch.Tensor:
        """Weighted L1 loss between the cached illumination map and the Rec.601 luminance of the image batch."""
        luminance = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]
        target = F.adaptive_avg_pool2d(luminance, self.illumination.shape[-2:])
        return F.l1_loss(self.illumination.float(), target.float()) * self.gain


# Fusion mode of the low-light and enhanced illumination maps -> channels of the KD-Diffusion light condition
LIGHT_CONDITIONS = {"residual": 1, "diff": 1, "add": 1, "concat": 2, "both": 3}


def fuse_light_conditions(l_low: torch.Tensor, l_enh: torch.Tensor, mode: str = "residual") -> torch.Tensor:
    """Fuse the illumination maps of a low-light image and its enhanced version into a light condition.

    Args:
        l_low (torch.Tensor): Illumination map (B, 1, H, W) of the low-light input.
        l_enh (torch.Tensor): Illumination map (B, 1, H, W) of the enhanced image.
        mode (str): 'residual' (illumination gained, max(l_enh - l_low, 0)), 'diff' (|l_enh - l_low|), 'add'
            (l_low + l_enh), 'concat' ([l_low, l_enh]) or 'both' ([l_low, l_enh, residual]).

    Returns:
        (torch.Tensor): Light condition (B, LIGHT_CONDITIONS[mode], H, W).
    """
    residual = (l_enh - l_low).clamp(min=0)
    if mode == "residual":
        return residual
    if mode == "diff":
        return (l_enh - l_low).abs()
    if mode == "add":
        return l_low + l_enh
    if mode == "concat":
        return torch.cat([l_low, l_enh], 1)
    return torch.cat([l_low, l_enh, residual], 1)  # both


class LightModulation(nn.Module):
    """FiLM conditioning of a feature map on darkness D = 1 - L: x * (1 + gamma) + beta, identity at init."""

    def __init__(self, c: int, c_: int = 16):
        """Initialize with the feature channels and hidden channels."""
        super().__init__()
        self.film = nn.Sequential(nn.Conv2d(1, c_, 3, padding=1), nn.GELU(), nn.Conv2d(c_, 2 * c, 1))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

    def forward(self, x: torch.Tensor, illumination: torch.Tensor) -> torch.Tensor:
        """Modulate x (B, C, H, W) by the darkness of an illumination map pooled to its grid."""
        gamma, beta = self.film(1 - F.adaptive_avg_pool2d(illumination, x.shape[-2:]).to(x.dtype)).chunk(2, 1)
        return x * (1 + gamma) + beta


class LCEHook:
    """Picklable LCE hook for YOLO layers.

    As a forward pre-hook on layer 0 it caches the illumination map of the input image, and as a forward hook on a
    modulated layer it FiLM-modulates the layer output with that layer's `lce_film` module.
    """

    def __init__(self, lce: LightConditionEncoder):
        """Initialize with the shared LCE."""
        self.lce = lce

    def __call__(self, module: nn.Module, inputs: tuple, output: torch.Tensor | None = None) -> torch.Tensor | None:
        """Cache the illumination map (pre-hook) or return the modulated layer output (forward hook)."""
        if output is None:
            self.lce.illumination = self.lce(inputs[0])
            return None
        return module.lce_film(output, self.lce.illumination)


def attach_lce(
    model: nn.Module,
    layers: list[int],
    ch: int = 3,
    hidden: int = 32,
    film_hidden: int = 16,
    downsample: int = 4,
    gain: float = 1.0,
) -> None:
    """Attach an LCE to a YOLO model: `model.model[0].lce` predicts L, `model.model[i].lce_film` modulates layer i.

    Args:
        model (nn.Module): YOLO model whose `model` attribute is the layer sequence.
        layers (list[int]): Indices of the layers whose outputs are modulated; layer 0 is not allowed.
        ch (int): Input image channels.
        hidden (int): LCE hidden channels.
        film_hidden (int): FiLM hidden channels.
        downsample (int): Average-pooling factor of the image fed to the LCE.
        gain (float): Weight of the darkness loss.
    """
    if 0 in layers:
        raise ValueError("LCE layers cannot include layer 0, which computes the illumination map")
    channels = {}
    handles = [
        model.model[i].register_forward_hook(lambda m, x, y, i=i: channels.update({i: y.shape[1]})) for i in layers
    ]
    training = model.training
    model.eval()
    with torch.no_grad():
        model._predict_once(torch.zeros(1, ch, 64, 64))
    model.train(training)
    for h in handles:
        h.remove()

    lce = LightConditionEncoder(ch, hidden, downsample, gain)
    model.model[0].lce = lce
    model.model[0].register_forward_pre_hook(LCEHook(lce))
    for i in layers:
        model.model[i].lce_film = LightModulation(channels[i], film_hidden)
        model.model[i].register_forward_hook(LCEHook(lce))
