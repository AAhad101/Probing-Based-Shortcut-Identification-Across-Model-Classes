"""Pretrained image backbones that map uint8 images to a feature vector.

  resnet50  torchvision ResNet-50, ImageNet-1k (IMAGENET1K_V2), 2048-d pooled features
  vit_b16   torchvision ViT-B/16, ImageNet-1k (IMAGENET1K_V1), 768-d class token
  clip_b32  OpenAI CLIP ViT-B/32 image encoder (open_clip), 512-d image embedding
  convnext_t torchvision ConvNeXt-Tiny, ImageNet-1k (IMAGENET1K_V1), 768-d pooled features; held out of
            the main zoo: only the out-of-zoo test part (zoo part "ood") uses it
  tiny      random 2-layer CNN, 32-d (tests only; no download); tiny2 = same with other weights

Each Backbone takes uint8 [B, H, W, 3] (or float in [0, 255]) and normalises internally with its
own mean/std. Weights come from TORCH_HOME (torchvision) and HF_HOME/open_clip (open_clip's own
default, ~/.cache/clip, is never used); download them once
on a machine with internet (slurm/celeba/setup_celeba.sh). open_clip is imported only for clip_b32.
"""

import os
from pathlib import Path

import torch
from torch import nn

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
BACKBONES = ("resnet50", "vit_b16", "clip_b32", "convnext_t", "tiny", "tiny2")


class Backbone(nn.Module):
    def __init__(self, name: str, trunk: nn.Module, dim: int, mean, std, blocks: list[nn.Module] | None = None):
        super().__init__()
        self.name, self.trunk, self.dim = name, trunk, dim
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        self.blocks = blocks or []  # ordered trunk stages, for partial fine-tuning (last ones = top)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.uint8:
            x = x.float()
        if x.shape[-1] == 3:  # NHWC -> NCHW
            x = x.permute(0, 3, 1, 2)
        x = (x / 255.0 - self.mean) / self.std
        return self.trunk(x).float()


def _resnet50(pretrained: bool) -> Backbone:
    from torchvision.models import ResNet50_Weights, resnet50
    m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    m.fc = nn.Identity()
    blocks = [nn.Sequential(m.conv1, m.bn1), m.layer1, m.layer2, m.layer3, m.layer4]
    return Backbone("resnet50", m, 2048, IMAGENET_MEAN, IMAGENET_STD, blocks)


def _vit_b16(pretrained: bool) -> Backbone:
    from torchvision.models import ViT_B_16_Weights, vit_b_16
    m = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
    m.heads = nn.Identity()
    blocks = [m.conv_proj, *m.encoder.layers, m.encoder.ln]
    return Backbone("vit_b16", m, 768, IMAGENET_MEAN, IMAGENET_STD, blocks)


def _convnext_t(pretrained: bool) -> Backbone:
    from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
    m = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
    m.classifier[2] = nn.Identity()  # keep LayerNorm2d + Flatten: 768-d
    blocks = list(m.features)
    return Backbone("convnext_t", m, 768, IMAGENET_MEAN, IMAGENET_STD, blocks)


class _ClipVisual(nn.Module):
    def __init__(self, visual: nn.Module):
        super().__init__()
        self.visual = visual

    def forward(self, x):
        return self.visual(x)


def _clip_b32(pretrained: bool) -> Backbone:
    try:
        import open_clip
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("clip_b32 needs open_clip_torch (bash slurm/celeba/setup_celeba.sh installs it)") from e
    cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "open_clip"
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai" if pretrained else None,
                                                        cache_dir=str(cache))
    visual = model.visual
    blocks = list(getattr(getattr(visual, "transformer", None), "resblocks", []))
    return Backbone("clip_b32", _ClipVisual(visual), 512, CLIP_MEAN, CLIP_STD, blocks)


def _tiny(pretrained: bool, seed: int = 0, name: str = "tiny") -> Backbone:
    torch.manual_seed(seed)
    a = nn.Sequential(nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU())
    b = nn.Sequential(nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU())
    trunk = nn.Sequential(a, b, nn.AdaptiveAvgPool2d(1), nn.Flatten())
    return Backbone(name, trunk, 32, IMAGENET_MEAN, IMAGENET_STD, [a, b])


def build_backbone(name: str, pretrained: bool = True) -> Backbone:
    builders = {"resnet50": _resnet50, "vit_b16": _vit_b16, "clip_b32": _clip_b32, "convnext_t": _convnext_t,
                "tiny": _tiny, "tiny2": lambda p: _tiny(p, seed=1, name="tiny2")}
    if name not in builders:
        raise ValueError(f"unknown backbone {name!r}; expected one of {BACKBONES}")
    return builders[name](pretrained).eval()
