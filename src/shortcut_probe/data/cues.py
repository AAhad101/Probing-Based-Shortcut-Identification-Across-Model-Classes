"""Cue rendering: colour (coarse, visible) and LSB (sub-perceptual).

All functions take clean grayscale MNIST images (uint8 [N, 28, 28]) plus one cue
id per image and return RGB images (uint8 [N, 28, 28, 3]).
"""

import numpy as np

from shortcut_probe.utils.seeding import derive_rng

IMAGE_SHAPE = (28, 28, 3)

# Key used with derive_rng for the LSB patterns.
_KEY_LSB_PATTERNS = 2


def gray_to_rgb(images: np.ndarray) -> np.ndarray:
    return np.repeat(images[..., None], 3, axis=-1)


# ---------------------------------------------------------------- colour

def apply_colour(images: np.ndarray, cue: np.ndarray, palette: np.ndarray, placement: str) -> np.ndarray:
    """Tint each image with palette[cue].

    foreground: rgb = intensity/255 * colour, so the stroke takes the colour and
                anti-aliased edges keep their relative brightness.
    background: zero-valued (background) pixels are filled with the colour; the
                digit stays grayscale (SpuCoMNIST style).
    """
    palette = np.asarray(palette, dtype=np.uint16)
    colours = palette[cue][:, None, None, :]  # [N, 1, 1, 3]
    if placement == "foreground":
        out = (images[..., None].astype(np.uint16) * colours + 127) // 255
        return out.astype(np.uint8)
    if placement == "background":
        rgb = gray_to_rgb(images)
        return np.where((images == 0)[..., None], colours.astype(np.uint8), rgb)
    raise ValueError(f"unknown colour placement {placement!r}")


# ---------------------------------------------------------------- LSB

def _stripe_patterns(num_cues: int) -> np.ndarray:
    """Structured patterns: stripes of several orientations and periods."""
    i, j = np.meshgrid(np.arange(28), np.arange(28), indexing="ij")
    coords = {"h": i, "v": j, "d": i + j, "a": i - j + 27}
    specs = [(o, p) for p in (1, 2, 4) for o in ("h", "v", "d", "a")]
    if num_cues > len(specs):
        raise ValueError(f"stripe patterns support at most {len(specs)} cues")
    pats = [((coords[o] // p) % 2).astype(np.uint8) for o, p in specs[:num_cues]]
    return np.repeat(np.stack(pats)[..., None], 3, axis=-1)


def make_lsb_patterns(num_cues: int, kind: str, seed: int) -> np.ndarray:
    """One {0,1} bit-plane per cue: uint8 [num_cues, 28, 28, 3]."""
    if kind == "random":
        rng = derive_rng(seed, _KEY_LSB_PATTERNS)
        pats = rng.integers(0, 2, size=(num_cues, *IMAGE_SHAPE), dtype=np.uint8)
    elif kind == "stripes":
        pats = _stripe_patterns(num_cues)
    else:
        raise ValueError(f"unknown LSB pattern kind {kind!r}")
    flat = pats.reshape(num_cues, -1)
    if len(np.unique(flat, axis=0)) != num_cues:
        raise ValueError("LSB patterns are not all distinct")
    return pats


def apply_lsb(images: np.ndarray, cue: np.ndarray, patterns: np.ndarray) -> np.ndarray:
    """Overwrite the least significant bit of every RGB value with patterns[cue].

    Each value changes by at most 1/255, which is invisible to a person.
    """
    return (gray_to_rgb(images) & np.uint8(0xFE)) | patterns[cue]


def min_pairwise_distance(points: np.ndarray) -> float:
    """Smallest Euclidean distance between rows (palette / pattern sanity check)."""
    p = points.reshape(len(points), -1).astype(np.float64)
    d = np.sqrt(((p[:, None] - p[None]) ** 2).sum(-1))
    return float(d[~np.eye(len(p), dtype=bool)].min())
