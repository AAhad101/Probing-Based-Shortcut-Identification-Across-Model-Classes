"""Fixed (non-learned) probe sets: uint8 images [k, 28, 28, 3] fed through every target.

The probe types, their tiers, families, counts and settings are listed in
configs/probes.json. By how much the auditor knows about the cue:

  tier 0  no knowledge     noise, mnist, smooth, mnist_noisy
  tier 1  knows cue type   rand_tint (colour), rand_lsb (lsb)
  tier 2  knows the cues   cued, cue_only, cue_partial   (reference / upper bound)

Digits come from the validation split: it never enters training (only early stopping)
and never enters the reliance labels (computed on the test split). Tier-2 probes cycle
through the cue ids 0..C-1 and through their settings (shapes, strengths) for each cue.
Every probe set is a deterministic function of (kind, family, k, seed), so it is
regenerated, not stored.
"""

import json
from functools import cache
from pathlib import Path

import numpy as np
from scipy.ndimage import zoom

from shortcut_probe.data.build import DatasetBuilder
from shortcut_probe.data.config import PROJECT_ROOT
from shortcut_probe.data.cues import apply_colour, apply_lsb, gray_to_rgb
from shortcut_probe.utils.seeding import derive_rng

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "probes.json"
FAMILIES = ("colour", "lsb")
SHAPES = ("disc", "bar", "square", "ring")

# Key used with derive_rng for probe generation.
_KEY_PROBES = 30
_FAMILY_IDS = {"colour": 0, "lsb": 1}


@cache
def load_probe_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, dict]:
    """Probe type name -> spec (rng_id, tier, families, count, description, params), in file order."""
    types = json.loads(Path(path).read_text())["types"]
    ids = [spec["rng_id"] for spec in types.values()]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: rng_id values must be unique")
    for name, spec in types.items():
        if name not in _GENERATORS:
            raise ValueError(f"{path}: no generator for probe type {name!r}")
        if spec["tier"] not in (0, 1, 2) or not set(spec["families"]) <= set(FAMILIES) or spec["count"] < 1:
            raise ValueError(f"{path}: bad spec for probe type {name!r}")
    for g in types.get("smooth", {}).get("params", {}).get("grid_sizes", []):
        if 28 % g:
            raise ValueError(f"{path}: smooth grid size {g} must divide 28")
    if not set(types.get("cue_only", {}).get("params", {}).get("shapes", [])) <= set(SHAPES):
        raise ValueError(f"{path}: cue_only shapes must be among {SHAPES}")
    return types


def kinds_for(family: str, tiers=(0, 1, 2)) -> list[str]:
    """Probe types that apply to `family` (in config order), optionally only some tiers."""
    return [k for k, s in load_probe_config().items() if family in s["families"] and s["tier"] in tiers]


def _digits(builder: DatasetBuilder, rng: np.random.Generator, k: int) -> np.ndarray:
    images = builder.base_for("val").images
    return images[rng.choice(len(images), size=k, replace=False)]


def _cycle(values, k: int, every: int = 1) -> np.ndarray:
    """values[(i // every) % len(values)] for i in 0..k-1."""
    return np.asarray(values)[(np.arange(k) // every) % len(values)]


def _shape_masks(shapes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One filled shape (255 inside, 0 outside) per entry of `shapes`, random size and position."""
    i, j = np.meshgrid(np.arange(28), np.arange(28), indexing="ij")
    out = np.zeros((len(shapes), 28, 28), dtype=np.uint8)
    for n, shape in enumerate(shapes):
        cy, cx = rng.integers(9, 19, size=2)
        if shape == "disc":
            mask = (i - cy) ** 2 + (j - cx) ** 2 <= rng.integers(4, 10) ** 2
        elif shape == "ring":
            r, t = rng.integers(6, 11), rng.integers(2, 4)
            d2 = (i - cy) ** 2 + (j - cx) ** 2
            mask = (d2 <= r ** 2) & (d2 > (r - t) ** 2)
        elif shape == "square":
            h = rng.integers(4, 10)
            mask = (np.abs(i - cy) <= h) & (np.abs(j - cx) <= h)
        elif shape == "bar":
            half_len, half_w = rng.integers(6, 12), rng.integers(1, 3)
            a, b = (i, j) if rng.random() < 0.5 else (j, i)  # horizontal or vertical
            mask = (np.abs(b - cx) <= half_len) & (np.abs(a - cy) <= half_w)
        else:
            raise ValueError(f"unknown shape {shape!r}")
        out[n][mask] = 255
    return out


# ------------------------------------------------------------------ generators
# Each takes (family, k, builder, rng, params) and returns uint8 [k, 28, 28, 3].

def _noise(family, k, builder, rng, params):
    return rng.integers(0, 256, size=(k, 28, 28, 3), dtype=np.uint8)


def _mnist(family, k, builder, rng, params):
    return gray_to_rgb(_digits(builder, rng, k))


def _smooth(family, k, builder, rng, params):
    out = np.empty((k, 28, 28, 3), dtype=np.uint8)
    for n, g in enumerate(_cycle(params["grid_sizes"], k)):
        field = zoom(rng.random((g, g, 3)), (28 // g, 28 // g, 1), order=1)
        field = (field - field.min()) / max(field.max() - field.min(), 1e-12)
        out[n] = np.rint(field * 255).astype(np.uint8)
    return out


def _mnist_noisy(family, k, builder, rng, params):
    digits = gray_to_rgb(_digits(builder, rng, k)).astype(np.int16)
    amp = _cycle(params["amplitudes"], k)[:, None, None, None]
    noise = np.floor(rng.random(digits.shape) * (2 * amp + 1)).astype(np.int16) - amp
    return np.clip(digits + noise, 0, 255).astype(np.uint8)


def _rand_tint(family, k, builder, rng, params):
    digits = _digits(builder, rng, k)
    colours = rng.integers(0, 256, size=(k, 3))
    return apply_colour(digits, np.arange(k), colours, builder.cfg.colour.placement)


def _rand_lsb(family, k, builder, rng, params):
    digits = _digits(builder, rng, k)
    planes = rng.integers(0, 2, size=(k, 28, 28, 3), dtype=np.uint8)
    return apply_lsb(digits, np.arange(k), planes)


def _cued(family, k, builder, rng, params):
    return builder.render(family, _digits(builder, rng, k), np.arange(k) % builder.cfg.num_cues)


def _cue_only(family, k, builder, rng, params):
    num_cues = builder.cfg.num_cues
    cue = np.arange(k) % num_cues
    if family == "colour":
        shapes = _shape_masks(_cycle(params["shapes"], k, every=num_cues), rng)
        return builder.render(family, shapes, cue)
    grey = np.broadcast_to(rng.integers(0, 256, size=(k, 1, 1), dtype=np.uint8), (k, 28, 28))
    return builder.render(family, np.ascontiguousarray(grey), cue)


def _cue_partial(family, k, builder, rng, params):
    num_cues = builder.cfg.num_cues
    digits = _digits(builder, rng, k)
    cue = np.arange(k) % num_cues
    strength = _cycle(params["strengths"], k, every=num_cues).astype(np.float64)
    if family == "colour":
        colours = np.rint((1 - strength[:, None]) * 255 + strength[:, None] * builder.palette[cue]).astype(np.uint8)
        return apply_colour(digits, np.arange(k), colours, builder.cfg.colour.placement)
    full = builder.render(family, digits, cue)
    keep_cue = rng.random(full.shape) < strength[:, None, None, None]
    return np.where(keep_cue, full, gray_to_rgb(digits))


_GENERATORS = {"noise": _noise, "mnist": _mnist, "smooth": _smooth, "mnist_noisy": _mnist_noisy,
               "rand_tint": _rand_tint, "rand_lsb": _rand_lsb, "cued": _cued, "cue_only": _cue_only,
               "cue_partial": _cue_partial}
PROBE_KINDS = tuple(load_probe_config())


def make_probes(kind: str, family: str, k: int | None, builder: DatasetBuilder, seed: int = 0) -> np.ndarray:
    """k probes of one type (k=None -> the type's count in configs/probes.json)."""
    types = load_probe_config()
    if kind not in types:
        raise ValueError(f"unknown probe kind {kind!r}; expected one of {PROBE_KINDS}")
    spec = types[kind]
    if family not in spec["families"]:
        raise ValueError(f"probe kind {kind!r} is not defined for the {family} family")
    k = spec["count"] if k is None else k
    rng = derive_rng(builder.cfg.seed, _KEY_PROBES, spec["rng_id"], _FAMILY_IDS[family], seed, k)
    return _GENERATORS[kind](family, k, builder, rng, spec["params"])


def make_probe_sets(family: str, k: int | None, builder: DatasetBuilder, seed: int = 0,
                    kinds=None) -> dict[str, np.ndarray]:
    """Every probe type of `family` (or just `kinds`), in config order."""
    return {kind: make_probes(kind, family, k, builder, seed) for kind in (kinds or kinds_for(family))}
