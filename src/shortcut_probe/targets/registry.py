"""Target kinds by name, and per-seed hyperparameter sampling."""

from shortcut_probe.data.build import FAMILIES
from shortcut_probe.targets.classical import LRTarget, SVMTarget
from shortcut_probe.targets.cnn import CNNTarget
from shortcut_probe.targets.interface import Target
from shortcut_probe.targets.mlp import MLPTarget
from shortcut_probe.targets.resnet_linear import ResNetLinearTarget
from shortcut_probe.utils.seeding import derive_rng

TARGETS: dict[str, type[Target]] = {
    "cnn": CNNTarget,
    "mlp": MLPTarget,
    "resnet_linear": ResNetLinearTarget,
    "lr": LRTarget,
    "svm": SVMTarget,
}
_KIND_IDS = {k: i for i, k in enumerate(TARGETS)}
_FAMILY_IDS = {f: i for i, f in enumerate(FAMILIES)}

# Key used with derive_rng for hyperparameter sampling.
_KEY_HPARAMS = 20


def sample_hparams(kind: str, family: str, seed: int, base_seed: int = 0) -> dict:
    """Hyperparameters for zoo seed `seed`. They depend on (kind, family, seed) only, so
    models with the same seed share an architecture across mappings and rho values."""
    if kind not in TARGETS:
        raise ValueError(f"unknown target kind {kind!r}; expected one of {tuple(TARGETS)}")
    if family not in _FAMILY_IDS:
        raise ValueError(f"unknown family {family!r}; expected one of {FAMILIES}")
    rng = derive_rng(base_seed, _KEY_HPARAMS, _KIND_IDS[kind], _FAMILY_IDS[family], seed)
    return TARGETS[kind].sample_hparams(family, rng)


def make_target(kind: str, family: str, seed: int, num_classes: int = 5, hparams: dict | None = None,
                overrides: dict | None = None, base_seed: int = 0, **kwargs) -> Target:
    """Build an untrained target. `hparams` replaces sampling; `overrides` patches sampled values.
    kwargs (device, feature_store) go to the constructor."""
    hp = dict(hparams) if hparams is not None else sample_hparams(kind, family, seed, base_seed)
    hp.update(overrides or {})
    return TARGETS[kind](family, num_classes, hp, seed, **kwargs)
