"""CelebA zoo configuration (configs/celeba.yaml)."""

from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

from shortcut_probe.data.config import PROJECT_ROOT

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "celeba.yaml"


def _path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


@dataclass(frozen=True)
class CelebAConfig:
    data_dir: Path
    out_dir: Path
    results_dir: Path
    target: str
    attributes: tuple[str, ...]
    seed: int = 0
    n_train: int = 6000
    n_val: int = 1000
    probe_pool: int = 2000
    image_size: int = 224
    rho_grid: tuple[float, ...] = (0.7, 0.9, 0.95, 0.98, 0.99)
    extra_rhos: tuple[float, ...] = (1.0,)
    pilot_rhos: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0)
    pilot_seeds: tuple[int, ...] = (100, 101, 102)
    dev_seeds: tuple[int, ...] = tuple(range(16))
    test_seeds: tuple[int, ...] = (16, 17, 18, 19)
    backbones: tuple[str, ...] = ("resnet50", "vit_b16", "clip_b32")
    heads: tuple[str, ...] = ("lr", "svm", "mlp")
    ft_kinds: tuple[str, ...] = ("resnet50_ft",)
    ft_seeds: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19)
    ood_backbones: tuple[str, ...] = ("convnext_t",)   # out-of-zoo test: backbones the detector never sees
    ood_seeds: tuple[int, ...] = (16, 17, 18, 19)
    probe_k: int = 64
    probe_groups: dict = field(default_factory=lambda: {"tier0": ["noise", "smooth", "faces", "faces_noisy"],
                                                         "tier1": ["faces_attr"], "tier2": ["faces_conflict"]})

    def __post_init__(self):
        if self.target in self.attributes:
            raise ValueError("the target cannot also be a candidate shortcut attribute")
        if set(self.dev_seeds) & set(self.test_seeds):
            raise ValueError("dev and test seeds overlap")
        if set(self.pilot_seeds) & (set(self.dev_seeds) | set(self.test_seeds)):
            raise ValueError("pilot seeds must not be zoo seeds")
        if set(self.ood_backbones) & set(self.backbones):
            raise ValueError("ood_backbones must not be zoo backbones")
        if self.n_train % 2 or self.n_val % 2:
            raise ValueError("n_train and n_val must be even (half per class)")

    @property
    def num_mappings(self) -> int:
        return 2 * len(self.attributes)

    @property
    def zoo_rhos(self) -> tuple[float, ...]:
        return tuple(self.rho_grid) + tuple(self.extra_rhos)

    @property
    def zoo_seeds(self) -> tuple[int, ...]:
        return tuple(self.dev_seeds) + tuple(self.test_seeds)

    @property
    def probe_kinds(self) -> list[str]:
        """Every probe type in group order, without duplicates."""
        out: list[str] = []
        for kinds in self.probe_groups.values():
            out += [k for k in kinds if k not in out]
        return out

    def with_(self, **kw) -> "CelebAConfig":
        return replace(self, **kw)


def load_config(path: str | Path | None = None) -> CelebAConfig:
    raw = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text())
    ft = raw.get("finetune", {})
    probes = raw.get("probes", {})
    kw = dict(
        data_dir=_path(raw["data_dir"]), out_dir=_path(raw["out_dir"]), results_dir=_path(raw["results_dir"]),
        target=raw["target"], attributes=tuple(raw["attributes"]),
    )
    for key in ("seed", "n_train", "n_val", "probe_pool", "image_size"):
        if key in raw:
            kw[key] = int(raw[key])
    for key in ("rho_grid", "extra_rhos", "pilot_rhos"):
        if key in raw:
            kw[key] = tuple(float(r) for r in raw[key])
    for key in ("pilot_seeds", "dev_seeds", "test_seeds", "ood_seeds"):
        if key in raw:
            kw[key] = tuple(int(s) for s in raw[key])
    for key in ("backbones", "heads", "ood_backbones"):
        if key in raw:
            kw[key] = tuple(raw[key])
    if "kinds" in ft:
        kw["ft_kinds"] = tuple(ft["kinds"])
    if "seeds" in ft:
        kw["ft_seeds"] = tuple(int(s) for s in ft["seeds"])
    if "k" in probes:
        kw["probe_k"] = int(probes["k"])
    if "groups" in probes:
        kw["probe_groups"] = {g: list(v) for g, v in probes["groups"].items()}
    return CelebAConfig(**kw)
