"""ModelSpec: everything needed to (re)build and train one zoo / pilot model."""

from dataclasses import asdict, dataclass, field

GPU_KINDS = frozenset({"cnn", "mlp", "resnet_linear"})


@dataclass(frozen=True)
class ModelSpec:
    """One model. Data are regenerated from (family, mapping_id, rho, seed); the target's
    hyperparameters from (kind, family, seed) plus `overrides`.

    cue_only: train/evaluate on cue-only splits (pilot Stage 1); rho is ignored.
    tag: short name for a design variant; required when `overrides` is non-empty so
         that variants get distinct ids.
    """

    family: str
    kind: str
    mapping_id: int
    rho: float
    seed: int
    cue_only: bool = False
    overrides: dict = field(default_factory=dict)
    tag: str = ""

    def __post_init__(self):
        if self.overrides and not self.tag:
            raise ValueError(f"spec with overrides {self.overrides} needs a tag")
        if self.tag and not self.tag.replace("-", "").isalnum():
            raise ValueError(f"tag must be alphanumeric (dashes allowed), got {self.tag!r}")

    @property
    def id(self) -> str:
        data = "cueonly" if self.cue_only else f"r{self.rho:g}"
        name = f"{self.family}_{self.kind}_m{self.mapping_id}_{data}_s{self.seed}"
        return f"{name}_{self.tag}" if self.tag else name

    @property
    def uses_gpu(self) -> bool:
        return self.kind in GPU_KINDS

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelSpec":
        return cls(**d)
