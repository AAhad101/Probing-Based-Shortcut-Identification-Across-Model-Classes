"""Fill the FeatureStore for every fixed feature extractor a list of specs will use.

ResNet and HOG features depend only on (family, image, cue), so they are computed
once here -- for every base image of the train/val/test splits under every cue --
before parallel workers start. Workers then only read the cache.
"""

from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from shortcut_probe.data.build import DatasetBuilder, SplitData
from shortcut_probe.targets import FeatureStore, make_target
from shortcut_probe.zoo.spec import ModelSpec

# test_a stands for the shared MNIST test images (source "test").
_FILL_SPLITS = ("train", "val", "test_a")


def feature_needs(specs: Iterable[ModelSpec], num_classes: int, device=None) -> dict:
    """{(name, family): extract_fn} for every cached feature set the specs use."""
    needs: dict[tuple[str, str], Callable[[np.ndarray], np.ndarray]] = {}
    for spec in specs:
        if spec.kind == "resnet_linear":
            t = make_target(spec.kind, spec.family, spec.seed, num_classes=num_classes,
                            overrides=spec.overrides, device=device)
            needs.setdefault((t.feature_name(), spec.family), t.extractor)
        elif spec.kind in ("lr", "svm"):
            t = make_target(spec.kind, spec.family, spec.seed, num_classes=num_classes, overrides=spec.overrides)
            if t.hparams["features"] == "hog_colour":
                needs.setdefault((t.feature_name(), spec.family), t.extract)
    return needs


def _all_cue_split(builder: DatasetBuilder, family: str, split: str, cue_id: int) -> SplitData:
    """Every base image of `split` rendered with the same cue (labels/mapping unused)."""
    base = builder.base_for(split)
    cue = np.full(len(base.labels), cue_id, dtype=np.int64)
    return SplitData(x=builder.render(family, base.images, cue), y=base.labels, cue=cue, digit=base.digits,
                     base_idx=base.base_idx, source=base.source, family=family, mapping_id=0, rho=0.0,
                     seed=0, split=split, mapping=builder.mappings[0])


def precompute_features(specs: Iterable[ModelSpec], root: str | Path, builder: DatasetBuilder | None = None,
                        device=None, verbose: bool = True) -> list[tuple[str, str]]:
    """Compute and save all needed feature tables under `root`; returns the (name, family) pairs."""
    builder = builder or DatasetBuilder()
    needs = feature_needs(list(specs), builder.cfg.num_classes, device)
    for (name, family), extract in sorted(needs.items(), key=lambda kv: kv[0]):
        store = FeatureStore(root, autosave=False)
        for split in _FILL_SPLITS:
            for c in range(builder.cfg.num_cues):
                store.get(name, extract, _all_cue_split(builder, family, split, c))
            if verbose:
                print(f"  features {name} / {family} / {split}: done", flush=True)
        store.flush()
    return sorted(needs)
