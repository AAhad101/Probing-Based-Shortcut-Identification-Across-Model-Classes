"""CelebA learned probes on the synthetic CelebA of test_celeba (tiny backbone, CPU)."""

import numpy as np
import pytest
import torch

from shortcut_probe.celeba.backbones import build_backbone
from shortcut_probe.celeba.features import feature_path, load_features
from shortcut_probe.celeba.learned import (CelebALearnConfig, FaceGenerator, TorchHead, learn_celeba_probes,
                                           load_zoo, make_face_source)
from shortcut_probe.celeba.probes import load_probes, probes_path
from shortcut_probe.celeba.zoo import Context, part_root, reload_head, run_heads, zoo_specs
from tests.test_celeba import _build_pipeline, celeba  # noqa: F401  (fixture)


@pytest.mark.parametrize("size", [16, 224])
def test_face_generator_shape(size):
    g = FaceGenerator(3, size)
    x = g()
    assert x.shape == (3, 3, size, size) and 0 <= float(x.min()) <= float(x.max()) <= 1


@pytest.mark.parametrize("inner", ["direct", "generator"])
def test_anchored_faces_stay_within_eps(inner):
    base = np.random.default_rng(0).integers(0, 256, size=(4, 16, 16, 3), dtype=np.uint8)
    src = make_face_source(f"anchored_{inner}", 4, 16, base, eps=8)
    with torch.no_grad():
        for p in src.parameters():
            p.add_(torch.randn_like(p) * 5)
        x = src().permute(0, 2, 3, 1).numpy() * 255
    assert np.abs(x - base).max() <= 8 + 1e-3


@pytest.fixture
def zoo(celeba):  # noqa: F811
    cfg, table = celeba
    _build_pipeline(cfg, table)
    specs = zoo_specs(cfg, "heads")
    run_heads(cfg, specs, part_root(cfg, "heads"), jobs=1, log=lambda s: None)
    return cfg, table


def test_torch_heads_match_saved_heads(zoo):
    cfg, table = zoo
    root = part_root(cfg, "heads")
    heads, meta = load_zoo(root, [0], cfg.rho_grid, log=lambda s: None)
    assert set(meta["head"]) == {"lr", "svm", "mlp"} and len(heads) == 3 * cfg.num_mappings * len(cfg.rho_grid)
    ctx = Context(cfg, table)
    f = ctx.probe_features("tiny")["faces"]
    tab = torch.as_tensor(np.ascontiguousarray(load_features(feature_path(cfg, "tiny"))))
    from shortcut_probe.celeba.zoo import Spec
    for h, mid in zip(heads, meta["id"]):
        kind, m, r, s = mid.rsplit("_", 3)
        spec = Spec(kind, int(m[1:]), float(r[1:]), int(s[1:]))
        ref = reload_head(spec, root, ctx).log_proba(f)
        got = h(torch.as_tensor(f), tab).double().numpy()
        np.testing.assert_allclose(got, ref, atol=2e-3)


@pytest.mark.parametrize("variant", ["generator", "anchored_direct"])
def test_learn_celeba_probes_one_epoch(zoo, variant):
    cfg, _ = zoo
    root = part_root(cfg, "heads")
    heads, meta = load_zoo(root, [0, 1], cfg.rho_grid, log=lambda s: None)
    val_heads, val_meta = load_zoo(root, [2], cfg.rho_grid, log=lambda s: None)
    tables = {"tiny": torch.as_tensor(np.ascontiguousarray(load_features(feature_path(cfg, "tiny"))))}
    anchors = load_probes(probes_path(cfg))["faces"]
    lc = CelebALearnConfig(variant=variant, k=cfg.probe_k, epochs=2, batch_models=8, chunk=2, probe_lr=1e-1,
                           anchor_eps=16, patience=5)
    res = learn_celeba_probes(heads, meta, val_heads, val_meta, {"tiny": build_backbone("tiny")}, tables, lc,
                              cfg.image_size, "cpu", anchors if variant.startswith("anchored") else None,
                              log=lambda s: None)
    assert res["probes"].shape == (cfg.probe_k, cfg.image_size, cfg.image_size, 3) and res["probes"].dtype == np.uint8
    assert len(res["history"]) == 2 and np.isfinite(res["history"][-1]["train_loss"])
    if variant == "anchored_direct":
        assert np.array_equal(res["initial_probes"], anchors)
        assert np.abs(res["probes"].astype(int) - anchors.astype(int)).max() <= 16
