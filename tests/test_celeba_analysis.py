"""CelebA post-hoc analyses (celeba/audit.py, scripts/celeba/analysis.py) on synthetic CelebA, CPU only."""

import importlib.util
import json
import sys

import numpy as np
import pytest
import torch

from shortcut_probe.celeba.attrs import load_attr_table
from shortcut_probe.celeba.audit import confusion, direct_audit, mapping_gaps, probe_labels, spillover
from shortcut_probe.celeba.backbones import build_backbone
from shortcut_probe.celeba.config import load_config
from shortcut_probe.celeba.features import embed, extract_all, feature_path, probe_feature_path, save_probe_features
from shortcut_probe.celeba.images import ImageSource, find_image_source
from shortcut_probe.celeba.probes import load_probes, make_probes, probe_rows, probes_path, save_probes
from shortcut_probe.celeba.zoo import part_root, run_heads, zoo_specs
from shortcut_probe.data.config import PROJECT_ROOT
from tests.test_celeba import make_cfg, write_celeba


def _logp(p1: np.ndarray) -> np.ndarray:
    p1 = np.clip(p1, 1e-6, 1 - 1e-6)
    return np.log(np.stack([1 - p1, p1], axis=-1))


def test_mapping_gaps_find_the_attribute_and_direction(tmp_path):
    cfg = make_cfg(tmp_path)  # attributes Male, Eyeglasses -> mappings +Male 0, -Male 1, +Eyeglasses 2, -Eyeglasses 3
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    attrs = {"Male": rng.integers(0, 2, 200), "Eyeglasses": rng.integers(0, 2, 200)}
    follows_male = _logp(np.where(attrs["Male"] == 1, 0.95, 0.05))[None]       # predicts class = Male
    follows_not_glasses = _logp(np.where(attrs["Eyeglasses"] == 0, 0.9, 0.1))[None]
    honest = _logp(np.where(y == 1, 0.9, 0.1))[None]                           # uses the target itself
    gaps = mapping_gaps(np.concatenate([follows_male, follows_not_glasses, honest]), y, attrs, cfg)
    assert gaps[0].argmax() == 0 and gaps[0, 0] > 0.8 and gaps[0, 1] < -0.8
    assert gaps[1].argmax() == 3 and gaps[1, 3] > 0.6
    assert np.abs(gaps[2]).max() < 0.15

    labels = {"faces_conflict": {"Smiling": y, **attrs}}
    out = direct_audit({"faces_conflict": follows_male}, labels, ["faces_conflict"], cfg, rho=np.array([0.9]))
    assert out["mapping"][0] == 0
    np.testing.assert_allclose(out["reliance_rho"], 0.4 * out["reliance_gap"])


def test_confusion_and_spillover():
    c = confusion([0, 0, 1, 3], [0, 1, 1, 2], 4)
    assert c.sum() == 4 and c[0, 0] == 1 and c[0, 1] == 1 and c[3, 2] == 1
    meta = {"attribute_index": np.array([0, 0, 1]), "reliance_any_A": np.array([0.4, 0.2, 0.0]),
            "reliance_any_B": np.array([0.1, 0.1, 0.3])}
    sp = spillover(meta, ["A", "B"])
    np.testing.assert_allclose(sp, [[0.3, 0.1], [0.0, 0.3]])


def test_probe_labels_match_probe_rows(tmp_path):
    write_celeba(tmp_path / "data")
    cfg = make_cfg(tmp_path)
    table = load_attr_table(cfg.data_dir)
    lab = probe_labels(table, cfg)
    rows = probe_rows(table, cfg, "faces_conflict", cfg.probe_k)
    np.testing.assert_array_equal(lab["faces_conflict"]["Male"], table.column("Male")[rows])
    assert set(lab) == {"faces", "faces_noisy", "faces_attr", "faces_conflict"}


def _load_script(name: str):
    path = PROJECT_ROOT / "scripts" / "celeba" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"celeba_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(mod, argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", [mod.__file__, *argv])
    mod.main()


@pytest.fixture
def small_zoo(tmp_path):
    """Synthetic CelebA, head zoo on 'tiny', out-of-zoo heads on 'tiny2', YAML config for the scripts."""
    write_celeba(tmp_path / "data")
    cfg = make_cfg(tmp_path, ood_backbones=("tiny2",), ood_seeds=(3,), heads=("lr", "mlp"))
    cfg_path = tmp_path / "celeba.yaml"
    cfg_path.write_text(json.dumps({  # JSON is valid YAML
        "data_dir": str(cfg.data_dir), "out_dir": str(cfg.out_dir), "results_dir": str(cfg.results_dir),
        "target": cfg.target, "attributes": list(cfg.attributes), "n_train": cfg.n_train, "n_val": cfg.n_val,
        "probe_pool": cfg.probe_pool, "image_size": cfg.image_size, "rho_grid": list(cfg.rho_grid),
        "extra_rhos": list(cfg.extra_rhos), "pilot_rhos": list(cfg.pilot_rhos), "pilot_seeds": list(cfg.pilot_seeds),
        "dev_seeds": list(cfg.dev_seeds), "test_seeds": list(cfg.test_seeds), "backbones": list(cfg.backbones),
        "heads": list(cfg.heads), "ood_backbones": list(cfg.ood_backbones), "ood_seeds": list(cfg.ood_seeds),
        "finetune": {"kinds": ["tiny_ft"], "seeds": [0, 3]}, "probes": {"k": cfg.probe_k}}))
    cfg = load_config(cfg_path)
    table = load_attr_table(cfg.data_dir)
    source = ImageSource(find_image_source(cfg.data_dir), cfg.image_size)
    probes = make_probes(table, cfg, lambda r: source.read_many(table.files[r]))
    save_probes(probes_path(cfg), probes)
    device = torch.device("cpu")
    bbs = {name: build_backbone(name) for name in ("tiny", "tiny2")}
    for name, bb in bbs.items():
        save_probe_features(probe_feature_path(cfg, name), {k: embed(bb, v, device) for k, v in load_probes(probes_path(cfg)).items()})
    extract_all(source, table.files, bbs, {n: feature_path(cfg, n) for n in bbs}, device, batch=64, workers=0,
                log=lambda s: None)
    for part in ("heads", "ood"):
        assert run_heads(cfg, zoo_specs(cfg, part), part_root(cfg, part), jobs=1, log=lambda s: None) == []
    return cfg, cfg_path


def test_analysis_script_end_to_end(small_zoo, monkeypatch):
    cfg, cfg_path = small_zoo
    assert {s.kind for s in zoo_specs(cfg, "ood")} == {"tiny2_lr", "tiny2_mlp"}
    meta = _load_script("meta")
    common = ["--config", str(cfg_path), "--heads", "lr", "--jobs", "1"]
    _run(meta, ["--build", "--tune", "--score-test", *common], monkeypatch)
    analysis = _load_script("analysis")
    _run(analysis, ["all", *common, "--n-boot", "20", "--seed-folds", "2"], monkeypatch)
    out = cfg.results_dir / "analysis"
    for step in ("ablation", "holdout", "audit", "bootstrap", "confusion", "ood"):
        assert (out / step / "summary.md").exists(), step
    abl = json.loads((out / "ablation" / "results.json").read_text())
    assert {r["probes"] for r in abl} >= {"random", "noise", "faces", "tier0"}
    ood = (out / "ood" / "summary.md").read_text()
    assert "tiny2_lr" in ood and "audit_tier2" in ood
    boot = (out / "bootstrap" / "summary.md").read_text()
    assert "direct audit" in boot and "logp - entropy" in boot
    hold = json.loads((out / "holdout" / "results.json").read_text())
    # one backbone only here: holding it out leaves nothing to train on, so that grouping is skipped
    assert {r["grouping"] for r in hold} == {"kind", "head"}
    assert all(0 <= r["held_mapping_acc"] <= 1 for r in hold)
