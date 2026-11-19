"""CelebA zoo on a synthetic CelebA: label files + a zip of tiny JPEGs whose pixels depend on the
attributes. Tiny random backbone, CPU only, no downloads."""

import io
import json
import zipfile

import numpy as np
import pytest
import torch
from PIL import Image

from shortcut_probe.celeba.attrs import load_attr_table
from shortcut_probe.celeba.backbones import build_backbone
from shortcut_probe.celeba.config import CelebAConfig, load_config
from shortcut_probe.celeba.descriptors import collect
from shortcut_probe.celeba.features import (embed, extract_all, feature_path, load_features, probe_feature_path,
                                            save_probe_features)
from shortcut_probe.celeba.heads import HEADS, load_head, make_head, sample_hparams
from shortcut_probe.celeba.images import ImageSource, find_image_source
from shortcut_probe.celeba.probes import TIERS, make_probes, probes_path, save_probes
from shortcut_probe.celeba.splits import (Mapping, cell_sizes, feasibility, get_mapping, mappings, pool, probe_pool,
                                          sample_indices, shortcut_metrics)
from shortcut_probe.celeba.zoo import Context, is_done, part_root, run_ft_spec, run_heads, zoo_specs

NAMES = ["Smiling", "Male", "Eyeglasses", "Bangs"]
N_TRAIN, N_VAL, N_TEST = 400, 120, 80


def write_celeba(root, n_train=N_TRAIN, n_val=N_VAL, n_test=N_TEST, csv_format=False):
    rng = np.random.default_rng(0)
    n = n_train + n_val + n_test
    values = rng.integers(0, 2, size=(n, len(NAMES)))
    files = [f"{i + 1:06d}.jpg" for i in range(n)]
    part = [0] * n_train + [1] * n_val + [2] * n_test
    root.mkdir(parents=True, exist_ok=True)
    if csv_format:
        (root / "list_attr_celeba.csv").write_text(
            "image_id," + ",".join(NAMES) + "\n" +
            "\n".join(f + "," + ",".join(str(2 * v - 1) for v in row) for f, row in zip(files, values)) + "\n")
        (root / "list_eval_partition.csv").write_text(
            "image_id,partition\n" + "\n".join(f"{f},{p}" for f, p in zip(files, part)) + "\n")
    else:
        (root / "list_attr_celeba.txt").write_text(
            f"{n}\n" + " ".join(NAMES) + "\n" +
            "\n".join(f + "  " + " ".join(f"{2 * v - 1:2d}" for v in row) for f, row in zip(files, values)) + "\n")
        (root / "list_eval_partition.txt").write_text("\n".join(f"{f} {p}" for f, p in zip(files, part)) + "\n")
    with zipfile.ZipFile(root / "img_align_celeba.zip", "w") as zf:
        for f, row in zip(files, values):
            img = rng.integers(0, 60, size=(24, 20, 3)).astype(np.uint8)  # 20 wide x 24 tall, like CelebA's aspect
            img[..., 0] += np.uint8(150 * row[0])   # red <-> Smiling (target)
            img[..., 1] += np.uint8(150 * row[1])   # green <-> Male
            img[..., 2] += np.uint8(150 * row[2])   # blue <-> Eyeglasses
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="JPEG", quality=95)
            zf.writestr(f"img_align_celeba/{f}", buf.getvalue())
    return values, part


def make_cfg(tmp_path, **kw) -> CelebAConfig:
    base = dict(data_dir=tmp_path / "data", out_dir=tmp_path / "out", results_dir=tmp_path / "results",
                target="Smiling", attributes=("Male", "Eyeglasses"), n_train=40, n_val=20, probe_pool=30,
                image_size=16, rho_grid=(0.6, 0.9), extra_rhos=(1.0,), pilot_rhos=(0.5, 0.9), pilot_seeds=(100,),
                dev_seeds=(0, 1, 2), test_seeds=(3,), backbones=("tiny",), heads=HEADS, ft_kinds=("tiny_ft",),
                ft_seeds=(0, 3), probe_k=4)
    base.update(kw)
    return CelebAConfig(**base)


@pytest.fixture
def celeba(tmp_path):
    write_celeba(tmp_path / "data")
    cfg = make_cfg(tmp_path)
    return cfg, load_attr_table(cfg.data_dir)


def test_config_file_loads():
    cfg = load_config()
    assert cfg.num_mappings == 2 * len(cfg.attributes)
    assert not set(cfg.dev_seeds) & set(cfg.test_seeds)
    assert set(cfg.probe_kinds) <= set(TIERS)


def test_attr_table_txt_and_csv_agree(tmp_path):
    write_celeba(tmp_path / "a")
    write_celeba(tmp_path / "b", csv_format=True)
    a, b = load_attr_table(tmp_path / "a"), load_attr_table(tmp_path / "b")
    assert a.names == b.names == NAMES
    np.testing.assert_array_equal(a.values, b.values)
    np.testing.assert_array_equal(a.partition, b.partition)
    assert set(np.unique(a.values)) <= {0, 1}
    assert len(a.split_indices("test")) == N_TEST


def test_mappings_ids_and_direction(celeba):
    cfg, _ = celeba
    ms = mappings(cfg)
    assert [m.mapping_id for m in ms] == list(range(cfg.num_mappings))
    assert ms[0].name == "+Male" and ms[1].name == "-Male" and ms[3].name == "-Eyeglasses"
    assert ms[1].mapped_value(1) == 0 and ms[0].mapped_value(1) == 1


@pytest.mark.parametrize("rho", [0.6, 0.9, 1.0])
def test_sample_indices_plants_rho(celeba, rho):
    cfg, table = celeba
    m = get_mapping(cfg, 1)  # -Male: smiling goes with female
    idx = sample_indices(table, cfg, m, rho, seed=5, split="train")
    assert len(idx) == cfg.n_train and len(np.unique(idx)) == len(idx)
    assert np.all(table.partition[idx] == 0)
    y, a = table.column("Smiling")[idx], table.column("Male")[idx]
    n_match, n_mis = cell_sizes(cfg.n_train, rho)
    for c in (0, 1):
        assert (y == c).sum() == cfg.n_train // 2
        assert ((y == c) & (a == 1 - c)).sum() == n_match
    np.testing.assert_array_equal(idx, sample_indices(table, cfg, m, rho, seed=5, split="train"))
    assert not np.array_equal(np.sort(idx), np.sort(sample_indices(table, cfg, m, rho, seed=6, split="train")))


def test_val_excludes_probe_pool_and_infeasible_raises(celeba):
    cfg, table = celeba
    val = sample_indices(table, cfg, get_mapping(cfg, 0), 0.9, 0, "val")
    assert not set(val) & set(probe_pool(table, cfg))
    assert set(pool(table, cfg, "val")).isdisjoint(probe_pool(table, cfg))
    big = cfg.with_(n_train=1000)
    with pytest.raises(ValueError, match="only"):
        sample_indices(table, big, get_mapping(big, 0), 0.9, 0, "train")
    rows = feasibility(table, big, rhos=[0.9])
    assert not all(r["ok"] for r in rows) and all(r["max_n"] < 1000 for r in rows if r["split"] == "train")
    assert all(r["ok"] for r in feasibility(table, cfg))


def test_shortcut_metrics_extremes():
    rng = np.random.default_rng(0)
    y, a = rng.integers(0, 2, 400), rng.integers(0, 2, 400)
    m = Mapping(0, "Male", 0, 1)
    perfect = shortcut_metrics(y.copy(), y, a, m, 0.9)
    assert perfect["reliance"] == pytest.approx(0) and perfect["worst_group"] == 1
    follower = shortcut_metrics(a.copy(), y, a, m, 0.9)  # predicts the class the attribute points to
    assert follower["reliance"] == pytest.approx(0.9 - 0.5)
    assert follower["acc_b"] == pytest.approx(0.5) and follower["worst_group"] == 0 and follower["cue_follow"] == 1
    flipped = shortcut_metrics(1 - a, y, a, Mapping(1, "Male", 0, -1), 0.9)
    assert flipped["reliance"] == pytest.approx(0.4)


@pytest.mark.parametrize("head", HEADS)
def test_heads_fit_predict_and_reload(head):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 8)).astype(np.float32)
    y = (x[:, 0] + 0.3 * rng.normal(size=200) > 0).astype(int)
    h = make_head(head, seed=3)
    rows = np.arange(1000, 1200)
    h.fit(x[:150], y[:150], x[150:], y[150:], **({"rows": rows[:150]} if head == "svm" else {}))
    lp = h.log_proba(x)
    assert lp.shape == (200, 2) and np.isfinite(lp).all()
    np.testing.assert_allclose(np.exp(lp).sum(1), 1, atol=1e-6)
    assert (lp.argmax(1) == y).mean() > 0.8
    features = np.zeros((1200, 8), np.float16)
    features[1000:] = x
    h2 = load_head(head, {k: np.asarray(v) for k, v in h.state().items()}, features)
    np.testing.assert_allclose(h2.log_proba(x), lp, atol={"svm": 2e-2, "mlp": 1e-2}.get(head, 1e-6))
    assert sample_hparams(head, 3) == sample_hparams(head, 3) != sample_hparams(head, 4)


def test_svm_decision_matches_sklearn():
    from sklearn.svm import SVC
    rng = np.random.default_rng(1)
    x = rng.normal(size=(120, 5))
    y = (x[:, 1] > 0).astype(int)
    h = make_head("svm", seed=0).fit(x, y)
    ref = SVC(C=h.C, gamma=h.gamma).fit(h.scaler(x), y).decision_function(h.scaler(x))
    np.testing.assert_allclose(h.decision(x), ref, atol=1e-6)


def test_images_and_probes(celeba):
    cfg, table = celeba
    source = ImageSource(find_image_source(cfg.data_dir), cfg.image_size)
    img = source.read(table.files[0])
    assert img.shape == (16, 16, 3) and img.dtype == np.uint8
    probes = make_probes(table, cfg, lambda r: source.read_many(table.files[r]))
    assert list(probes) == cfg.probe_kinds
    for kind, p in probes.items():
        assert p.shape == (cfg.probe_k, 16, 16, 3) and p.dtype == np.uint8, kind
    again = make_probes(table, cfg, lambda r: source.read_many(table.files[r]))
    for kind in probes:
        np.testing.assert_array_equal(probes[kind], again[kind])


def test_backbone_takes_uint8():
    bb = build_backbone("tiny")
    x = torch.randint(0, 256, (3, 16, 16, 3), dtype=torch.uint8)
    assert bb(x).shape == (3, 32)


def _build_pipeline(cfg, table):
    source = ImageSource(find_image_source(cfg.data_dir), cfg.image_size)
    probes = make_probes(table, cfg, lambda r: source.read_many(table.files[r]))
    save_probes(probes_path(cfg), probes)
    bb = build_backbone("tiny")
    device = torch.device("cpu")
    save_probe_features(probe_feature_path(cfg, "tiny"), {k: embed(bb, v, device) for k, v in probes.items()})
    extract_all(source, table.files, {"tiny": bb}, {"tiny": feature_path(cfg, "tiny")}, device, batch=64, workers=0,
                log=lambda s: None)
    return source


def test_end_to_end_zoo_and_detector(celeba):
    cfg, table = celeba
    source = _build_pipeline(cfg, table)
    feats = load_features(feature_path(cfg, "tiny"))
    assert feats.shape == (len(table), 32) and feats.dtype == np.float16

    specs = zoo_specs(cfg, "heads")
    assert len(specs) == 3 * cfg.num_mappings * 3 * 4
    root = part_root(cfg, "heads")
    assert run_heads(cfg, specs, root, jobs=1, log=lambda s: None) == []
    assert all(is_done(s, root) for s in specs)
    rec = json.loads((root / specs[0].id / "metrics.json").read_text())
    assert {"reliance", "worst_group", "reliance_any_Male", "reliance_any_Eyeglasses"} <= set(rec["metrics"])
    rels = [json.loads((root / s.id / "metrics.json").read_text())["metrics"]["reliance"] for s in specs]
    assert max(rels) > 0.05  # some models lean on the planted colour channel

    # fine-tuned subset: one model, one epoch
    ctx = Context(cfg, table)
    ft_spec = zoo_specs(cfg, "finetune")[0]
    rec = run_ft_spec(ft_spec, ctx, part_root(cfg, "finetune"), source, torch.device("cpu"), workers=0,
                      pretrained=False, max_epochs=1, log=lambda s: None)
    assert np.isfinite(rec["metrics"]["reliance"])

    logp, meta = collect([root, part_root(cfg, "finetune")], cfg.probe_kinds, log=lambda s: None)
    assert logp["faces"].shape == (len(specs) + 1, cfg.probe_k, 2)
    assert np.isfinite(np.concatenate([v.ravel() for v in logp.values()])).all()
    assert set(meta["kind"]) == {"tiny_lr", "tiny_svm", "tiny_mlp", "tiny_ft"}

    from shortcut_probe.detector.final import score_setting, tune_heads
    from shortcut_probe.probes.descriptor import featurize
    main = ~np.isin(meta["rho"], list(cfg.extra_rhos))
    dev, test = main & np.isin(meta["seed"], cfg.dev_seeds), main & np.isin(meta["seed"], cfg.test_seeds)
    x = np.concatenate([featurize(logp[k], "logp") for k in cfg.probe_groups["tier0"]], axis=1)
    md, mt = ({k: v[m] for k, v in meta.items()} for m in (dev, test))
    hp = tune_heads(x[dev], md, ["lr"], log=lambda s: None)
    res = score_setting(x[dev], md, x[test], mt, "lr", hp["lr"])
    assert 0 <= res["mapping"]["acc"] <= 1 and res["n_test"] == int(test.sum())


def test_reload_head_matches_saved_probe_outputs(celeba):
    from shortcut_probe.celeba.zoo import reload_head
    cfg, table = celeba
    _build_pipeline(cfg, table)
    root = part_root(cfg, "heads")
    specs = [s for s in zoo_specs(cfg, "heads", seeds=[0]) if s.mapping_id == 0 and s.rho == 0.9]
    run_heads(cfg, specs, root, jobs=1, log=lambda s: None)
    ctx = Context(cfg, table)
    for spec in specs:
        head = reload_head(spec, root, ctx)
        with np.load(root / spec.id / "probes.npz") as z:
            saved = z["faces"]
        np.testing.assert_allclose(head.log_proba(ctx.probe_features("tiny")["faces"]), saved, atol=1e-3)
