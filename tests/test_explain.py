import numpy as np
import pytest
import torch

from shortcut_probe.explain import (cue_class_matrix, cue_follow, fit_head, gradient_x_input,
                                    group_permutation_importance, mapping_classes, mapping_scores, matrix_mapping,
                                    probe_saliency, saliency_summary, summarise_attribution, to_torch, type_shares)
from shortcut_probe.learned import load_models, select_runs
from shortcut_probe.probes import make_probes
from tests.test_learned import builder, zoo  # noqa: F401  (module-scoped fixtures)

HP = {"lr": {"mapping": {"C": 1.0}, "reliance": {"alpha": 1.0}},
      "mlp": {"mapping": {"hidden_layer_sizes": [16], "alpha": 0.01},
              "reliance": {"hidden_layer_sizes": [16], "alpha": 0.01}},
      "rf": {"mapping": {"max_features": "sqrt", "min_samples_leaf": 1},
             "reliance": {"max_features": "sqrt", "min_samples_leaf": 1}},
      "mtl": {"mapping": {"hidden": 16, "weight_decay": 1e-2, "lam": 1.0},
              "reliance": {"hidden": 16, "weight_decay": 1e-2, "lam": 1.0}}}


def toy(n=80, k=6, c=5, seed=0):
    """Descriptors where only probe 0 (columns 0..4) carries the mapping."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 4
    x = rng.normal(size=(n, k * c))
    x[:, :c] += 3.0 * np.eye(c)[y]
    meta = {"mapping_id": y, "reliance": rng.random(n), "rho": np.repeat([0.9, 0.99], n // 2),
            "seed": np.arange(n) // (n // 4), "kind": np.array(["cnn"] * n)}
    return x, meta


@pytest.mark.parametrize("head", ["lr", "mlp", "mtl"])
@pytest.mark.parametrize("task", ["mapping", "reliance"])
def test_torch_head_reproduces_the_fitted_head(head, task):
    x, meta = toy()
    models = fit_head(head, HP[head], x, meta["mapping_id"], meta["reliance"])
    th = to_torch(models[task], head, task)
    with torch.no_grad():
        out = th(torch.as_tensor(x, dtype=torch.float32)).numpy()
    if task == "mapping":
        pred = models[task].predict(x)
        pred = pred[0] if head == "mtl" else pred
        assert np.array_equal(mapping_classes(models[task], head)[out.argmax(1)], pred)
    else:
        pred = models[task].predict(x)
        pred = pred[1] if head == "mtl" else pred
        assert np.allclose(out, pred, atol=1e-4)


def test_forest_has_no_torch_copy():
    x, meta = toy()
    assert to_torch(fit_head("rf", HP["rf"], x, meta["mapping_id"], meta["reliance"])["mapping"], "rf", "mapping") is None


def test_attribution_finds_the_informative_probe():
    x, meta = toy()
    th = to_torch(fit_head("lr", HP["lr"], x, meta["mapping_id"], meta["reliance"])["mapping"], "lr", "mapping")
    attr = gradient_x_input(th, x)
    assert attr.shape == x.shape
    sizes = {"a": 1, "b": 5}
    maps = summarise_attribution(attr, sizes, 5)
    assert maps["a"].shape == (1, 5) and maps["b"].shape == (5, 5)
    shares = type_shares(attr, sizes, 5)
    assert np.isclose(sum(shares.values()), 1) and shares["a"] > 0.5  # 1 of 6 probes, most of the attribution
    # linear head: attributions sum to logit - logit at the mean
    with torch.no_grad():
        xt = torch.as_tensor(x, dtype=torch.float32)
        logits, at_mean = th(xt), th(th.mean[None])
    col = logits.argmax(1)
    assert np.allclose(attr.sum(1), (logits.gather(1, col[:, None]).squeeze(1) - at_mean[0, col]).numpy(), atol=1e-3)


@pytest.mark.parametrize("head", ["lr", "rf"])
def test_permutation_importance_drops_only_for_the_informative_probe(head):
    x, meta = toy(n=120)
    groups = {"informative": np.arange(5), "noise": np.arange(5, 30)}
    res = group_permutation_importance(x, meta, groups, head, HP[head], n_folds=4, n_repeats=2)
    assert res["base"]["mapping_acc"] > 0.8
    assert res["drop"]["informative"]["mapping_acc"] > 0.3
    assert abs(res["drop"]["noise"]["mapping_acc"]) < 0.15


def test_probe_saliency_through_a_zoo_model(zoo):  # noqa: F811
    models, meta, _ = load_models(select_runs(zoo, "lsb", seeds=(0, 1)))
    probes = np.random.default_rng(0).integers(0, 256, size=(4, 28, 28, 3), dtype=np.uint8)
    with torch.no_grad():
        x = torch.as_tensor(probes).permute(0, 3, 1, 2).float() / 255.0
        d = torch.stack([m.log_proba(x).flatten() for m in models]).numpy()
    fitted = fit_head("lr", HP["lr"], d, meta["mapping_id"].astype(int), meta["reliance"].astype(float))
    th = to_torch(fitted["mapping"], "lr", "mapping")
    out = probe_saliency(models[0], th, probes)
    assert out["grad"].shape == (4, 28, 28, 3) and np.isfinite(out["grad"]).all() and np.abs(out["grad"]).sum() > 0
    with torch.no_grad():
        assert out["col"] == int(th(torch.as_tensor(d[:1], dtype=torch.float32)).argmax())
    s = saliency_summary(out["grad"])
    assert s["per_probe"].shape == (4,) and s["maps"].shape == (4, 28, 28)
    assert all(p.grad is None for p in models[0].parameters())  # the zoo model is untouched


def test_cue_matrix_reads_a_perfect_shortcut_model(builder):  # noqa: F811
    mappings = builder.mappings
    cues = np.arange(20) % 5
    for m in range(len(mappings)):
        cls = np.argsort(mappings[m])[cues]  # class whose cue is shown
        proba = np.full((20, 5), 0.05)
        proba[np.arange(20), cls] = 0.8
        mat = cue_class_matrix(proba, cues, 5)
        assert mat.shape == (5, 5) and matrix_mapping(mat, mappings) == m
        assert np.isclose(cue_follow(mat, mappings[m]), 0.8)
        assert np.isclose(np.sort(mapping_scores(mat, mappings))[0], 0.05)  # deranged: others get no hit
    flat = cue_class_matrix(np.full((20, 5), 0.2), cues, 5)
    assert np.isclose(cue_follow(flat, mappings[0]), 0.2)
    with pytest.raises(ValueError):
        cue_class_matrix(np.full((4, 5), 0.2), np.arange(4), 5)


def test_cue_only_probes_cycle_the_cues(builder):  # noqa: F811
    for family in ("colour", "lsb"):
        p = make_probes("cue_only", family, 10, builder)
        assert p.shape == (10, 28, 28, 3)
    # the cue of probe i is i % num_cues: rendering the same base with that cue reproduces the probe
    grey = np.full((5, 28, 28), 100, np.uint8)
    lsb = builder.render("lsb", grey, np.arange(5))
    assert len({tuple((im & 1).ravel()[:50]) for im in lsb}) == 5
