import numpy as np
import pytest
import torch

from shortcut_probe.learned.train import JointHead
from shortcut_probe.learned import (LearnConfig, LinearGenerator, compare_probe_sets, learn_probes, load_models,
                                    make_source, quantise, random_mix, select_runs, to_diff, to_uint8)
from shortcut_probe.targets import make_target
from shortcut_probe.zoo import ModelSpec, run_one
from tests.conftest import make_builder, make_cfg
from tests.test_targets import FAST, PAIRED

TINY = {"cnn": {"width": 8, "n_blocks": 2, "hidden": 16, "max_epochs": 1},
        "mlp": {"depth": 1, "width": 32, "max_epochs": 1}, "lr": {"max_iter": 50}}


@pytest.fixture(scope="module")
def builder():
    return make_builder(make_cfg(classes=PAIRED))


@pytest.fixture(scope="module")
def zoo(builder, tmp_path_factory):
    """12 tiny LSB models (cnn, mlp, raw-pixel lr) x 2 mappings x seeds 0, 1, plus one colour lr (HOG)."""
    root = tmp_path_factory.mktemp("zoo")
    for kind in TINY:
        for m in (0, 1):
            for seed in (0, 1):
                run_one(ModelSpec("lsb", kind, m, 0.95, seed, overrides=TINY[kind], tag="tiny"), root,
                        builder=builder, device="cpu")
    run_one(ModelSpec("colour", "lr", 0, 0.95, 0, overrides=TINY["lr"], tag="tiny"), root, builder=builder,
            device="cpu")
    return root


@pytest.mark.parametrize("kind", ["cnn", "mlp", "resnet_linear", "lr", "svm"])
def test_diff_target_matches_predict_log_proba(kind, builder):
    data = builder.make_splits("lsb", 1, 0.9, seed=0, splits=("train", "val"))
    overrides = {**FAST[kind], "size": 56} if kind == "resnet_linear" else FAST[kind]
    target = make_target(kind, "lsb", 0, overrides=overrides, device="cpu")
    target.fit(data["train"], data["val"])
    diff = to_diff(target, "cpu")
    # noise images and real ones: an RBF SVM gives a constant output (and no gradient) far from its data
    noise = np.random.default_rng(0).integers(0, 256, size=(6, 28, 28, 3), dtype=np.uint8)
    for x in (noise, data["val"].x[:6]):
        xt = (torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0).requires_grad_(True)
        logp = diff.log_proba(xt)
        np.testing.assert_allclose(logp.detach().numpy(), target.predict_log_proba(x), rtol=2e-3, atol=2e-3)
    logp[:, 0].sum().backward()
    assert torch.isfinite(xt.grad).all() and xt.grad.abs().sum() > 0  # the input gets a gradient
    assert not any(p.requires_grad for p in diff.parameters())      # the target stays frozen


def test_hog_targets_are_not_differentiable(builder):
    data = builder.make_splits("colour", 1, 0.9, seed=0, splits=("train", "val"))
    target = make_target("lr", "colour", 0, overrides=FAST["lr"], device="cpu")
    target.fit(data["train"], data["val"])
    assert to_diff(target) is None


def test_generator_is_linear_and_sources_stay_in_range():
    torch.manual_seed(0)
    gen = LinearGenerator(k=5, latent=8, width=8, extra_layers=1)
    a, b = torch.randn(3, 8), torch.randn(3, 8)
    zero = gen.raw(torch.zeros(3, 8))
    lhs = gen.raw(2 * a - 3 * b) - zero
    rhs = 2 * (gen.raw(a) - zero) - 3 * (gen.raw(b) - zero)
    assert torch.allclose(lhs, rhs, atol=1e-4)
    paper = make_source("probegen", 5)
    convs = [m for m in paper.modules() if isinstance(m, torch.nn.ConvTranspose2d)]
    assert [c.in_channels for c in convs] == [32, 128, 64, 32, 16] and convs[-1].out_channels == 3
    assert not any(isinstance(m, (torch.nn.ReLU, torch.nn.LeakyReLU, torch.nn.Tanh)) for m in paper.modules())
    zero = paper.raw(torch.zeros(3, 32))
    a, b = torch.randn(3, 32), torch.randn(3, 32)
    assert torch.allclose(paper.raw(a + b) - zero, (paper.raw(a) - zero) + (paper.raw(b) - zero), atol=1e-4)
    for variant in ("generator", "direct", "probegen"):
        x = make_source(variant, 5)()
        assert x.shape == (5, 3, 28, 28) and x.min() >= 0 and x.max() <= 1
    with pytest.raises(ValueError):
        make_source("gan", 5)


def test_quantise_is_on_the_uint8_grid_with_identity_gradient():
    x = torch.rand(4, 3, 28, 28, requires_grad=True)
    q = quantise(x, "ste")
    assert torch.allclose(q * 255, torch.round(q * 255), atol=1e-4)
    q.sum().backward()
    assert torch.all(x.grad == 1)
    assert quantise(x, "none") is x
    u = to_uint8(x)
    assert u.dtype == np.uint8 and u.shape == (4, 28, 28, 3)
    assert np.array_equal(u, np.rint(x.detach().permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8))


def test_select_and_load_models(zoo):
    assert len(select_runs(zoo, "lsb", seeds=(0, 1))) == 12
    assert len(select_runs(zoo, "lsb", seeds=(0,), kinds=("cnn",))) == 2
    assert not select_runs(zoo, "lsb", seeds=(0, 1), rhos=(0.99,))
    models, meta, skipped = load_models(select_runs(zoo, "lsb", seeds=(0, 1)))
    assert len(models) == 12 and skipped == 0 and set(meta["kind"]) == {"cnn", "mlp", "lr"}
    assert load_models(select_runs(zoo, "colour", seeds=(0,)))[2] == 1  # HOG model skipped


def test_paper_reader_and_generator_train(zoo):
    train, train_meta, _ = load_models(select_runs(zoo, "lsb", seeds=(0,)))
    cfg = LearnConfig(variant="probegen", k=6, epochs=2, batch_models=3, lr=1e-2, hidden=8, head_layers=5, latent=8)
    out = learn_probes(train, train_meta, [], {}, cfg, "lsb", log=lambda s: None)
    assert out["probes"].shape == (6, 28, 28, 3) and not np.array_equal(out["initial_probes"], out["probes"])
    head = JointHead(10, 8, 4, layers=5)
    assert sum(isinstance(m, torch.nn.Linear) for m in head.modules()) == 7  # 5 hidden + 2 outputs


@pytest.mark.parametrize("variant", ["generator", "direct"])
def test_learn_probes_runs_and_updates_the_source(zoo, variant):
    train, train_meta, _ = load_models(select_runs(zoo, "lsb", seeds=(0,)))
    val, val_meta, _ = load_models(select_runs(zoo, "lsb", seeds=(1,)))
    before = [p.detach().clone() for p in train[0].parameters()]
    cfg = LearnConfig(variant=variant, k=6, epochs=3, batch_models=3, lr=1e-2, hidden=8, width=8, latent=8)
    logs = []
    out = learn_probes(train, train_meta, val, val_meta, cfg, "lsb", log=logs.append)
    assert out["probes"].dtype == np.uint8 and out["probes"].shape == (6, 28, 28, 3)
    assert out["initial_probes"].shape == (6, 28, 28, 3) and not np.array_equal(out["initial_probes"], out["probes"])
    assert len(out["history"]) == 3 == len(logs) and 0 <= out["best_epoch"] < 3
    assert all(np.isfinite(h["train_loss"]) and 0 <= h["mapping_acc"] <= 1 for h in out["history"])
    assert all(torch.equal(a, b) for a, b in zip(before, train[0].parameters()))  # targets untouched
    torch.manual_seed(0)
    same_seed = learn_probes(train, train_meta, val, val_meta, cfg, "lsb", log=lambda s: None)
    assert np.array_equal(out["probes"], same_seed["probes"])  # deterministic given cfg.seed
    no_val = learn_probes(train, train_meta, [], {}, LearnConfig(variant=variant, k=6, epochs=1, hidden=8, width=8,
                                                                 latent=8), "lsb", log=lambda s: None)
    assert no_val["best_epoch"] == 0 and "mapping_acc" not in no_val["history"][0]


def test_compare_probe_sets_scores_every_model_kind(zoo, builder):
    train, evals = select_runs(zoo, "lsb", seeds=(0,)), select_runs(zoo, "lsb", seeds=(1,))
    mix = random_mix("lsb", 10, builder)
    assert mix.shape == (10, 28, 28, 3) and mix.dtype == np.uint8
    sets = {"learned": np.random.default_rng(0).integers(0, 256, size=(10, 28, 28, 3), dtype=np.uint8),
            "random_mix": mix}
    hp = {"lr": {"mapping": {"C": 1.0}, "reliance": {"alpha": 1.0}}}
    rows, meta = compare_probe_sets(train, evals, sets, hp, ["lr"], device="cpu", verbose=False)
    assert [(r["probes"], r["variant"]) for r in rows] == [("learned", "logp"), ("learned", "entropy"),
                                                           ("random_mix", "logp"), ("random_mix", "entropy")]
    assert len(meta["id"]) == 6 and rows[0]["result"]["n_features"] == 50 and rows[1]["result"]["n_features"] == 10
    assert set(rows[0]["result"]["mapping"]["acc_by_kind"]) == {"cnn", "mlp", "lr"}


# ------------------------------------------------------------------ anchored probes (real digit + bounded residual)

def _anchor_base(k=6):
    rng = np.random.default_rng(7)
    base = np.zeros((k, 28, 28, 3), np.uint8)
    base[:, 6:22, 9:19] = rng.integers(100, 256, size=(k, 16, 10, 1))
    return base


@pytest.mark.parametrize("inner", ["direct", "generator"])
def test_anchored_probes_stay_within_eps_of_the_base(inner):
    from shortcut_probe.learned.generator import AnchoredProbes
    base = _anchor_base()
    src = make_source(f"anchored_{inner}", 6, base=base, eps=4.0, **({"latent": 8, "width": 8} if inner == "generator" else {}))
    assert isinstance(src, AnchoredProbes)
    with torch.no_grad():
        for p in src.parameters():
            p.add_(torch.randn_like(p) * 5)          # push the residual to its bound
    x = src()
    b = torch.as_tensor(base).permute(0, 3, 1, 2).float() / 255.0
    assert x.shape == (6, 3, 28, 28) and (x - b).abs().max() <= 4.0 / 255 + 1e-6
    if inner == "direct":
        assert torch.equal(make_source("anchored_direct", 6, base=base)(), b)   # starts exactly at the digit


def test_anchored_digit_mask_keeps_the_background():
    base = _anchor_base()
    src = make_source("anchored_direct", 6, base=base, eps=8.0, mask="digit")
    with torch.no_grad():
        src.pixels.fill_(3.0)
    x = src().detach()
    bg = torch.as_tensor(base.max(-1) == 0)
    assert (x.permute(0, 2, 3, 1)[bg] == 0).all() and (x.permute(0, 2, 3, 1)[~bg] > 0).all()
    with pytest.raises(ValueError):
        make_source("anchored_direct", 5, base=base)       # base must have k images


@pytest.mark.parametrize("variant", ["anchored_direct", "anchored_generator"])
def test_learn_probes_anchored(zoo, variant):
    train, train_meta, _ = load_models(select_runs(zoo, "lsb", seeds=(0,)))
    base = _anchor_base()
    cfg = LearnConfig(variant=variant, k=6, epochs=2, batch_models=3, lr=1e-1, hidden=8, width=8, latent=8,
                      anchor_eps=4.0)
    out = learn_probes(train, train_meta, [], {}, cfg, "lsb", log=lambda s: None, anchors=base)
    assert out["probes"].shape == (6, 28, 28, 3)
    assert np.abs(out["probes"].astype(int) - base).max() <= 4
    with pytest.raises(ValueError):
        learn_probes(train, train_meta, [], {}, cfg, "lsb", log=lambda s: None)     # no anchors
