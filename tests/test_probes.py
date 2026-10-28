import numpy as np
import pytest

from shortcut_probe.probes import PROBE_KINDS, kinds_for, load_probe_config, make_probe_sets, make_probes
from tests.conftest import make_builder, make_cfg

PAIRED = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9))
K = 20


@pytest.fixture(scope="module")
def builder():
    return make_builder(make_cfg(classes=PAIRED))


def drawn_digits(kind: str, family: str, k: int, builder) -> np.ndarray:
    """The clean digits a digit-based probe type drew (each type has its own random stream)."""
    from shortcut_probe.probes.generate import _FAMILY_IDS, _KEY_PROBES, _digits
    from shortcut_probe.utils.seeding import derive_rng

    rng = derive_rng(builder.cfg.seed, _KEY_PROBES, load_probe_config()[kind]["rng_id"], _FAMILY_IDS[family], 0, k)
    return np.repeat(_digits(builder, rng, k)[..., None], 3, axis=-1)


def test_config_lists_every_type_with_stable_rng_ids():
    types = load_probe_config()
    assert set(types) == set(PROBE_KINDS) and len(PROBE_KINDS) == 9
    # The Stage 3 probe types keep their ids, so their images (and cached descriptors) are unchanged.
    assert {k: types[k]["rng_id"] for k in ("noise", "mnist", "cued")} == {"noise": 0, "mnist": 1, "cued": 2}
    assert len({s["rng_id"] for s in types.values()}) == len(types)
    assert all(s["count"] == 64 for s in types.values())


def test_kinds_per_family_and_tier():
    assert kinds_for("colour") == ["noise", "mnist", "smooth", "mnist_noisy", "rand_tint", "cued", "cue_only",
                                   "cue_partial"]
    assert "rand_lsb" in kinds_for("lsb") and "rand_tint" not in kinds_for("lsb")
    assert kinds_for("lsb", tiers=(1,)) == ["rand_lsb"]
    assert kinds_for("colour", tiers=(0,)) == ["noise", "mnist", "smooth", "mnist_noisy"]


@pytest.mark.parametrize("family", ["colour", "lsb"])
def test_probe_sets_shape_and_determinism(builder, family):
    sets = make_probe_sets(family, K, builder)
    assert list(sets) == kinds_for(family)
    for kind, x in sets.items():
        assert x.shape == (K, 28, 28, 3) and x.dtype == np.uint8, kind
        assert np.array_equal(x, make_probes(kind, family, K, builder)), kind
        assert not np.array_equal(x, make_probes(kind, family, K, builder, seed=1)), kind
    assert make_probes("noise", family, None, builder).shape[0] == 64  # count from the config


def test_family_specific_types_are_rejected_for_the_other_family(builder):
    with pytest.raises(ValueError):
        make_probes("rand_tint", "lsb", K, builder)
    with pytest.raises(ValueError):
        make_probes("rand_lsb", "colour", K, builder)
    with pytest.raises(ValueError):
        make_probes("natural", "colour", K, builder)


def test_smooth_uses_full_range(builder):
    x = make_probes("smooth", "colour", K, builder)
    assert (x.reshape(K, -1).min(1) == 0).all() and (x.reshape(K, -1).max(1) == 255).all()


def test_mnist_noisy_stays_within_amplitude(builder):
    clean = drawn_digits("mnist_noisy", "colour", K, builder)
    x = make_probes("mnist_noisy", "colour", K, builder)
    amps = np.array(load_probe_config()["mnist_noisy"]["params"]["amplitudes"])[np.arange(K) % 3]
    diff = np.abs(x.astype(int) - clean.astype(int)).reshape(K, -1).max(1)
    assert (diff <= amps).all() and (diff > 0).all()


def test_rand_tint_uses_one_random_colour_per_probe(builder):
    x = make_probes("rand_tint", "colour", K, builder)
    for img in x:
        px = img.reshape(-1, 3).astype(float)
        brightest = px[px.sum(1).argmax()]
        bright = px[px.sum(1) > 0.5 * brightest.sum()]  # dim pixels are dominated by rounding
        assert np.allclose(bright / bright.sum(1, keepdims=True), brightest / brightest.sum(), atol=0.03)


def test_rand_lsb_is_not_a_cue_pattern(builder):
    x = make_probes("rand_lsb", "lsb", K, builder)
    digits = drawn_digits("rand_lsb", "lsb", K, builder)
    assert np.array_equal(x >> 1, digits >> 1)  # only the LSBs differ
    planes = (x & 1).reshape(K, -1)
    patterns = builder.lsb_patterns.reshape(len(builder.lsb_patterns), -1)
    assert not (planes[:, None] == patterns[None]).all(-1).any()


def test_cued_lsb_carries_the_cue(builder):
    x = make_probes("cued", "lsb", K, builder)
    assert np.array_equal(x & 1, builder.lsb_patterns[np.arange(K) % 5])


def test_cue_only_colour_is_one_palette_colour_without_a_digit(builder):
    x = make_probes("cue_only", "colour", K, builder)
    for n, img in enumerate(x):
        colours = np.unique(img.reshape(-1, 3), axis=0)
        assert len(colours) == 2  # black background + the cue colour on a filled shape
        assert np.array_equal(colours[1], builder.palette[n % 5])


def test_cue_only_lsb_is_the_cue_on_plain_grey(builder):
    x = make_probes("cue_only", "lsb", K, builder)
    assert np.array_equal(x & 1, builder.lsb_patterns[np.arange(K) % 5])
    upper = (x >> 1).reshape(K, -1)
    assert (upper == upper[:, :1]).all()  # flat image apart from the LSBs


def test_cue_partial_colour_is_blended_with_white(builder):
    x = make_probes("cue_partial", "colour", K, builder)
    strengths = load_probe_config()["cue_partial"]["params"]["strengths"]
    for n, img in enumerate(x):
        s = strengths[(n // 5) % len(strengths)]
        expected = np.rint((1 - s) * 255 + s * builder.palette[n % 5].astype(float))
        brightest = img.reshape(-1, 3)[img.reshape(-1, 3).sum(1).argmax()]
        # the brightest stroke pixel (intensity <= 255) is a scaled copy of the blended colour
        assert np.allclose(brightest / brightest.max(), expected / expected.max(), atol=0.03)


def test_cue_partial_lsb_sets_a_fraction_of_the_bits(builder):
    k = 64
    x = make_probes("cue_partial", "lsb", k, builder)
    digits = drawn_digits("cue_partial", "lsb", k, builder)
    cued = (digits & np.uint8(0xFE)) | builder.lsb_patterns[np.arange(k) % 5]
    assert np.array_equal(x >> 1, digits >> 1)
    strengths = np.array(load_probe_config()["cue_partial"]["params"]["strengths"])[(np.arange(k) // 5) % 2]
    differs = cued != digits  # where cue and digit LSB disagree, the cue wins with prob = strength
    took = ((x == cued) & differs).reshape(k, -1).sum(1) / differs.reshape(k, -1).sum(1)
    for s in np.unique(strengths):
        assert abs(took[strengths == s].mean() - s) < 0.05


def test_group_files_resolve_per_family():
    from shortcut_probe.probes import GROUPS_DIR, group_kinds, load_groups

    assert {p.stem for p in GROUPS_DIR.glob("*.json")} == {"stage3", "types", "tiers", "cumulative"}
    types = load_groups("types")
    assert set(types["groups"]) == set(PROBE_KINDS)  # one group per probe type
    assert group_kinds(types["groups"]["rand_tint"], "lsb") == []  # skipped for the other family
    tiers = load_groups("tiers")["groups"]
    for family in ("colour", "lsb"):
        parts = [group_kinds(tiers[f"tier{t}"], family) for t in range(3)]
        assert sum(parts, []) == kinds_for(family)  # tiers partition the family's types
    cumulative = load_groups("cumulative")["groups"]
    assert group_kinds(cumulative["tier0-2"], "colour") == kinds_for("colour")
    assert group_kinds(cumulative["tier0-1"], "lsb") == kinds_for("lsb", tiers=(0, 1))
    stage3 = load_groups("stage3")
    assert group_kinds(stage3["groups"]["agnostic"], "lsb") == ["noise", "mnist"] and stage3["headline"] == "agnostic"


def test_bad_group_file_is_rejected(tmp_path):
    from shortcut_probe.probes import load_groups

    bad = tmp_path / "bad.json"
    bad.write_text('{"name": "x", "description": "", "headline": null, "groups": {"g": {"types": ["natural"]}}}')
    with pytest.raises(ValueError):
        load_groups(bad)
