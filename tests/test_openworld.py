"""Open-world readout + cue synthesis on synthetic models (no MNIST, no zoo, CPU only)."""

import numpy as np
import pytest
import torch
from torch import nn

from shortcut_probe.openworld.inversion import (InvertConfig, build_source, colour_estimate, colour_similarity,
                                                cue_similarity, invert, lsb_agreement)
from shortcut_probe.openworld.readout import (assign_cues, class_rows, column_argmax, mapping_from_cues,
                                              per_class_scores)

PALETTE = np.array([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [145, 30, 180]], float)
MAPPING = np.array([3, 0, 4, 1, 2])  # class c -> cue MAPPING[c]
C = 5


# ------------------------------------------------------------------ readout

def test_column_argmax_and_assign_recover_a_permutation():
    scores = np.full((C, C), 0.1)
    scores[MAPPING, np.arange(C)] = 1.0
    scores[MAPPING[0], 1] = 2.0           # class 1 wrongly prefers class 0's cue
    assert (column_argmax(scores) == np.where(np.arange(C) == 1, MAPPING[0], MAPPING)).all()
    perm = assign_cues(scores)
    assert sorted(perm) == list(range(C))  # one cue per class
    assert assign_cues(np.stack([scores, scores])).shape == (2, C)


def test_assign_cues_fixes_a_column_error_when_rows_conflict():
    scores = np.zeros((C, C))                # rows = cues
    scores[MAPPING, np.arange(C)] = 1.0
    scores[MAPPING[0], 1] = 0.9           # column 1 still right, but now add a stronger confusion
    scores[MAPPING[1], 1] = 0.5
    assert (assign_cues(scores) == MAPPING).all()


def test_mapping_from_cues_picks_the_matching_mapping():
    mappings = np.array([[0, 1, 2, 3, 4], MAPPING, [1, 2, 3, 4, 0]])
    scores = np.zeros((2, C, C))
    scores[0, MAPPING, np.arange(C)] = 1.0
    scores[1, mappings[2], np.arange(C)] = 1.0
    assert mapping_from_cues(scores, mappings).tolist() == [1, 2]


def test_per_class_scores():
    out = per_class_scores(np.array([[0, 1, 2], [0, 0, 2]]), np.array([[0, 1, 2], [0, 1, 2]]))
    assert out["class_acc"] == pytest.approx(5 / 6)
    assert out["all_right"] == 0.5
    assert out["by_class"] == [1.0, 0.5, 1.0]


def test_class_rows_is_class_equivariant():
    rng = np.random.default_rng(0)
    logp = {"a": rng.normal(size=(4, 6, C)), "b": rng.normal(size=(4, 3, C))}
    rows = class_rows(logp, ["a", "b"])
    assert rows.shape == (4, C, 9)
    assert np.allclose(rows[2, 3, :6], logp["a"][2, :, 3])
    # permuting the classes permutes the rows and nothing else
    perm = rng.permutation(C)
    rows_p = class_rows({k: v[:, :, perm] for k, v in logp.items()}, ["a", "b"])
    assert np.allclose(rows_p, rows[:, perm])
    centred = class_rows(logp, ["a"], "centred")
    assert np.allclose(centred.sum(1), 0.0)
    with pytest.raises(ValueError):
        class_rows(logp, ["a"], "bogus")


# ------------------------------------------------------------------ cue comparison

def test_colour_similarity_is_one_for_the_palette_colour():
    for q in range(C):
        img = np.zeros((1, 28, 28, 3), np.uint8)
        img[0, 8:20, 8:20] = PALETTE[q]
        sim = colour_similarity(colour_estimate(img), PALETTE)
        assert sim.argmax() == q and sim[q] == pytest.approx(1.0)


def test_lsb_agreement():
    rng = np.random.default_rng(1)
    pats = rng.integers(0, 2, size=(C, 28, 28, 3)).astype(np.uint8)
    imgs = (rng.integers(0, 128, size=(2, 28, 28, 3)) * 2 + pats[2][None]).astype(np.uint8)
    agree = lsb_agreement(imgs, pats)
    assert agree[2] == 1.0 and (np.delete(agree, 2) < 0.6).all()


# ------------------------------------------------------------------ inversion through synthetic models

class ColourModel(nn.Module):
    """Logit c = how close the brightness-weighted chroma of x is to palette colour MAPPING[c]."""

    def __init__(self):
        super().__init__()
        pc = PALETTE / 255.0
        pc = pc - pc.mean(1, keepdims=True)
        self.register_buffer("w", torch.tensor(pc[MAPPING] / np.linalg.norm(pc[MAPPING], axis=1, keepdims=True),
                                                dtype=torch.float32))

    def forward(self, x):                                  # x [N, 3, 28, 28] in [0, 1]
        chroma = x - x.mean(1, keepdim=True)
        mean = (chroma * x.amax(1, keepdim=True)).mean((2, 3))
        return 60.0 * mean @ self.w.T


class LSBModel(nn.Module):
    """Linear in the pixels, weights = ±1 by the class's LSB pattern (so it rewards matching bits)."""

    def __init__(self, patterns):
        super().__init__()
        w = 2.0 * torch.tensor(patterns[MAPPING], dtype=torch.float32).permute(0, 3, 1, 2) - 1.0
        self.register_buffer("w", w.reshape(C, -1))

    def forward(self, x):
        return 0.05 * 255.0 * x.reshape(len(x), -1) @ self.w.T


def digits(n=10):
    rng = np.random.default_rng(3)
    imgs = np.zeros((n, 28, 28), np.uint8)
    imgs[:, 6:22, 9:19] = rng.integers(120, 256, size=(n, 16, 10))
    return imgs, np.arange(n) % C


@pytest.mark.parametrize("source", ["direct", "generator", "generator_free"])
def test_colour_stamp_inversion_recovers_the_mapping(source):
    cfg = InvertConfig(mode="stamp", source=source, n_digits=10, steps=60, lr=0.05)
    out = invert(ColourModel().eval(), "colour", C, cfg, gray_digits=digits())
    assert out["patterns"].shape == (C, 28, 28, 3) and out["images"].shape == (C, 10, 28, 28, 3)
    assert out["flip_rate"].shape == (C,) and out["weight"].shape == (28, 28)
    sim = cue_similarity(out, "colour", "stamp", PALETTE, None)
    assert sim.shape == (C, C)
    assert (assign_cues(sim) == MAPPING).all()


def test_colour_free_inversion_finds_the_cue_colours():
    cfg = InvertConfig(mode="free", source="direct", n_per_class=2, steps=80, lr=0.05)
    out = invert(ColourModel().eval(), "colour", C, cfg)
    assert out["images"].shape == (C, 2, 28, 28, 3) and out["p_target"].min() > 0.5
    sim = cue_similarity(out, "colour", "free", PALETTE, None)
    assert (column_argmax(sim) == MAPPING).mean() >= 0.8


def test_lsb_stamp_inversion_recovers_the_bit_planes():
    rng = np.random.default_rng(4)
    patterns = rng.integers(0, 2, size=(C, 28, 28, 3)).astype(np.uint8)
    cfg = InvertConfig(mode="stamp", source="direct", n_digits=10, steps=60, lr=0.05)
    out = invert(LSBModel(patterns).eval(), "lsb", C, cfg, gray_digits=digits())
    # the gray part keeps its 7 high bits: only the LSB was changed
    assert ((out["images"] >> 1) == (np.repeat(digits()[0][..., None], 3, -1)[None] >> 1)).all()
    sim = cue_similarity(out, "lsb", "stamp", PALETTE, patterns)
    assert (column_argmax(sim) == MAPPING).all()
    assert sim[MAPPING, np.arange(C)].min() > 0.7       # unrelated bit-planes agree on 0.5


def test_frozen_generator_only_moves_the_latent_codes():
    from shortcut_probe.learned.generator import LinearGenerator
    state = LinearGenerator(4, latent=8, width=16, extra_layers=1).state_dict()
    gen = build_source(InvertConfig(source="generator"), C, state)
    trainable = {n for n, p in gen.named_parameters() if p.requires_grad}
    assert trainable == {"z"} and gen.z.shape == (C, 8)
    assert torch.equal(gen.fc.weight, state["fc.weight"])
    gen_free = build_source(InvertConfig(source="generator_free"), C, state)
    assert all(p.requires_grad for p in gen_free.parameters())


def test_bad_arguments():
    with pytest.raises(ValueError):
        invert(ColourModel(), "colour", C, InvertConfig(mode="bogus"))
    with pytest.raises(ValueError):
        invert(ColourModel(), "colour", C, InvertConfig(mode="stamp"))          # no digits
    with pytest.raises(ValueError):
        build_source(InvertConfig(source="bogus"), C, None)


# ------------------------------------------------------------------ class visualisation as a mapping predictor

def test_class_vis_recovers_the_colour_mapping():
    from shortcut_probe.openworld.class_vis import VisConfig, vis_similarity, visualise_classes
    imgs, _ = digits(C)
    starts = np.repeat(imgs[..., None], 3, -1)                     # grey: no chroma to start with
    out = visualise_classes(ColourModel().eval(), starts, C, VisConfig(steps=60, lr=0.05, l2=0.01))
    assert out["images"].shape == (C, C, 28, 28, 3) and out["p_uint8"].shape == (C, C)
    assert out["p_uint8"].min() > 0.5 and out["change"].min() > 0
    sim = vis_similarity(out, "colour", PALETTE, None)
    assert sim.shape == (C, C) and (column_argmax(sim) == MAPPING).all()


def test_class_vis_robust_and_lsb_run():
    from shortcut_probe.openworld.class_vis import VisConfig, vis_similarity, visualise_classes
    rng = np.random.default_rng(5)
    patterns = rng.integers(0, 2, size=(C, 28, 28, 3)).astype(np.uint8)
    imgs, _ = digits(2)
    starts = np.repeat(imgs[..., None], 3, -1)
    out = visualise_classes(LSBModel(patterns).eval(), starts, C, VisConfig(steps=12, robust=True, tv=0.003))
    sim = vis_similarity(out, "lsb", PALETTE, patterns)
    assert sim.shape == (C, C) and ((sim >= 0) & (sim <= 1)).all()
    with pytest.raises(ValueError):
        vis_similarity(out, "bogus", PALETTE, patterns)
