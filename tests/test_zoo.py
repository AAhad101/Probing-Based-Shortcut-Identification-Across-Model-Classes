import json

import pytest

from shortcut_probe.targets import load_target
from shortcut_probe.zoo import ModelSpec, is_done, launch, plan, run_one
from shortcut_probe.zoo.launch import RUNS_FILE
from shortcut_probe.zoo.pilot import stage1_specs, stage2_specs
from shortcut_probe.zoo.precompute import feature_needs
from tests.conftest import make_builder, make_cfg

PAIRED = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9))
TINY_CNN = {"width": 8, "n_blocks": 2, "hidden": 16, "max_epochs": 1}


@pytest.fixture(scope="module")
def builder():
    return make_builder(make_cfg(classes=PAIRED))


def test_spec_ids_and_roundtrip():
    s = ModelSpec("lsb", "cnn", 2, 0.95, 101)
    assert s.id == "lsb_cnn_m2_r0.95_s101" and s.uses_gpu
    assert ModelSpec("colour", "lr", 0, 1.0, 100, cue_only=True).id == "colour_lr_m0_cueonly_s100"
    t = ModelSpec("lsb", "lr", 0, 1.0, 100, cue_only=True, overrides={"features": "hog_colour"}, tag="hogctrl")
    assert t.id.endswith("_hogctrl") and not t.uses_gpu
    assert ModelSpec.from_dict(json.loads(json.dumps(t.to_dict()))) == t
    with pytest.raises(ValueError):
        ModelSpec("lsb", "cnn", 0, 0.9, 0, overrides={"width": 8})  # overrides need a tag
    with pytest.raises(ValueError):
        ModelSpec("lsb", "cnn", 0, 0.9, 0, overrides={"width": 8}, tag="bad tag")


def test_pilot_spec_lists():
    s1, s2 = stage1_specs(), stage2_specs()
    assert len(s1) == 39 and len({s.id for s in s1}) == 39  # 30 base + 6 nostd + 3 hogctrl
    assert all(s.cue_only for s in s1)
    assert len(s2) == 270 and len({s.id for s in s2}) == 270
    assert {s.mapping_id for s in s2} == {0, 1, 2}
    assert all(s.seed >= 100 for s in s1 + s2)
    topup = stage2_specs(rhos=(0.995, 0.998, 0.999))
    assert len(topup) == 90 and not {s.id for s in topup} & {s.id for s in s2}
    assert "colour_svm_m2_r0.995_s102" in {s.id for s in topup}


def test_run_one_writes_record_and_resumes(builder, tmp_path):
    spec = ModelSpec("colour", "lr", 1, 0.9, 0)
    rec = run_one(spec, tmp_path, builder=builder, device="cpu")
    assert is_done(spec, tmp_path)
    assert {"acc_a", "acc_b", "acc_c", "reliance", "cue_follow_c"} <= set(rec["metrics"])
    assert rec["spec"] == spec.to_dict() and rec["num_params"] > 0 and rec["time_s"]["total"] > 0
    assert rec["dataset"] == "mnist"
    model = load_target(tmp_path / spec.id / "model")
    assert model.hparams == rec["hparams"]

    mtime = (tmp_path / spec.id / "metrics.json").stat().st_mtime_ns
    again = run_one(spec, tmp_path, builder=builder, device="cpu")  # skipped, not retrained
    assert again["finished_at"] == rec["finished_at"]
    assert (tmp_path / spec.id / "metrics.json").stat().st_mtime_ns == mtime


def test_run_one_cue_only_torch(builder, tmp_path):
    spec = ModelSpec("lsb", "cnn", 0, 1.0, 0, cue_only=True, overrides=TINY_CNN, tag="tiny")
    rec = run_one(spec, tmp_path, builder=builder, device="cpu")
    assert set(rec["metrics"]) == {"cue_only_acc", "cue_removed_acc", "follows_swapped_cue"}
    assert rec["hparams"]["width"] == 8 and rec["device"] == "cpu"


def test_feature_needs():
    specs = [ModelSpec("colour", "lr", 0, 0.9, 0), ModelSpec("lsb", "lr", 0, 0.9, 0),
             ModelSpec("colour", "cnn", 0, 0.9, 0)]
    needs = feature_needs(specs, num_classes=5)
    assert len(needs) == 1 and next(iter(needs))[1] == "colour"  # only colour LR uses HOG


def test_launch_inline_and_plan(builder, tmp_path):
    specs = [ModelSpec("colour", "lr", 0, 0.9, 0), ModelSpec("lsb", "lr", 1, 0.9, 1),
             ModelSpec("lsb", "svm", 2, 0.9, 2, overrides={"n_components": 50}, tag="small")]
    out = tmp_path / "runs"
    info = plan(specs, out)
    assert info["todo"] == 3 and info["cpu_jobs"] == 3 and info["gpu_jobs"] == 0

    counts = launch(specs, out, inline=True, builder=builder, feature_root=tmp_path / "features")
    assert counts == {"ok": 3}
    assert all(is_done(s, out) for s in specs)
    lines = [json.loads(l) for l in (out / RUNS_FILE).read_text().splitlines()]
    assert sorted(l["id"] for l in lines) == sorted(s.id for s in specs)
    assert any((tmp_path / "features").rglob("*.npz"))  # colour HOG features were precomputed

    assert launch(specs, out, inline=True, builder=builder) == {}  # everything done: nothing re-run
    assert plan(specs, out)["todo"] == 0


def test_launch_records_failures(builder, tmp_path):
    bad = ModelSpec("colour", "lr", 0, 0.9, 0, overrides={"features": "nonsense"}, tag="bad")
    counts = launch([bad], tmp_path, inline=True, builder=builder)
    assert counts == {"failed": 1}
    assert (tmp_path / bad.id / "error.txt").exists() and not is_done(bad, tmp_path)


def test_lost_specs_are_recorded_as_failed(tmp_path):
    from shortcut_probe.zoo.launch import _record_lost

    done, lost, errored = (ModelSpec("colour", "lr", m, 0.95, 0) for m in range(3))
    (tmp_path / done.id).mkdir()
    (tmp_path / done.id / "metrics.json").write_text("{}")
    (tmp_path / errored.id).mkdir()
    (tmp_path / errored.id / "error.txt").write_text("Traceback ...")
    assert _record_lost([done, lost, errored], tmp_path, None, [0, -9]) == [lost.id]
    assert "-9" in (tmp_path / lost.id / "error.txt").read_text()
    entry = json.loads((tmp_path / RUNS_FILE).read_text().splitlines()[-1])
    assert entry["id"] == lost.id and entry["status"] == "failed"


def test_locked_test_seeds():
    from shortcut_probe.zoo.zoo import DEV_SEEDS, TEST_SEEDS, ZOO_SEEDS, is_test_seed

    assert TEST_SEEDS == (16, 17, 18, 19)
    assert set(DEV_SEEDS) | set(TEST_SEEDS) == set(ZOO_SEEDS) and not set(DEV_SEEDS) & set(TEST_SEEDS)
    assert is_test_seed([0, 15, 16, 19]).tolist() == [False, False, True, True]
    assert is_test_seed(["16", "3"]).tolist() == [True, False]  # seeds read back as strings
