"""CIFAR-10 support: loader (synthetic archive, no download), dataset switch, zoo sharding."""

import io
import pickle
import tarfile

import numpy as np
import pytest

from shortcut_probe.data import base
from shortcut_probe.data.config import DEFAULT_CONFIG, config_path, load_config
from shortcut_probe.zoo.run import target_overrides
from shortcut_probe.zoo.spec import ModelSpec
from shortcut_probe.zoo.zoo import shard, zoo_specs


def _fake_archive(path, n_per_batch=20, seed=0):
    """Same layout as cifar-10-python.tar.gz: pickled dicts with b"data" [N, 3072] and b"labels"."""
    rng = np.random.default_rng(seed)
    with tarfile.open(path, "w:gz") as tar:
        for name in [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]:
            n = n_per_batch * (2 if name == "test_batch" else 1)
            blob = pickle.dumps({b"data": rng.integers(0, 256, (n, 3072), dtype=np.uint8),
                                 b"labels": list(np.arange(n) % 10)})
            info = tarfile.TarInfo(f"cifar-10-batches-py/{name}")
            info.size = len(blob)
            tar.addfile(info, io.BytesIO(blob))


def test_gray28_is_luma_then_centre_crop():
    rgb = np.zeros((2, 32, 32, 3), np.uint8)
    rgb[0, :, :, 0] = 255                     # pure red -> 0.299 * 255 = 76.2 -> 76
    rgb[1, 2, 2] = (10, 200, 30)              # top-left pixel of the crop
    rgb[1, 1, 1] = 255                        # outside the crop: dropped
    g = base.cifar_to_gray28(rgb)
    assert g.shape == (2, 28, 28) and g.dtype == np.uint8
    assert np.all(g[0] == 76)
    assert g[1, 0, 0] == round(0.299 * 10 + 0.587 * 200 + 0.114 * 30) and g[1].sum() == g[1, 0, 0]
    rng = np.random.default_rng(0)
    big = rng.integers(0, 256, (50, 32, 32, 3), dtype=np.uint8)
    strided = np.ascontiguousarray(big.transpose(0, 3, 1, 2)).transpose(0, 2, 3, 1)  # archive-like layout
    assert np.array_equal(base.cifar_to_gray28(big), base.cifar_to_gray28(strided))  # layout-independent
    b = big.astype(int)
    exact = (299 * b[..., 0] + 587 * b[..., 1] + 114 * b[..., 2] + 500) // 1000
    assert np.array_equal(base.cifar_to_gray28(big), exact[:, 2:30, 2:30])


def test_load_cifar_from_archive_and_cache(tmp_path):
    _fake_archive(tmp_path / base.CIFAR_ARCHIVE)
    expected_shapes = {"train_images": (100, 28, 28), "train_labels": (100,),
                       "test_images": (40, 28, 28), "test_labels": (40,)}
    raw = base._read_cifar_archive(tmp_path / base.CIFAR_ARCHIVE)
    assert raw["train_images"].shape == (100, 32, 32, 3) and raw["test_images"].shape == (40, 32, 32, 3)
    with pytest.raises(ValueError, match="expected"):  # the real loader checks the real sizes
        base.load_cifar(tmp_path)
    # with the size check relaxed the pipeline produces MNIST-format arrays and caches them
    gray = {k: base.cifar_to_gray28(v) if k.endswith("images") else v for k, v in raw.items()}
    np.savez(tmp_path / "cifar.npz", **gray)
    loaded = base.load_cifar(tmp_path, download=False)
    assert {k: v.shape for k, v in loaded.items()} == expected_shapes
    splits = base.load_base(((0, 1), (2, 3), (4, 5), (6, 7), (8, 9)), 2, 0, tmp_path, download=False,
                            dataset="cifar")
    assert len(splits["val"].labels) == 20 and len(splits["train"].labels) == 80
    assert set(splits["test"].labels.tolist()) == {0, 1, 2, 3, 4}
    assert np.array_equal(splits["test"].labels, splits["test"].digits // 2)
    with pytest.raises(ValueError):
        base.load_base(((0,),), 1, 0, tmp_path, dataset="svhn")


def test_dataset_switch(monkeypatch):
    monkeypatch.delenv("SP_DATASET", raising=False)
    assert config_path() == DEFAULT_CONFIG and load_config().dataset == "mnist"
    monkeypatch.setenv("SP_DATASET", "cifar")
    cifar, mnist = load_config(), load_config(DEFAULT_CONFIG)
    assert cifar.dataset == "cifar" and cifar.mnist_dir.name == "cifar" and cifar.val_per_digit == 500
    # everything that defines the cues and mappings is shared with MNIST
    for field in ("seed", "classes", "num_mappings", "mappings_file", "colour", "lsb"):
        assert getattr(cifar, field) == getattr(mnist, field), field
    monkeypatch.setenv("SP_DATASET", "svhn")
    with pytest.raises(ValueError):
        config_path()


def test_shard_splits_specs_disjointly():
    specs = zoo_specs(seeds=(0, 1, 16), kinds=("cnn", "mlp", "resnet_linear"), rhos=(0.9, 1.0))
    parts = [shard(specs, f"{i}/3") for i in range(3)]
    ids = [s.id for p in parts for s in p]
    assert sorted(ids) == sorted(s.id for s in specs) and len(ids) == len(set(ids))
    assert max(map(len, parts)) - min(map(len, parts)) <= 1
    with pytest.raises(ValueError):
        shard(specs, "3/3")


def test_cifar_epoch_cap_only_changes_cifar_neural_targets():
    cnn, mlp, res = (ModelSpec("lsb", k, 0, 0.9, 0) for k in ("cnn", "mlp", "resnet_linear"))
    assert target_overrides(cnn, "cifar") == {"max_epochs": 30} == target_overrides(mlp, "cifar")
    assert target_overrides(res, "cifar") == {} and target_overrides(cnn, "mnist") == {}
    own = ModelSpec("lsb", "cnn", 0, 0.9, 0, overrides={"max_epochs": 2, "width": 8}, tag="small")
    assert target_overrides(own, "cifar") == {"max_epochs": 2, "width": 8}  # the spec's own overrides win
