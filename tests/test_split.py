"""Tests for the sequence-level split."""

from __future__ import annotations

from pathlib import Path

import pytest

from tatrack.data.split import assert_disjoint, make_split, write_split_to_config
from tatrack.utils.config import load_config

TRAIN = [f"MVI_{i:05d}" for i in range(60)]
TEST = [f"MVI_{i:05d}" for i in range(100, 140)]
DATA_YAML = Path(__file__).resolve().parents[1] / "configs" / "data.yaml"


def test_split_sizes_and_disjoint():
    split = make_split(TRAIN, TEST, n_val=10, seed=42)
    assert [len(split[k]) for k in ("train", "val", "test")] == [50, 10, 40]
    assert not set(split["train"]) & set(split["val"])
    assert not (set(split["train"]) | set(split["val"])) & set(split["test"])
    assert set(split["test"]) == set(TEST)


def test_split_is_deterministic():
    assert make_split(TRAIN, TEST, 10, 42) == make_split(list(reversed(TRAIN)), TEST, 10, 42)


def test_overlap_raises():
    with pytest.raises(ValueError):
        assert_disjoint({"train": ["a", "b"], "val": ["b"], "test": []})


def test_write_split_roundtrip(tmp_path):
    cfg_path = tmp_path / "configs" / "data.yaml"
    cfg_path.parent.mkdir()
    cfg_path.write_text(DATA_YAML.read_text())
    split = make_split(TRAIN, TEST, 10, 42)
    write_split_to_config(cfg_path, split)
    cfg = load_config(cfg_path)
    assert {k: cfg["split"][f"{k}_sequences"] for k in split} == split
    assert cfg["seed"] == 42  # rest of the file untouched


def test_committed_config_split_is_disjoint():
    cfg = load_config(DATA_YAML)
    split = {k: cfg["split"].get(f"{k}_sequences") or [] for k in ("train", "val", "test")}
    if not all(split.values()):
        pytest.skip("split not generated yet")
    assert [len(split[k]) for k in ("train", "val", "test")] == [50, 10, 40]
    assert_disjoint(split)
