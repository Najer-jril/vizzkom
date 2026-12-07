"""Fase G: the final test evaluation must refuse to run unless unlocked. It is never executed here."""

from __future__ import annotations

import sys

import pytest
import yaml

from tatrack.eval import eval_final
from tatrack.eval.eval_final import LockedError, check_unlocked


def test_refuses_without_flag(tmp_path):
    sel = tmp_path / "selected.yaml"
    sel.write_text(yaml.safe_dump({"split": "val", "debug": False, "selected": {}}))
    with pytest.raises(LockedError, match="--i-confirm-final-test"):
        check_unlocked(False, sel)


def test_refuses_without_selected_yaml(tmp_path):
    with pytest.raises(LockedError, match="does not exist"):
        check_unlocked(True, tmp_path / "selected.yaml")


@pytest.mark.parametrize("content", [{"split": "val", "debug": True}, {"split": "test", "debug": False}, {}])
def test_refuses_debug_or_non_val_selection(tmp_path, content):
    sel = tmp_path / "selected.yaml"
    sel.write_text(yaml.safe_dump(content))
    with pytest.raises(LockedError):
        check_unlocked(True, sel)


def test_unlocked_returns_selection(tmp_path):
    sel = tmp_path / "selected.yaml"
    sel.write_text(yaml.safe_dump({"split": "val", "debug": False, "selected": {"cv_gap": {"value": 2}}}))
    assert check_unlocked(True, sel)["selected"]["cv_gap"]["value"] == 2


def test_cli_without_flag_exits_before_touching_data(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("must not load data")
    monkeypatch.setattr(eval_final, "load_gap_config", boom)
    monkeypatch.setattr(eval_final, "evaluate_split", boom)
    monkeypatch.setattr(sys, "argv", ["eval_final"])
    with pytest.raises(LockedError):
        eval_final.main()
