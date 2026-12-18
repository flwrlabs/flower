"""The LeRobot adapter's check that episodes come from the dataset training loads.

No LeRobot, model or data: each test controls whether a local dataset copy
exists through a stand-in HF_LEROBOT_HOME, and from_config stops where it would
go on to load the dataset metadata, before any policy is built.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

from decent_vla.adapters.lerobot.backend import LeRobotBackend
from decent_vla.config import BackendConfig, DataConfig

REPO_ID = "org/dataset"


class _PastIdentityCheck(Exception):
    """Raised where from_config goes on to load the dataset metadata."""


@pytest.fixture(autouse=True)
def stop_after_identity_check(monkeypatch):
    """Stop from_config where it would load the dataset metadata."""

    def load_metadata(tp_cfg):
        raise _PastIdentityCheck

    monkeypatch.setattr(
        "decent_vla.adapters.lerobot.backend._get_dataset_meta", load_metadata
    )


@pytest.fixture(autouse=True)
def lerobot_home(monkeypatch, tmp_path):
    """Provide an HF_LEROBOT_HOME holding no dataset.

    An unset root then means the Hugging Face Hub copy.
    """
    home = tmp_path / "lerobot_home"
    monkeypatch.setitem(
        sys.modules, "lerobot.utils.constants", SimpleNamespace(HF_LEROBOT_HOME=home)
    )
    return home


def _data(repo_id=REPO_ID, root=None, **kwargs):
    return DataConfig(repo_id=repo_id, extra={"root": root} if root else {}, **kwargs)


def _from_config(data, train_repo_id=REPO_ID, train_root=None):
    train_pipeline = SimpleNamespace(
        dataset=SimpleNamespace(repo_id=train_repo_id, root=train_root)
    )
    cfg = BackendConfig(name="lerobot", extra={"train_pipeline_config": train_pipeline})
    LeRobotBackend.from_config(cfg, torch.device("cpu"), data)


def test_different_repo_id_is_rejected():
    """Check that a repo_id other than the training pipeline's raises."""
    with pytest.raises(ValueError, match="differs from dataset.repo_id"):
        _from_config(_data(), train_repo_id="org/other")


@pytest.mark.parametrize(
    "data_root, train_root",
    [("/data/a", "/data/b"), ("/data/a", None), (None, "/data/a")],
    ids=["different roots", "only data.extra.root", "only dataset.root"],
)
def test_different_root_is_rejected(data_root, train_root):
    """Check that a dataset root other than the training pipeline's raises."""
    with pytest.raises(ValueError, match="Set both to the same dataset root"):
        _from_config(_data(root=data_root), train_root=train_root)


@pytest.mark.parametrize(
    "data_root, train_root",
    [(None, None), ("/data/a", "/data/a")],
    ids=["no roots", "same root"],
)
def test_same_dataset_is_accepted(data_root, train_root):
    """Check that the training pipeline's own dataset passes the check."""
    with pytest.raises(_PastIdentityCheck):
        _from_config(_data(root=data_root), train_root=train_root)


def test_same_root_spelled_differently_is_accepted(tmp_path):
    """Check that two spellings of one root are treated as the same root."""
    with pytest.raises(_PastIdentityCheck):
        _from_config(
            _data(root=str(tmp_path / "a")), train_root=str(tmp_path / "b" / ".." / "a")
        )


def test_local_copy_stands_in_for_an_unset_root(lerobot_home):
    """Check that an unset data root matches the local dataset copy."""
    local_copy = lerobot_home / REPO_ID
    (local_copy / "meta").mkdir(parents=True)

    # What the generated recipes do: the train pipeline YAML defaults to the local
    # copy, data.extra.root stays unset.
    with pytest.raises(_PastIdentityCheck):
        _from_config(_data(), train_root=str(local_copy))
    with pytest.raises(ValueError, match="Set both to the same dataset root"):
        _from_config(_data(), train_root="/data/elsewhere")


def test_explicit_repos_partitions_no_episodes_and_is_exempt():
    """Check that explicit_repos partitioning skips the dataset check."""
    with pytest.raises(_PastIdentityCheck):
        _from_config(_data(repo_id="org/other", partitioning="explicit_repos"))
