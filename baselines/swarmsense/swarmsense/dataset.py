"""swarmsense: A Flower Baseline.

Loads NSL-KDD or UNSW-NB15, one-hot encodes the categorical columns, applies
log1p and standardization, and makes the paper's 70/15/15 train/validation/test
split. The training split is partitioned IID across nodes with Flower Datasets.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from flwr_datasets.partitioner import IidPartitioner

CATEGORICAL = {
    "nslkdd": ["protocol_type", "service", "flag"],
    "unsw": ["proto", "service", "state"],
}
NSL_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]  # fmt: skip

# Preprocessed data and partitioners are cached per process, so each simulated
# node reads and encodes the CSV only once.
_DATA: dict[tuple, dict[str, Any]] = {}
_PARTITIONERS: dict[tuple, IidPartitioner] = {}


def _key(cfg: dict[str, Any]) -> tuple:
    return (cfg["name"], cfg["path"], int(cfg["seed"]))


def _resolve(path: str) -> Path:
    """Return the dataset file's path, or explain how to set it if it is missing.

    `flwr run` can start the apps outside the project directory, where a
    relative path does not resolve, so the README passes an absolute path.
    """
    file = Path(path).expanduser()
    if not file.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {file.resolve()}. Set dataset.path to the "
            "file's absolute path, for example: flwr run . --run-config "
            "\"dataset.path='/abs/path/to/KDDTrain+.txt'\""
        )
    return file


def _read(cfg: dict[str, Any]) -> tuple[pd.DataFrame, np.ndarray]:
    """Read the raw CSV and return the features and binary labels."""
    path = _resolve(str(cfg["path"]))
    if cfg["name"] == "nslkdd":
        df = pd.read_csv(path, header=None, names=NSL_COLUMNS)
        y = (df["label"] != "normal").astype(np.float32).values
        x = df.drop(columns=["label", "difficulty"])
    else:
        df = pd.read_csv(path, encoding="utf-8-sig")
        y = df["label"].astype(np.float32).values
        x = df.drop(columns=[c for c in ("id", "attack_cat", "label") if c in df])
    return x, y


def _prepare(cfg: dict[str, Any]) -> dict[str, Any]:
    """Encode the data and make the 70/15/15 split (cached)."""
    key = _key(cfg)
    if key in _DATA:
        return _DATA[key]
    x_df, y = _read(cfg)
    x_df = pd.get_dummies(x_df, columns=CATEGORICAL[cfg["name"]]).astype(np.float32)
    x = np.log1p(x_df.clip(lower=0).values)
    # Seeded shuffle, then the paper's 70/15/15 split.
    idx = np.random.default_rng(int(cfg["seed"])).permutation(len(y))
    n = len(y)
    splits = {
        "train": idx[: int(0.7 * n)],
        "val": idx[int(0.7 * n) : int(0.85 * n)],
        "test": idx[int(0.85 * n) :],
    }
    # Standardize with statistics from the training split only. A column that is
    # constant in training (a category seen only in validation or test) keeps a
    # unit scale, so held-out values are not blown up by a near-zero std.
    mu, sd = x[splits["train"]].mean(0), x[splits["train"]].std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    x = (x - mu) / sd
    _DATA[key] = {"x": torch.tensor(x), "y": torch.tensor(y), "splits": splits}
    return _DATA[key]


def load_partition(
    cfg: dict[str, Any], partition_id: int, num_partitions: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the (x, y) tensors of one node's training partition."""
    data = _prepare(cfg)
    key = (*_key(cfg), num_partitions)
    if key not in _PARTITIONERS:
        # Flower Datasets partitions the row indices of the training split.
        partitioner = IidPartitioner(num_partitions=num_partitions)
        partitioner.dataset = Dataset.from_dict({"row": data["splits"]["train"]})
        _PARTITIONERS[key] = partitioner
    rows = np.array(_PARTITIONERS[key].load_partition(partition_id)["row"])
    return data["x"][rows], data["y"][rows]


def load_eval(
    cfg: dict[str, Any], split: str = "test"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the (x, y) tensors of the validation or test split."""
    data = _prepare(cfg)
    rows = data["splits"][split]
    return data["x"][rows], data["y"][rows]
