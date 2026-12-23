"""Flower Datasets partitioners for the published CRAFT data protocol."""

from collections import defaultdict
from typing import cast

import numpy as np
from datasets import Dataset
from flwr_datasets.partitioner import Partitioner
from numpy.random import Generator

IndexGroups = list[list[int]]
TRAIN_FRACTION = 0.8
MIN_CIFAR_SAMPLES = 20


def _repair_small_groups(groups: IndexGroups, minimum: int, rng: Generator) -> None:
    """Match the author's shuffle and largest-donor transfer order."""
    for rows in groups:
        rng.shuffle(rows)
    for rows in groups:
        while len(rows) < minimum:
            # Ties go to the lowest client ID, as in the original implementation.
            donor = max(groups, key=len)
            take = min(minimum - len(rows), len(donor) - minimum)
            rows.extend(donor[-take:])
            del donor[-take:]


def _dirichlet_groups(
    labels: np.ndarray, count: int, classes: int, alpha: float, rng: Generator
) -> IndexGroups:
    """Split each label independently and retain the best draw if retries fail."""
    class_rows: list[np.ndarray] = [
        np.flatnonzero(labels == label) for label in range(classes)
    ]
    concentration = np.full(count, alpha)
    best: IndexGroups = []
    best_minimum = -1
    for _ in range(50):
        groups: IndexGroups = [[] for _ in range(count)]
        for source_rows in class_rows:
            # Each retry starts from ascending dataset indices for this class.
            rows = source_rows.copy()
            rng.shuffle(rows)
            proportions = rng.dirichlet(concentration)
            positions: np.ndarray = np.asarray(
                np.cumsum(proportions) * len(rows), dtype=int
            )
            cuts = positions[:-1]
            for group, part in zip(groups, np.split(rows, cuts), strict=True):
                group.extend(part.tolist())
        minimum = min(map(len, groups))
        if minimum > 0:
            return groups
        if minimum > best_minimum:
            best, best_minimum = groups, minimum

    # The original fallback repairs empty clients before the 20-sample repair.
    _repair_small_groups(best, 1, rng)
    return best


class CraftPartitioner(Partitioner):
    """Expose the original CRAFT Dirichlet split through Flower Datasets."""

    def __init__(self, count: int, alpha: float, seed: int, classes: int) -> None:
        super().__init__()
        self.count = count
        self.alpha = alpha
        self.seed = seed
        self.classes = classes
        self.indices: IndexGroups | None = None

    @property
    def num_partitions(self) -> int:
        """Return the number of logical client partitions."""
        return self.count

    def load_partition(self, partition_id: int) -> Dataset:
        """Load a client partition with the local training prefix first."""
        if self.indices is None:
            labels = np.asarray(self.dataset["label"])
            if self.count * MIN_CIFAR_SAMPLES > len(labels):
                raise ValueError("Too many clients for the CIFAR 20-sample minimum.")
            rng = np.random.default_rng(self.seed)
            groups = _dirichlet_groups(
                labels, self.count, self.classes, self.alpha, rng
            )
            # These two shuffles serve different purposes in the paper code.
            _repair_small_groups(groups, MIN_CIFAR_SAMPLES, rng)
            for rows in groups:
                rng.shuffle(rows)
            self.indices = groups
        return self.dataset.select(self.indices[partition_id])


class FemnistPartitioner(Partitioner):
    """Select naturally partitioned writers using the author's seeded protocol."""

    def __init__(self, count: int, seed: int) -> None:
        super().__init__()
        self.count = count
        self.seed = seed
        self.indices: IndexGroups | None = None

    @property
    def num_partitions(self) -> int:
        """Return the number of selected writers."""
        return self.count

    def load_partition(self, partition_id: int) -> Dataset:
        """Load one writer with the local training prefix first."""
        if self.indices is None:
            writers: dict[str, list[int]] = defaultdict(list)
            for index, writer in enumerate(self.dataset["writer_id"]):
                writers[writer].append(index)
            # Dataset order determines the seeded writer draw in the author code.
            eligible = [writer for writer, rows in writers.items() if len(rows) <= 500]
            if self.count > len(eligible):
                raise ValueError(f"FEMNIST has only {len(eligible)} eligible writers.")
            selected = cast(
                np.ndarray,
                np.random.default_rng(self.seed).choice(
                    eligible, self.count, replace=False
                ),
            )
            groups = [writers[writer] for writer in selected.tolist()]
            if min(map(len, groups)) < 2:
                raise ValueError("A selected FEMNIST writer has no local holdout.")
            # Writer selection and local shuffling use independent seeded streams.
            rng = np.random.default_rng(self.seed)
            for rows in groups:
                rng.shuffle(rows)
            self.indices = groups
        return self.dataset.select(self.indices[partition_id])
