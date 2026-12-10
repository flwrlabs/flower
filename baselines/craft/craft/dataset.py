"""Flower Datasets loading and the original CRAFT image transformations."""

from functools import lru_cache
from itertools import chain

from datasets import DatasetDict
from flwr_datasets import FederatedDataset
from flwr_datasets.preprocessor import Merger
from torch.utils.data import DataLoader
from torchvision import transforms

from .partition import TRAIN_FRACTION, CraftPartitioner, FemnistPartitioner

# Pin row order because it affects the seeded client partitions.
DATASETS = {
    "cifar10": ("uoft-cs/cifar10", "0b2714987fa478483af9968de7c934580d0bb9a2"),
    "cifar100": ("uoft-cs/cifar100", "aadb3af77e9048adbea6b47c21a81e47dd092ae5"),
    "femnist": ("flwrlabs/femnist", "df739a2b09df2b5cc1ec93107659b9a9a8566487"),
}
NORMALIZATION = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
    "femnist": ((0.1307,), (0.3081,)),
}
_MERGE_CIFAR_SPLITS = Merger({"pool": ("train", "test")})


def _merge_cifar10(splits: DatasetDict) -> DatasetDict:
    """Combine the CIFAR-10 splits using the original torchvision sample order."""
    merged = _MERGE_CIFAR_SPLITS(splits)
    # Each original torchvision training batch is a contiguous block of
    # 10,000 rows in the pinned Hub revision. The test block is unchanged.
    batch_order = (4, 2, 1, 0, 3, 5)
    rows = chain.from_iterable(
        range(batch * 10_000, (batch + 1) * 10_000) for batch in batch_order
    )
    merged["pool"] = merged["pool"].select(list(rows))
    return merged


def _merge_cifar100(splits: DatasetDict) -> DatasetDict:
    """Use fine-grained labels for the shared CIFAR partitioner and loader."""
    return _MERGE_CIFAR_SPLITS(splits.rename_column("fine_label", "label"))


@lru_cache(maxsize=1)
def federation(name: str, count: int, alpha: float, seed: int) -> FederatedDataset:
    """Load a pinned Hub dataset lazily and reuse its partitions within a worker."""
    dataset, revision = DATASETS[name]
    if name == "femnist":
        # The seeded writer draw depends on the original FEMNIST row order.
        return FederatedDataset(
            dataset=dataset,
            revision=revision,
            partitioners={"train": FemnistPartitioner(count, seed)},
            shuffle=False,
        )

    # Both CIFAR datasets use the pooled Dirichlet protocol with their own class count.
    cifar100 = name == "cifar100"
    partitioner = CraftPartitioner(count, alpha, seed, classes=100 if cifar100 else 10)
    return FederatedDataset(
        dataset=dataset,
        revision=revision,
        partitioners={"pool": partitioner},
        preprocessor=_merge_cifar100 if cifar100 else _merge_cifar10,
        shuffle=False,
    )


def loader(
    fds: FederatedDataset,
    name: str,
    partition_id: int,
    batch_size: int,
    *,
    train: bool,
) -> DataLoader:
    """Read one side of the client's ordered 80/20 split."""
    femnist = name == "femnist"
    pool = fds.load_partition(partition_id, "train" if femnist else "pool")
    boundary = int(TRAIN_FRACTION * len(pool))
    indices = range(boundary) if train else range(boundary, len(pool))

    # Only the CIFAR-10 protocol uses stochastic crop and flip.
    operations = []
    if train and name == "cifar10":
        operations.extend(
            [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
        )
    transform = transforms.Compose(
        [*operations, transforms.ToTensor(), transforms.Normalize(*NORMALIZATION[name])]
    )
    image_key, label_key, mode = (
        ("image", "character", "L") if femnist else ("img", "label", "RGB")
    )

    def process(batch):
        # Expose the same two fields across datasets.
        return {
            "image": [transform(image.convert(mode)) for image in batch[image_key]],
            "label": batch[label_key],
        }

    data = pool.select(indices).with_transform(process)
    return DataLoader(data, batch_size=batch_size, shuffle=train)
