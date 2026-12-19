"""Regression tests for MONAI client metrics."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from flwr.app import ArrayRecord, RecordDict
from torch.utils.data import DataLoader

from monaiexample import client_app, task


class TestMetrics(unittest.TestCase):
    """Check client weights and loss reduction with partial batches."""

    def test_example_counts(self):
        """Both loaders have two batches but different example counts."""
        context = SimpleNamespace(
            node_config={"partition-id": 0, "num-partitions": 2},
            run_config={"batch-size": 128},
        )
        loaders = DataLoader(range(129), 128), DataLoader(range(255), 128)
        model = torch.nn.Linear(1, 2)
        with (
            patch.object(client_app, "Message", return_value=None) as message,
            patch.object(client_app, "load_model", return_value=model),
            patch.object(client_app, "load_data", return_value=loaders),
            patch.object(client_app, "train_func", return_value=0.0),
            patch.object(client_app, "test_func", return_value=(0.0, 1.0)),
        ):
            for handler, size in [(client_app.train, 129), (client_app.evaluate, 255)]:
                with self.subTest(handler=handler.__name__):
                    msg = SimpleNamespace(
                        content=RecordDict({"arrays": ArrayRecord(model.state_dict())}),
                    )
                    handler(msg, context)
                    content = message.call_args.kwargs["content"]
                    self.assertEqual(content["metrics"]["num-examples"], size)

    def test_mean_loss(self):
        """A short final batch and repeated epochs preserve per-example loss."""
        data = [{"img": torch.tensor([1.0]), "label": y} for y in [0, 0, 1]]
        model = torch.nn.Linear(1, 2, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[2.0], [0.0]]))
        expected = torch.nn.functional.cross_entropy(
            model(torch.ones(3, 1)), torch.tensor([0, 0, 1])
        ).item()
        for size in (2, 3):
            loader = DataLoader(data, batch_size=size)
            with self.subTest(size=size, phase="evaluation"):
                loss, _ = task.test_func(model, loader, "cpu")
                self.assertAlmostEqual(loss, expected, places=6)
            with self.subTest(size=size, phase="training"):
                with patch.object(torch.optim.Adam, "step"):
                    loss = task.train_func(model, loader, 2, "cpu")
                self.assertAlmostEqual(loss, expected, places=6)
