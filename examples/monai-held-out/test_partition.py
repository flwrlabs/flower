"""Check the split boundary without downloading data."""

import unittest
from unittest.mock import patch

import numpy as np

from holdout.task import held_out_loader, indices, load_data


class PartitionTest(unittest.TestCase):
    """Check client isolation and the evaluator's data source."""

    def test_disjoint(self):
        labels = np.repeat(np.arange(11), 24)
        blocks = [indices(labels, site, 8) for site in range(3)]
        self.assertEqual(len(np.unique(np.concatenate(blocks))), 264)

    @patch("holdout.task._loader")
    def test_client_splits(self, loader):
        for site in range(3):
            load_data(3, site, 16)
        self.assertEqual(
            [call.args[0] for call in loader.call_args_list], ["train", "val"] * 3
        )
        with self.assertRaises(ValueError):
            load_data(3, 3, 16)
        with self.assertRaises(ValueError):
            load_data(4, 0, 16)
        held_out_loader(16)
        loader.assert_called_with("test", 0, 6, 16)
