"""Check that separate clients build the same MedNIST index."""

import unittest
from unittest.mock import patch

from monaiexample import task


class TestFileOrder(unittest.TestCase):
    """Simulate two extractions with different directory entry orders."""

    def test_file_order(self):
        """File indices and their labels must agree across clients."""
        indices = []
        for names in (["a.jpg", "b.jpg"], ["b.jpg", "a.jpg"]):
            with (
                patch.object(task, "_download_and_extract_if_needed"),
                patch("os.path.isdir", return_value=True),
                patch("os.listdir", side_effect=[["B", "A"], names, names]),
            ):
                indices.append(task._download_data())
        self.assertEqual(indices[0], indices[1])
        self.assertEqual(indices[0][1], [0, 0, 1, 1])
