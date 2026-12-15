import tempfile
import unittest
from pathlib import Path

from check_splits import check_splits


class CheckSplitsTest(unittest.TestCase):
    def test_origin_and_block_independence(self):
        header = "split\tblock_id\tsource_group_id\n"
        clean = (
            "train_dev\ta\torigin-1\n"
            "calibration_val\tb\torigin-2\n"
            "sealed_heldout\tc\torigin-3\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "splits.tsv"
            manifest.write_text(header + clean + "train_dev\ta\torigin-1\n", encoding="utf-8")
            self.assertEqual(check_splits(manifest), ({}, {}, {}))

            manifest.write_text(
                header + clean + "train_dev\ta\torigin-3\nsealed_heldout\td\torigin-4\n"
                "sealed_heldout\tc\torigin-4\ncalibration_val\tc\torigin-5\n",
                encoding="utf-8",
            )
            blocks, splits, reused = check_splits(manifest)
            self.assertEqual(set(blocks), {"c"})
            self.assertEqual(set(splits), {"origin-3"})
            self.assertEqual(set(reused), {"origin-4"})

            manifest.write_text(header + "train_dev\ta\torigin-1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing splits"):
                check_splits(manifest)
