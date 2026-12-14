from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest import TestCase

import numpy as np

from asd_eeg.data_loader import load_feature_table, read_eeg


class DataLoaderTests(TestCase):
    def csv(self, contents):
        with NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as file:
            file.write(contents)
        path = Path(file.name)
        self.addCleanup(path.unlink)
        return path

    def test_microvolts_and_time_column(self):
        path = self.csv("time,C3,C4\n0,1.0,2.0\n1,3.0,4.0\n")
        raw = read_eeg(path, csv_sfreq=128, time_column="time")
        self.assertEqual(raw.ch_names, ["C3", "C4"])
        self.assertEqual(raw.info["sfreq"], 128)
        np.testing.assert_allclose(raw.get_data(), np.array([[1, 3], [2, 4]]) * 1e-6)

    def test_metadata_is_excluded(self):
        path = self.csv("subject,group,epoch_index,power\na,TD,0,4\nb,ASD,1,7\n")
        X, y, groups, names = load_feature_table(path, "group", "subject")
        self.assertEqual(names, ["power"])
        np.testing.assert_array_equal(y, [0, 1])
        np.testing.assert_array_equal(groups, ["a", "b"])
        np.testing.assert_array_equal(X, [[4], [7]])

    def test_conflicting_labels_are_rejected(self):
        path = self.csv("subject,group,power\na,TD,4\na,ASD,7\n")
        with self.assertRaisesRegex(ValueError, "inconsistent labels"):
            load_feature_table(path, "group", "subject")
