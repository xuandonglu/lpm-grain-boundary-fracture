import unittest

from lpm_fracture.data import Archive
from lpm_fracture.analysis import crossing_measure, first_separation


class EvidenceTests(unittest.TestCase):
    def test_crack_on_junction_runs(self):
        archive = Archive()
        for tag, initiation, propagation in (
            ("sp0Rm_e19lo", 0.815, 0.935),
            ("sp0RnN_e19lo", 0.520, 0.585),
        ):
            result = crossing_measure(archive.array(tag), 16)
            self.assertAlmostEqual(result["initiation"], initiation, places=6)
            self.assertAlmostEqual(result["propagation"], propagation, places=6)

    def test_transparent_strip_initiation(self):
        archive = Archive()
        strips = archive.json("data/results/tensile_initiation.json")
        single = strips["transparent PXTU_s2"]["single crystal (PXTUz_s1)"]
        ghost = strips["transparent PXTU_s2"]["coupling, mu 1e-1"]
        reference = first_separation(archive.array(single["tag"]))
        coupled = first_separation(archive.array(ghost["tag"]))
        self.assertLess(abs(coupled / reference - 1), 0.006)

    def test_catalog_has_no_missing_files(self):
        archive = Archive()
        for run in archive.runs:
            for path in run["files"].values():
                self.assertTrue((archive.root / path).is_file(), path)


if __name__ == "__main__":
    unittest.main()
