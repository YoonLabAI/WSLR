import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

from wslr import calculate_wslr
from wslr.cli import main
from wslr.images import ExtractionSettings, extract_regional_medians

try:
    import numpy as np
    import nibabel as nib
    from scipy.ndimage import binary_erosion, generate_binary_structure
    HAVE_IMAGES = True
except ImportError:
    HAVE_IMAGES = False


class SettingsTests(unittest.TestCase):
    def test_invalid_settings_are_rejected(self):
        for kwargs in ({"min_voxels": 0}, {"min_voxels": True}, {"min_voxels": 1.5},
                       {"csf_clearance_mm": -1}, {"csf_clearance_mm": float("nan")},
                       {"min_retained_fraction": 1.01}, {"erosion_iterations": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ExtractionSettings(**kwargs).validate()


@unittest.skipUnless(HAVE_IMAGES, "Optional image dependencies are not installed")
class ImageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.seg = np.full((24, 24, 24), 24, dtype=np.int16)
        self.seg[2:10, 2:10, 2:10] = 1006
        self.first = np.full(self.seg.shape, 50., dtype=np.float32)
        self.first[self.seg == 1006] = 100.
        self.counter = 0

    def tearDown(self):
        self.temp.cleanup()

    def save(self, array, affine=None):
        self.counter += 1
        path = self.root / f"SYNTHETIC_{self.counter}.nii.gz"
        nib.save(nib.Nifti1Image(array, np.eye(4) if affine is None else affine), path)
        return path

    def extract(self, seg=None, first=None, second=None, affine=None, settings=None):
        paths = {"T1": self.save(self.first if first is None else first, affine)}
        if second is not None:
            paths["FLAIR"] = self.save(second, affine)
        return extract_regional_medians(paths, self.save(self.seg if seg is None else seg, affine),
                                       settings=settings or ExtractionSettings(min_voxels=1, min_retained_fraction=0),
                                       label_pairs={"ctx_entorhinal": (1006, 2006)})

    def test_bilateral_median_pools_voxels_before_summary(self):
        self.seg[14:20, 14:20, 14:20] = 2006
        self.first[self.seg == 2006] = 1000.
        row = self.extract(settings=ExtractionSettings())[0]
        self.assertEqual(row["n_voxels"], 216 + 64)
        self.assertEqual(row["intensity"], 100.)
        self.assertNotEqual(row["intensity"], (100 + 1000) / 2)
        self.assertEqual(row["volume_mm3"], 512 + 216)

    def test_six_connected_erosion_and_csf_clearance(self):
        row = self.extract()[0]
        self.assertEqual(row["full_valid_voxels"], 512)
        self.assertEqual(row["eroded_core_voxels"], 216)
        self.assertEqual(row["n_voxels"], 216)
        self.assertEqual(row["retained_fraction_eroded"], 1.)

    def test_csf_distance_threshold_is_strict(self):
        row = self.extract(settings=ExtractionSettings(csf_clearance_mm=2., min_voxels=1, min_retained_fraction=0))[0]
        self.assertEqual(row["eroded_core_voxels"], 216)
        self.assertEqual(row["n_voxels"], 64)

    def test_physical_voxel_spacing_is_used(self):
        row = self.extract(affine=np.diag([2., 2., 2., 1.]),
                           settings=ExtractionSettings(csf_clearance_mm=2., min_voxels=1, min_retained_fraction=0))[0]
        self.assertEqual(row["n_voxels"], 216)
        self.assertEqual(row["volume_mm3"], 512 * 8)

    def test_joint_positive_finite_mask_is_shared(self):
        second = self.first * 2
        second[5, 5, 5] = 0
        second[6, 6, 6] = np.nan
        rows = self.extract(second=second)
        expected = binary_erosion((self.seg == 1006) & np.isfinite(second) & (second > 0),
                                  structure=generate_binary_structure(3, 1))
        self.assertEqual(rows[0]["n_voxels"], int(expected.sum()))
        self.assertEqual(rows[0]["n_voxels"], rows[1]["n_voxels"])
        self.assertLess(rows[0]["n_voxels"], self.extract()[0]["n_voxels"])

    def test_insufficient_voxel_count_is_flagged(self):
        row = self.extract(settings=ExtractionSettings(min_voxels=500))[0]
        self.assertIsNone(row["intensity"])
        self.assertEqual(row["raw_core_median"], 100.)
        self.assertIn("insufficient_core_voxels", row["qc_reason"])

    def test_insufficient_fraction_is_flagged(self):
        row = self.extract(settings=ExtractionSettings(csf_clearance_mm=2., min_voxels=1, min_retained_fraction=.9))[0]
        self.assertIsNone(row["intensity"])
        self.assertIn("insufficient_core_retention", row["qc_reason"])

    def test_missing_region_is_flagged(self):
        rows = extract_regional_medians({"T1": self.save(self.first)}, self.save(self.seg),
                                       label_pairs={"missing": (17, 53)})
        self.assertEqual(rows[0]["n_voxels"], 0)
        self.assertIsNone(rows[0]["intensity"])
        self.assertIn("missing_label", rows[0]["qc_reason"])

    def test_missing_csf_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "CSF"):
            self.extract(seg=np.full(self.seg.shape, 1006, dtype=np.int16))

    def test_noninteger_segmentation_is_rejected(self):
        seg = self.seg.astype(np.float32)
        seg[3, 3, 3] = 1006.5
        with self.assertRaisesRegex(ValueError, "integer labels"):
            self.extract(seg=seg)

    def test_mismatched_geometry_is_rejected(self):
        affine = np.eye(4)
        affine[0, 3] = 2
        with self.assertRaisesRegex(ValueError, "geometry differs"):
            extract_regional_medians({"T1": self.save(self.first, affine)}, self.save(self.seg))

    def test_sheared_geometry_is_rejected(self):
        affine = np.eye(4)
        affine[0, 1] = .2
        with self.assertRaisesRegex(ValueError, "Sheared"):
            self.extract(affine=affine)

    def test_four_dimensional_images_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "3D"):
            extract_regional_medians({"T1": self.save(self.first[..., None])}, self.save(self.seg))

    def test_all_region_example_cli_and_input_immutability(self):
        example_path = Path(__file__).resolve().parents[1] / "examples" / "make_synthetic_images.py"
        spec = importlib.util.spec_from_file_location("synthetic_cube_example", example_path)
        example = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(example)
        first, second, seg = example.make_example(self.root / "cubes")
        before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (first, second, seg)}
        rows = extract_regional_medians({"T1": first, "FLAIR": second}, seg)
        self.assertEqual(len(rows), 72)
        self.assertTrue(all(row["adequate_core"] and row["n_voxels"] == 432 for row in rows))
        one = calculate_wslr({row["region"]: row["intensity"] for row in rows if row["sequence"] == "T1"})
        two = calculate_wslr({row["region"]: row["intensity"] for row in rows if row["sequence"] == "FLAIR"})
        for key in one:
            self.assertAlmostEqual(one[key], two[key], places=12)
        prefix = self.root / "local_results" / "SYNTHETIC_CUBES"
        with contextlib.redirect_stdout(io.StringIO()):
            status = main(["images", "--image", f"T1={first}", "--image", f"FLAIR={second}",
                           "--segmentation", str(seg), "--scan-id", "SYNTHETIC_CUBES", "--output-prefix", str(prefix)])
        self.assertEqual(status, 0)
        report = json.loads(Path(str(prefix) + "_qc.json").read_text())
        self.assertTrue(report["all_profiles_ok"])
        self.assertFalse(report["segmentation_performed"])
        self.assertTrue(report["anatomical_qc_required"])
        self.assertEqual(before, {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in before})


if __name__ == "__main__":
    unittest.main()
