from contextlib import redirect_stdout, redirect_stderr
import csv
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

import wslr
from wslr.cli import main

ROOT = Path(__file__).resolve().parents[1]


class StandaloneChecks(unittest.TestCase):
    def run_cli(self, *args):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return main(list(map(str, args)))

    def test_region_template_matches_labels(self):
        with (ROOT / "examples/regions.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 36)
        self.assertEqual({r["region"]: (int(r["left_label"]), int(r["right_label"]))
                          for r in rows}, wslr.DK36_LABELS)

    def test_readme_and_notebook_example(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = Path(tmp) / "demo.csv"
            ret = self.run_cli("normalize", "--input", ROOT / "examples/synthetic_medians.csv",
                               "--output", result)
            self.assertEqual(ret, 0)
            with result.open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 72)
            self.assertTrue(all(r["status"] == "ok" and r["reference_count"] == "35" for r in rows))
            f = {r["region"]: float(r["wslr"]) for r in rows if r["sequence"] == "FLAIR"}
            self.assertAlmostEqual(f["ctx_entorhinal"], math.log(.8))
            self.assertAlmostEqual(f["hippocampus"], math.log(1.2))
            self.assertEqual(f["amygdala"], 0)
            self.assertTrue(json.loads(result.with_suffix(".qc.json").read_text())["all_profiles_ok"])

    def test_python_and_csv_scores_agree(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = ROOT / "examples/synthetic_medians.csv"
            output = Path(tmp) / "signals.csv"
            self.assertEqual(self.run_cli("normalize", "--input", source, "--output", output), 0)
            with source.open(newline="") as f:
                data = list(csv.DictReader(f))
            with output.open(newline="") as f:
                results = list(csv.DictReader(f))
            for sequence in ("T1", "FLAIR"):
                profile = {r["region"]: float(r["intensity"]) for r in data
                           if r["sequence"] == sequence}
                scores = wslr.calculate_wslr(profile)
                reported = {r["region"]: float(r["wslr"]) for r in results
                            if r["sequence"] == sequence}
                self.assertEqual(set(scores), set(reported))
                for region, value in scores.items():
                    self.assertAlmostEqual(value, reported[region])

    def test_input_alias_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            original, out = Path(tmp) / "source.csv", Path(tmp) / "alias.csv"
            original.write_bytes((ROOT / "examples/synthetic_medians.csv").read_bytes())
            before = original.read_bytes()
            try:
                out.hardlink_to(original)
            except OSError as exc:
                self.skipTest(str(exc))
            self.assertEqual(self.run_cli("normalize", "--input", original, "--output", out, "--force"), 2)
            self.assertEqual(original.read_bytes(), before)

    def test_unexpected_region_visible_in_qc(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "extra.csv", Path(tmp) / "out.csv"
            src.write_text((ROOT / "examples/synthetic_medians.csv").read_text() +
                           "SYNTHETIC_01,FLAIR,extra,10\n")
            self.assertEqual(self.run_cli("normalize", "--input", src, "--output", out), 0)
            self.assertEqual(json.loads(out.with_suffix(".qc.json").read_text())["ignored_regions"], ["extra"])

    def test_rejects_overlapping_label_groups(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            wslr.extract_regional_medians({"T1": "unused"}, "unused", label_pairs={"one": (17,), "two": (17,)})

    def test_invalid_image_units_and_absent_hemisphere(self):
        try:
            import nibabel as nib
            import numpy as np
            import scipy
        except ImportError:
            self.skipTest("Install the images extra")
        from examples.make_synthetic_images import make_example
        with tempfile.TemporaryDirectory() as tmp:
            t1, flair, segmentation = make_example(tmp)
            seg = nib.load(segmentation)
            labels = np.asarray(seg.dataobj).copy()
            labels[labels == 53] = 24
            incomplete = Path(tmp) / "missing.nii.gz"
            nib.save(nib.Nifti1Image(labels, seg.affine), incomplete)
            out = Path(tmp) / "demo"
            self.assertEqual(self.run_cli("images", "--scan-id", "demo", "--segmentation", incomplete,
                                          "--image", f"T1={t1}", "--output-prefix", out), 0)
            report = json.loads((Path(tmp) / "demo_qc.json").read_text())
            self.assertEqual(report["missing_labels_by_region"], {"hippocampus": [53]})
            image = nib.load(flair)
            image.header.set_xyzt_units("meter")
            wrong = Path(tmp) / "bad_units.nii.gz"
            nib.save(image, wrong)
            with self.assertRaisesRegex(ValueError, "millimeters"):
                wslr.extract_regional_medians({"FLAIR": wrong}, segmentation)
