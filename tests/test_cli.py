from contextlib import redirect_stdout, redirect_stderr
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from wslr.cli import main


class CLITests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.input = self.root / "synthetic.csv"
        self.output = self.root / "scores.csv"

    def run_cli(self, *arguments):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return main(list(map(str, arguments)))

    def example(self):
        self.assertEqual(self.run_cli("example", "--output", self.input), 0)

    def test_synthetic_example_and_normalization(self):
        self.example()
        self.assertEqual(self.run_cli("normalize", "--input", self.input, "--output", self.output), 0)
        with self.output.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 144)
        self.assertTrue(all(row["status"] == "ok" for row in rows))
        first = {(r["sequence"], r["region"]): float(r["wslr"]) for r in rows if r["scan_id"] == "SYNTHETIC_SCAN_001"}
        for row in rows:
            self.assertAlmostEqual(float(row["wslr"]), first[(row["sequence"], row["region"])], places=12)
        qc = json.loads(self.output.with_suffix(".qc.json").read_text())
        self.assertTrue(qc["all_profiles_ok"])

    def test_output_overwrite_is_explicit(self):
        self.example()
        self.assertEqual(self.run_cli("example", "--output", self.input), 2)
        self.assertEqual(self.run_cli("example", "--output", self.input, "--force"), 0)

    def test_input_cannot_be_overwritten_even_with_force(self):
        self.example()
        before = self.input.read_bytes()
        self.assertEqual(self.run_cli("normalize", "--input", self.input, "--output", self.input, "--force"), 2)
        self.assertEqual(self.input.read_bytes(), before)

    def test_duplicate_rows_rejected(self):
        self.input.write_text("scan_id,sequence,region,intensity\nSYNTHETIC,T1,A,100\nSYNTHETIC,T1,A,200\n")
        self.assertEqual(self.run_cli("normalize", "--input", self.input, "--output", self.output), 2)
        self.assertFalse(self.output.exists())

    def test_missing_reference_is_flagged_and_nonzero_exit(self):
        self.input.write_text("scan_id,sequence,region,intensity\nSYNTHETIC,T1,hippocampus,100\n")
        self.assertEqual(self.run_cli("normalize", "--input", self.input, "--output", self.output), 2)
        with self.output.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 36)
        self.assertTrue(all(not r["wslr"] and r["status"] == "incomplete_reference" for r in rows))

    def test_custom_panel(self):
        panel = self.root / "panel.json"
        panel.write_text(json.dumps(dict(reference_regions=["A", "B"], target_regions=["A", "B", "C"])))
        self.input.write_text("scan_id,sequence,region,intensity\nSYNTHETIC,T1,A,100\nSYNTHETIC,T1,B,200\nSYNTHETIC,T1,C,400\n")
        self.assertEqual(self.run_cli("normalize", "--input", self.input, "--output", self.output, "--panel", panel), 0)

    def test_unknown_panel_fields_rejected(self):
        self.example()
        panel = self.root / "panel.json"
        for configuration in (dict(reference_regions=["A", "B"], target_regions=["A"], fallback=True),
                              ["reference_regions", "target_regions"], None,
                              dict(reference_regions=None, target_regions=["A"])):
            with self.subTest(configuration=configuration):
                panel.write_text(json.dumps(configuration))
                self.assertEqual(self.run_cli("normalize", "--input", self.input, "--output", self.output, "--panel", panel), 2)

    def test_malformed_columns_rejected(self):
        self.input.write_text("wrong,columns\n1,2\n")
        self.assertEqual(self.run_cli("normalize", "--input", self.input, "--output", self.output), 2)

    def test_distinct_outputs_required(self):
        self.example()
        self.assertEqual(self.run_cli("normalize", "--input", self.input, "--output", self.output, "--qc", self.output), 2)

    def test_csv_column_aliases(self):
        self.example()
        data = self.input.read_text().replace("scan_id,sequence,region,intensity", "analysis_id,contrast,roi,signal")
        self.input.write_text(data)
        self.assertEqual(self.run_cli("normalize", "--input", self.input, "--output", self.output,
                                      "--id-column", "analysis_id", "--sequence-column", "contrast",
                                      "--region-column", "roi", "--intensity-column", "signal"), 0)
