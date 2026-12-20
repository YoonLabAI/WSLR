import math
import unittest

from wslr import calculate_wslr, score_profile, DK34_REFERENCE, DK36_REFERENCE, DK36_TARGETS, DK36_LABELS


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.values = {"A": 100., "B": 200., "C": 400., "D": 800.}
        self.refs = ("A", "B", "C")
        self.targets = ("A", "B", "C", "D")

    def scores(self, values=None, **kwargs):
        return calculate_wslr(self.values if values is None else values, reference_regions=self.refs,
                               target_regions=self.targets, **kwargs)

    def test_hand_calculation(self):
        actual = self.scores()
        self.assertAlmostEqual(actual["A"], math.log(100) - (math.log(200) + math.log(400)) / 2)
        self.assertAlmostEqual(actual["B"], 0)
        self.assertAlmostEqual(actual["D"], math.log(4))

    def test_target_excluded_from_reference(self):
        one = score_profile(self.values, reference_regions=self.refs, target_regions=("A",)).measurements[0]
        two = score_profile({**self.values, "A": 100000}, reference_regions=self.refs, target_regions=("A",)).measurements[0]
        self.assertEqual(one.reference_log_median, two.reference_log_median)
        self.assertEqual(one.reference_count, 2)

    def test_nonreference_target_uses_full_reference(self):
        row = score_profile(self.values, reference_regions=self.refs, target_regions=("D",)).measurements[0]
        self.assertEqual(row.reference_count, 3)
        self.assertAlmostEqual(row.reference_center, 200)

    def test_even_count_median_is_in_log_space(self):
        row = score_profile({**self.values, "E": 1600}, reference_regions=self.targets, target_regions=("E",)).measurements[0]
        self.assertAlmostEqual(row.reference_center, math.sqrt(200 * 400))
        self.assertNotAlmostEqual(row.reference_center, 300)

    def test_multiplicative_invariance(self):
        baseline = self.scores()
        for gain in (1e-6, .15, 3, 8, 1e6):
            actual = self.scores({key: gain * value for key, value in self.values.items()})
            for key in actual:
                self.assertAlmostEqual(actual[key], baseline[key], places=12)

    def test_additive_offset_is_not_cancelled(self):
        shifted = self.scores({key: value + 50 for key, value in self.values.items()})
        self.assertNotAlmostEqual(self.scores()["D"], shifted["D"])

    def test_identical_values_are_zero(self):
        result = self.scores(dict.fromkeys(self.targets, 12.))
        self.assertTrue(all(value == 0 for value in result.values()))

    def test_reference_order_does_not_change_scores(self):
        result = calculate_wslr(self.values, reference_regions=self.refs[::-1], target_regions=self.targets)
        self.assertEqual(result, self.scores())

    def test_extra_nonreference_region_does_not_change_scores(self):
        self.assertEqual(self.scores({**self.values, "EXTRA": 100000}), self.scores())

    def test_incomplete_reference_fails_entire_profile(self):
        profile = score_profile({"A": 100, "C": 400, "D": 800}, reference_regions=self.refs, target_regions=self.targets)
        self.assertFalse(profile.valid_reference)
        self.assertTrue(all(row.wslr is None and row.status == "incomplete_reference" for row in profile.measurements))

    def test_invalid_reference_values(self):
        for value in (0, -1, float("nan"), float("inf"), -float("inf"), None, True, "100"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.scores({**self.values, "B": value})

    def test_missing_optional_target_does_not_invalidate_reference(self):
        profile = score_profile({k: v for k, v in self.values.items() if k != "D"}, reference_regions=self.refs, target_regions=self.targets)
        self.assertTrue(profile.valid_reference)
        self.assertFalse(profile.ok)
        self.assertTrue(all(row.status == "ok" for row in profile.measurements[:-1]))
        self.assertEqual(profile.measurements[-1].status, "missing_target")

    def test_invalid_optional_target_is_reported(self):
        profile = score_profile({**self.values, "D": -1}, reference_regions=self.refs, target_regions=self.targets)
        self.assertEqual(profile.measurements[-1].status, "invalid_target")
        with self.assertRaises(ValueError):
            self.scores({**self.values, "D": -1})

    def test_invalid_panel_definitions(self):
        for refs, targets in [((), self.targets), (("A",), self.targets), (("A", "A"), self.targets),
                              ("ABC", self.targets), (("A", ""), self.targets), (self.refs, ()),
                              (self.refs, ("A", "A")), (self.refs, "A"), (None, self.targets)]:
            with self.subTest(refs=refs, targets=targets):
                with self.assertRaises(ValueError):
                    calculate_wslr(self.values, reference_regions=refs, target_regions=targets)

    def test_default_panel_membership(self):
        self.assertEqual(len(DK34_REFERENCE), 34)
        self.assertEqual(len(DK36_TARGETS), 36)
        self.assertEqual(DK36_REFERENCE, DK36_TARGETS)
        self.assertIn("hippocampus", DK36_REFERENCE)
        self.assertIn("amygdala", DK36_REFERENCE)
        self.assertNotIn("hippocampus", DK34_REFERENCE)
        self.assertNotIn("amygdala", DK34_REFERENCE)
        self.assertEqual(DK36_LABELS["ctx_entorhinal"], (1006, 2006))
        self.assertEqual(DK36_LABELS["hippocampus"], (17, 53))

    def test_default_reference_counts_and_natural_log(self):
        profile = score_profile(dict.fromkeys(DK36_TARGETS, 100.))
        self.assertTrue(profile.ok)
        for row in profile.measurements:
            self.assertEqual(row.reference_count, 35)
            self.assertEqual(row.wslr, 0.)

    def test_default_requires_hippocampus_and_amygdala(self):
        for name in ("hippocampus", "amygdala"):
            values = dict.fromkeys(DK36_REFERENCE, 100.)
            del values[name]
            profile = score_profile(values)
            self.assertFalse(profile.valid_reference)
            self.assertTrue(all(row.wslr is None for row in profile.measurements))

    def test_default_all36_matches_independent_formula(self):
        from statistics import median
        values = {name: 10. + i * i for i, name in enumerate(DK36_REFERENCE)}
        actual = calculate_wslr(values)
        for name in DK36_TARGETS:
            expected = math.log(values[name]) - median(math.log(values[r]) for r in DK36_REFERENCE if r != name)
            self.assertAlmostEqual(actual[name], expected, places=12)

    def test_as_dict_contains_audit_fields(self):
        row = score_profile(self.values, reference_regions=self.refs, target_regions=("D",)).measurements[0].as_dict()
        self.assertEqual(row["status"], "ok")
        self.assertIn("reference_log_median", row)


if __name__ == "__main__":
    unittest.main()
