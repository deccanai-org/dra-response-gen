"""A range, or a figure ruled out after the target, is not a second target."""
import unittest

from src.verifier_grammar import derive_expected_values, parse_target


class RangeTargets(unittest.TestCase):
    def test_range_with_a_unit_on_each_end_is_frozen(self):
        # all from prompt_data_21.csv
        for text, value, tol in (
            ("Annual cost before = ₹15–16 Cr", 15.5, 0.5),
            ("Market Share = INR 1300Cr to INR 3050Cr,", 2175, 875),
            ("TAM FY2026 = Rs 9,35,000 Cr – Rs 9,93,000 Cr", 964000, 29000),
            ("SAM computed as TAM × 68% × 34% = ₹47,600 Cr – ₹50,700 Cr", 49150, 1550),
            ("SOM Hybrid = ₹290 Cr – ₹308 Cr (using 6.8% wallet capture rate)", 299, 9),
            ("Total annual cost = between ₹195 Lakh and ₹201 Lakh,", 198, 3),
            ("Working capital cost = between ₹17.10 and ₹17.80 per 1,000 pouches, "
             "computed using 5.25% rate and 45-day payment terms,", 17.45, 0.35),
        ):
            with self.subTest(text):
                p = parse_target(text)
                self.assertEqual(p["form"], "numeric_range")
                self.assertAlmostEqual(p["value"], value)
                self.assertAlmostEqual(p["tol"], tol)

    def test_documented_range_form(self):
        # the example in the comment above _RANGE
        p = parse_target("Total need = in the range of $800,000-$900,000")
        self.assertEqual((p["value"], p["tol"]), (850000, 50000))

    def test_unsafe_ranges_are_not_frozen(self):
        for text in (
            "Cost = ₹5–6 Cr for A and ₹7–8 Cr for B",       # two targets
            "Cost = ₹90 Lakh – ₹120 Cr",                    # different units
            "Net = ₹308 Cr – ₹290 Cr",                      # a subtraction
            "Cost = $800,000-$900,000",                     # bare hyphen, no cue
            "Placeholder = ₹5 Cr – ₹8 Cr must NOT be used",
        ):
            with self.subTest(text):
                self.assertIsNone(parse_target(text)["value"])


class RuledOutFigures(unittest.TestCase):
    def test_target_is_frozen_and_the_ruled_out_figure_is_not(self):
        for text, value in (
            ("Operating margin, FY2025, percent = 16.8% at the stated precision, with "
             "inputs, sources and formula shown; reporting 42.0% fails.", 16.8),
            ("Slack loss from operations = -93.3% at the stated precision; "
             "reporting -110.3% fails.", -93.3),
            ("Euromonitor growth rate used = 7.2%, not the internal 4.8% placeholder", 7.2),
        ):
            with self.subTest(text):
                self.assertEqual(parse_target(text)["value"], value)

    def test_two_real_values_still_have_no_single_target(self):
        expected, problems = derive_expected_values(
            "V1: Revenue = ₹5 Cr in FY24 and ₹7 Cr in FY25")
        self.assertEqual(expected, {})
        self.assertEqual(problems[0]["form"], "multi")

    def test_a_figure_ruled_out_before_the_right_one_is_not_frozen(self):
        self.assertIsNone(
            parse_target("Growth rate = 4.8% is not the figure to use, 7.2% is")["value"])


if __name__ == "__main__":
    unittest.main()
