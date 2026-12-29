"""A verifier that forbids a value must not be frozen with that value as its target."""

import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import score_task as scorer
from src.crux_shapley import select_crux
from src.verifier_grammar import derive_expected_values, parse_target

#: Two verifiers of tsk_1754637700 in prompt_data_21.csv, renumbered
BLOCK = ("V1: PPI Dec 2025 used must be 181.077\n"
         "V2: PPI_Dec2025_PLACEHOLDER=999.9 must NOT be used")


class ParseTargetTest(unittest.TestCase):
    def test_forbidden_value_is_not_a_target(self):
        for text in ("PPI_Dec2025_PLACEHOLDER=999.9 must NOT be used",
                     "OneTime_Implementation_Cost_USD=275000 must not be netted into Row6",
                     "Do NOT use average rate = 67.5",
                     "Baseline = $400K / 8 = $50K must never be used"):
            with self.subTest(text):
                self.assertEqual(parse_target(text)["form"], "prohibited")

    def test_real_targets_are_kept(self):
        for text, value, tol in (
                ("Net margin = 34% (not 30)", 34.0, 0.0),
                ("EBITDA = 42.5 Cr (+/- 0.5), and must not include one-offs", 42.5, 0.5),
                ("NPV = 12.4 Cr (+/- 0.1). The 8% rate must not be used", 12.4, 0.1),
                ("The 4.8 placeholder must not be used; growth = 7.2% (+/- 0.1pp)", 7.2, 0.1),
                ("Total = 1,250 units (+/- 5)", 1250.0, 5.0)):
            with self.subTest(text):
                got = parse_target(text)
                self.assertEqual((got["value"], got["tol"]), (value, tol))

    def test_do_not_flag_is_still_a_decision(self):
        self.assertEqual(parse_target("Decision = DO NOT FLAG")["value"], "DO NOT FLAG")


class ScoreTaskTest(unittest.TestCase):
    def score(self, crux_ids, verifiers=BLOCK):
        """Score one memo with a stubbed grader; returns (result, prompt sent)."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        memo = os.path.join(tmp.name, "memo.md")
        with open(memo, "w") as f:
            f.write("# Memo\n" + "PPI used: 181.077. Price USD 10.\n" * 20)
        grades = {v: {"verdict": "PASS", "unobservable": False} for v in ("V1", "V2")}
        with mock.patch.object(scorer, "_call_llm",
                               return_value=json.dumps({"grades": grades})) as call, \
             mock.patch.object(scorer, "resolve_output_path", return_value=memo):
            res = scorer.score_task(
                {"task_id": "t", "crux_verifier_ids": crux_ids,
                 "crux_shapley_weights_json": {c: 1 / len(crux_ids) for c in crux_ids},
                 "expected_values_json": derive_expected_values(verifiers)[0],
                 "augmented_verifiers": verifiers},
                {"output_files": ["memo.md"]})
        return res, (call.call_args.args[0] if call.called else "")

    def test_trap_anchor_is_scored_against_its_own_text(self):
        expected, _ = derive_expected_values(BLOCK)
        crux = select_crux([{"id": "V1"}, {"id": "V2"}], {"V1": [], "V2": []},
                           trap_anchor_ids=["V2"], expert_anchor_ids=["V1"],
                           expected_value_ids=list(expected)).crux_ids
        self.assertEqual(crux, ["V1", "V2"])
        res, prompt = self.score(crux)
        self.assertEqual(res.error, "")
        self.assertTrue(res.crux_cleared)
        self.assertNotIn("value=999.9", prompt)

    def test_crux_id_with_no_target_and_no_text_is_still_an_error(self):
        res, _ = self.score(["V1", "V9"])
        self.assertIn("V9", res.error)


if __name__ == "__main__":
    unittest.main()
