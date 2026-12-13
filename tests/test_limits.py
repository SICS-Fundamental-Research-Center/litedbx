"""SemBench limits apply to the assembled answer, never the filter branch."""

import unittest
from io import StringIO

import pandas as pd

from workloads.scenarios import animals, medical, movie


class LimitTests(unittest.TestCase):
    def test_first_k_against_full_gold(self):
        for scenario, name, col, k in (
            (movie, "Q1", "reviewId", 5),
            (movie, "Q2", "reviewId", 5),
            (medical, "Q3", "patient_id", 5),
            (medical, "Q8", "patient_id", 100),
        ):
            with self.subTest(scenario=scenario.__name__, query=name):
                query = scenario.SEM_QUERIES[name]
                gold = pd.DataFrame({col: range(2 * k)}).to_csv(index=False)
                rows = pd.DataFrame({col: [*range(k, 2 * k), -1]})
                answer = query.assembler({name: rows})
                self.assertEqual(list(answer[col]), list(range(k, 2 * k)))
                self.assertEqual(len(rows), k + 1)
                score = query.evaluator(answer, StringIO(gold))
                self.assertEqual(score["f1"], 1)

    def test_limit_precedes_deduplication(self):
        rows = pd.DataFrame({"reviewId": [0, 0, 2, -1, -2, 4]})
        gold = StringIO("reviewId\n0\n1\n2\n3\n4\n5\n")
        score = movie.Q1.evaluator(movie.Q1.assembler({"Q1": rows}), gold)
        self.assertEqual(score["precision"], 2 / 4)
        self.assertEqual(score["recall"], 2 / 5)

    def test_unlimited_branches(self):
        rows = pd.DataFrame({"patient_id": range(9)})
        self.assertEqual(len(medical.Q1.assembler({"Q1": rows})), 9)
        reviews = rows.rename(columns={"patient_id": "reviewId"})
        count = movie.Q3.assembler({"Q3": reviews})
        self.assertEqual(count["positive_review_cnt"].iloc[0], 9)

    def test_prefix_uses_all_valid_hits_and_tied_winners(self):
        gold = pd.DataFrame({"patient_id": range(20)})
        self.assertEqual(medical.Q3.evaluator(gold.tail(5), gold)["f1"], 1)
        media = pd.DataFrame({"City": ["A", "B", "B", "A", "C"]})
        for city in ("A", "B", "C"):
            answer = pd.DataFrame({"City": [city]})
            self.assertEqual(
                animals.Q3.evaluator(answer, media)["f1"], float(city != "C")
            )
