import unittest
import pandas as pd
from risk.model import benchmark_quotes, best_quotes, score_portfolio


class Quotes(unittest.TestCase):
    def bench(self, prices):
        quotes = pd.DataFrame({"Layer":["A"]*len(prices), "Carrier":list("XYZ")[:len(prices)],
                               "Quoted premium ($M)":prices})
        indicated = pd.DataFrame({"Layer":["A"], "Indicated premium ($M)":[5.], "Expected loss ($M)":[2.]})
        return benchmark_quotes(quotes, indicated)

    def test_compare_as_numbers(self):
        best = best_quotes(self.bench(["10", "2"]))
        self.assertEqual(best["Carrier"].tolist(), ["Y"])
        self.assertEqual(best["Quoted premium ($M)"].sum(), 2.)

    def test_nonfinite_and_nonpositive_quotes(self):
        bench = self.bench([float("inf"), 0, -1])
        self.assertTrue(best_quotes(bench).empty)
        self.assertTrue(bench["Quote loss ratio"].isna().all())
        self.assertTrue(bench["Quote vs indicated"].isna().all())

    def test_position_not_label(self):
        b = self.bench([4, 2, 2])
        b.index = [9, 9, 9]
        self.assertEqual(best_quotes(b).Carrier.tolist(), ["Y"])

    def test_rejected_upload_row_uses_file_position(self):
        out = score_portfolio(pd.DataFrame({"name":["Bad"]}, index=["abc"]))
        self.assertIn("row 2", out.attrs["skipped"][0])
