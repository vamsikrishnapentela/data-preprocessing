import unittest
import pandas as pd
from expense_analysis import clean_expenses, analyze_expenses

def sample(rows):
    return pd.DataFrame(rows, columns=["Date", "Category", "Description", "Amount", "Payment_Method"])

class TestExpenseCleaning(unittest.TestCase):
    def test_normal_case_removes_duplicate_and_fills_missing_amount(self):
        df = sample([
            ["2026-01-01", " food ", "Meal", 100, "upi"],
            ["2026-01-01", " food ", "Meal", 100, "upi"],
            ["2026-01-02", "Travel", "Bus", None, "cash"],
        ])
        result = clean_expenses(df)
        self.assertEqual(len(result), 2)
        self.assertEqual(result.loc[0, "Category"], "Food")
        self.assertEqual(result.loc[1, "Amount"], 100.0)

    def test_missing_category_is_labelled(self):
        df = sample([["2026-01-01", None, "Item", 50, "cash"]])
        result = clean_expenses(df)
        self.assertEqual(result.loc[0, "Category"], "Uncategorized")

    def test_invalid_date_is_removed(self):
        df = sample([["bad-date", "Food", "Item", 50, "cash"]])
        self.assertEqual(len(clean_expenses(df)), 0)

    def test_negative_amount_is_removed_but_zero_is_valid(self):
        df = sample([
            ["2026-01-01", "Food", "Refund-like invalid entry", -10, "cash"],
            ["2026-01-02", "Food", "Free item", 0, "cash"],
        ])
        result = clean_expenses(df)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.loc[0, "Amount"], 0.0)

    def test_empty_dataset(self):
        df = sample([])
        result = clean_expenses(df)
        totals, stats = analyze_expenses(result)
        self.assertEqual(len(result), 0)
        self.assertEqual(stats["total_expense"], 0.0)
        self.assertTrue(totals.empty)

    def test_missing_required_column_raises_error(self):
        df = pd.DataFrame({"Date": ["2026-01-01"]})
        with self.assertRaises(ValueError):
            clean_expenses(df)

if __name__ == "__main__":
    unittest.main(verbosity=2)
