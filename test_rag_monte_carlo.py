import random
import unittest
from types import SimpleNamespace

import rag_test_2 as rag
from runway_monte_carlo import (
    _sample_path_cash_flows,
    simulate_paths,
)


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=True):
        return list(text) + (["special"] if add_special_tokens else [])


class RetrievalEdgeCases(unittest.TestCase):
    def test_full_parent_passage_survives_child_retrieval(self):
        parent = "P" * 800
        child_doc = SimpleNamespace(page_content="P" * 380, metadata={"parent_text": parent})
        self.assertEqual(rag.full_passage(child_doc), parent)
        self.assertEqual(len(rag.passages_for_prompt([child_doc])[0]), 800)

    def test_legacy_full_text_is_not_clipped_and_duplicates_are_removed(self):
        first = SimpleNamespace(page_content="A" * 800, metadata={})
        duplicate = SimpleNamespace(page_content="A" * 800, metadata={})
        second = SimpleNamespace(page_content="B" * 800, metadata={})
        self.assertEqual(rag.passages_for_prompt([first, duplicate, second]), ["A" * 800, "B" * 800])

    def test_embedding_windows_fit_token_limit_and_cover_tail(self):
        embeddings = SimpleNamespace(
            client=SimpleNamespace(tokenizer=CharacterTokenizer(), max_seq_length=256)
        )
        text = "x" * 800
        windows = rag.embed_windows(text, embeddings)
        self.assertGreater(len(windows), 1)
        self.assertTrue(all(len(window) <= 256 for window in windows))
        self.assertTrue(windows[-1].endswith(text[-100:]))


class MonteCarloEdgeCases(unittest.TestCase):
    def test_resampler_keeps_sampled_days_contiguous(self):
        self.assertEqual(
            _sample_path_cash_flows([[-100, -200]], 5, random.Random(7)),
            [-100, -200, -100, -200, -100],
        )

    def test_zero_balance_is_not_mislabeled_as_negative(self):
        result = simulate_paths(
            start_balance_paise=100,
            horizon_days=1,
            blocks=[[-100]],
            scheduled_events=[],
            essential_events=[],
            num_paths=20,
            seed=3,
        )
        self.assertEqual(result["prob_hit_zero"], 1.0)
        self.assertEqual(result["prob_negative_balance"], 0.0)

    def test_negative_start_is_reported_as_negative(self):
        result = simulate_paths(
            start_balance_paise=-1,
            horizon_days=1,
            blocks=[[0]],
            scheduled_events=[],
            essential_events=[],
            num_paths=5,
            seed=3,
        )
        self.assertEqual(result["prob_negative_balance"], 1.0)

    def test_invalid_path_count_and_horizon_fail_clearly(self):
        params = dict(
            start_balance_paise=0,
            horizon_days=1,
            blocks=[[0]],
            scheduled_events=[],
            essential_events=[],
        )
        with self.assertRaisesRegex(ValueError, "num_paths"):
            simulate_paths(**params, num_paths=0)
        with self.assertRaisesRegex(ValueError, "horizon_days"):
            simulate_paths(**{**params, "horizon_days": -1}, num_paths=1)

    def test_short_history_disables_simulation_instead_of_inventing_risk(self):
        from datetime import date, timedelta

        ledger = rag.ExpenseLedger()
        day = date(2026, 12, 1)
        ledger.add_expense(rag.ExpenseRecord(expense_date=day, amount=125, category="food"))
        ledger.mark_day_accounted(day)
        result = rag.monte_carlo_block(ledger, day, day + timedelta(days=10), 5000)
        self.assertIn("MONTE_CARLO: unavailable", result)
        self.assertNotIn("probability_balance_goes_negative:", result)


if __name__ == "__main__":
    unittest.main()
