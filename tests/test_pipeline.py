"""Small checks using invented dialogue snippets only."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from avito_data import check_buyer_surfaces, check_folds, score, validate_answer, write_answer
from avito_candidates import candidates
from run_best import read_aligned


def row(i, vertical="Goods", target="12,5к"):
    return {"row_id": i, "chat_id": str(i), "vertical": vertical, "target": target,
            "payload": [{"side": True, "text": "Цена 15000"},
                        {"side": False, "text": f"За {target} заберу"}]}


class PipelineTests(unittest.TestCase):
    def test_candidate_surface(self):
        text = "За 12,5к заберу"
        self.assertIn("12,5к", [text[c.start:c.end] for c in candidates(text)])

    def test_reject_seller_price(self):
        with self.assertRaises(ValueError):
            check_buyer_surfaces([row(0)], ["15000"])

    def test_exact_metric(self):
        rows = [row(i, v) for i, v in enumerate(("Goods", "Transport", "Realty", "Services"))]
        self.assertEqual(score(rows, ["12,5к"] * 4)["macro_f1"], 1)
        self.assertEqual(score(rows, ["12500"] * 4)["macro_f1"], 0)

    def test_answer_format(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "answer.csv"
            write_answer([row(0)], ["12,5к"], path)
            self.assertEqual(validate_answer([row(0)], path, require_buyer_surfaces=True), 1)
            self.assertEqual(path.read_text(encoding="utf-8").splitlines()[0], "chat_id,target_price")

    def test_prediction_alignment(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "predictions.csv"
            with path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["row_id", "chat_id", "vertical", "target_price"])
                writer.writerow([0, "wrong-id", "Goods", "12,5к"])
            with self.assertRaises(ValueError):
                read_aligned(path, [row(0)])

    def test_fold_duplicate(self):
        rows = [row(i, target=str(1000 + i)) for i in range(6)]
        rows[5]["payload"] = rows[0]["payload"]
        with self.assertRaises(ValueError):
            check_folds(rows, {i: i % 5 if i != 5 else 1 for i in range(6)})


if __name__ == "__main__":
    unittest.main()
