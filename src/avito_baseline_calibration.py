"""Cross-fitted confidence calibration for the top CatBoost price candidate."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re

from joblib import dump, load
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from avito_baseline import CONTEXT, context_indicators, optimal_threshold, render_predictions
from avito_data import load_rows, score


VERTICALS = ("Goods", "Transport", "Realty", "Services")
MONEY_FORMAT = re.compile(r"₽|\$|€|\b(?:р|руб\w*|тыс\w*|млн|миллион\w*|тр|[кk])\b", re.I)


def logit(value):
    value = min(1 - 1e-6, max(1e-6, value))
    return math.log(value / (1 - value))


def read_files(directory):
    directory = Path(directory)
    with (directory / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        top = {}
        for row in csv.DictReader(stream):
            row["row_id"] = int(row["row_id"])
            row["fold"] = int(row["fold"])
            row["confidence"] = float(row["confidence"])
            top[row["row_id"]] = row
    ranked = defaultdict(list)
    with (directory / "candidates.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            ranked[int(row["row_id"])].append((int(row["rank"]), row["target_price"], float(row["confidence"])))
    return top, ranked


def aggregate_context(texts):
    hits = {label: 0 for label in CONTEXT}
    for text in texts:
        for label, present in context_indicators(text):
            hits[label] += present
    return [math.log1p(count) for count in hits.values()]


def confidence_features(row, top, ranked):
    text = top["top_text"]
    best = top["confidence"]
    alternates = [(candidate, probability) for _, candidate, probability in ranked if candidate != text]
    second = max((probability for _, probability in alternates), default=0.0)
    related = max((probability for candidate, probability in alternates if candidate in text or text in candidate), default=0.0)
    independent = max((probability for candidate, probability in alternates if candidate not in text and text not in candidate), default=0.0)
    buyer = [message["text"] for message in row["payload"] if not message["side"]]
    seller = [message["text"] for message in row["payload"] if message["side"]]
    left, right = [], []
    for utterance in buyer:
        for match in re.finditer(re.escape(text), utterance):
            left.append(utterance[max(0, match.start() - 40):match.start()])
            right.append(utterance[match.end():match.end() + 40])
    margin = min(14, logit(best) - logit(second))
    explicit = int(bool(MONEY_FORMAT.search(text)))
    features = [
        logit(best), margin, logit(related), logit(independent), math.log1p(len(ranked)),
        math.log1p(sum(probability for _, probability in alternates)), math.log1p(len(text)),
        explicit, int(text.isdecimal()), int(text.endswith(".")), int("," in text or "." in text),
        math.log1p(len(left)), math.log1p(len(buyer)), math.log1p(len(seller)),
        math.log1p(sum(len(utterance) for utterance in buyer)), int(any(text in utterance for utterance in seller)),
    ]
    for vertical in VERTICALS:
        active = int(row["vertical"] == vertical)
        features.extend((active, active * logit(best), active * margin, active * explicit))
    for contexts in (buyer, left, right):
        features.extend(aggregate_context(contexts))
    return features


def make_matrix(rows, tops, ranked):
    eligible = [row for row in rows if tops[row["row_id"]]["top_text"] != "NONE"]
    matrix = np.asarray([confidence_features(row, tops[row["row_id"]], ranked[row["row_id"]]) for row in eligible], dtype=np.float32)
    row_ids = [row["row_id"] for row in eligible]
    return eligible, row_ids, matrix


def fit_gate(rows, tops, matrix):
    labels = [int(row["target"] == tops[row["row_id"]]["top_text"]) for row in rows]
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.04, max_iter=300))
    model.fit(matrix, labels)
    return model


def thresholds(rows, tops):
    return {
        "global": optimal_threshold(rows, tops),
        "vertical": {vertical: optimal_threshold([row for row in rows if row["vertical"] == vertical], tops) for vertical in VERTICALS},
    }


def updated_tops(tops, ids, scores):
    return {**tops, **{row_id: {**tops[row_id], "confidence": float(probability)} for row_id, probability in zip(ids, scores, strict=True)}}


def output(path, predictions):
    path.mkdir(parents=True, exist_ok=True)
    with (path / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["row_id", "chat_id", "vertical", "target_price", "confidence", "top_text", "fold"])
        writer.writeheader()
        writer.writerows(predictions)


def evaluate(rows, tops, ranked, path):
    eligible, ids, matrix = make_matrix(rows, tops, ranked)
    groups = np.asarray([tops[row_id]["fold"] for row_id in ids])
    folds = sorted(set(groups))
    if len(folds) < 2 or min(folds) < 0:
        raise ValueError("Calibration requires predictions on multiple held-out training folds.")
    predictions = {"global": [], "vertical": []}
    fitted_thresholds = {}
    for fold in folds:
        held = groups == fold
        calibration = [row for row in rows if tops[row["row_id"]]["fold"] != fold]
        evaluation = [row for row in rows if tops[row["row_id"]]["fold"] == fold]
        fold_model = fit_gate([row for row, use in zip(eligible, held, strict=True) if not use], tops, matrix[~held])
        fold_tops = updated_tops(tops, ids, fold_model.predict_proba(matrix)[:, 1])
        minimums = thresholds(calibration, fold_tops)
        fitted_thresholds[int(fold)] = minimums
        predictions["global"].extend(render_predictions(evaluation, fold_tops, lambda row: minimums["global"]))
        predictions["vertical"].extend(render_predictions(evaluation, fold_tops, lambda row: minimums["vertical"][row["vertical"]]))
    reports = {"original": score(rows, [tops[row["row_id"]]["target_price"] for row in rows])}
    for variant, values in predictions.items():
        mapped = {entry["row_id"]: entry["target_price"] for entry in values}
        reports[variant] = score(rows, [mapped[row["row_id"]] for row in rows])
    selection = max(predictions, key=lambda name: reports[name]["macro_f1"])
    final = fit_gate(eligible, tops, matrix)
    calibration = thresholds(rows, updated_tops(tops, ids, final.predict_proba(matrix)[:, 1]))
    output(path, sorted(predictions[selection], key=lambda record: record["row_id"]))
    dump({"model": final, "thresholds": calibration, "selection": selection}, path / "gate.joblib")
    reports.update({"selected": selection, "cross_fitted_thresholds": fitted_thresholds, "final_thresholds": calibration})
    (path / "metrics.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(reports, ensure_ascii=False))


def predict(rows, tops, ranked, path, fitted):
    _, ids, matrix = make_matrix(rows, tops, ranked)
    artifact = load(fitted)
    scores = artifact["model"].predict_proba(matrix)[:, 1] if len(ids) else []
    calibrated = updated_tops(tops, ids, scores)
    minimums = artifact["thresholds"]
    threshold = (lambda row: minimums["global"]) if artifact["selection"] == "global" else (lambda row: minimums["vertical"][row["vertical"]])
    output(path, render_predictions(rows, calibrated, threshold))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--predictions", required=True, help="CatBoost directory containing predictions.csv and candidates.csv")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fitted", type=Path, help="Use a saved gate.joblib instead of fitting with held-out train predictions")
    args = parser.parse_args()
    tops, ranked = read_files(args.predictions)
    rows = [row for row in load_rows(args.data) if row["row_id"] in tops]
    if len(rows) != len(tops) or any(row["chat_id"] != tops[row["row_id"]]["chat_id"] for row in rows):
        raise ValueError("The CatBoost predictions do not match the supplied rows.")
    if args.fitted:
        predict(rows, tops, ranked, args.output, args.fitted)
    else:
        evaluate(rows, tops, ranked, args.output)


if __name__ == "__main__":
    main()
