"""Evaluate a whole-dialogue price-presence feature without exposing outer folds."""

import argparse
from itertools import combinations
import json
from pathlib import Path
import re
import time

from joblib import dump, load
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from avito_baseline import render_predictions
from avito_baseline_calibration import (
    fit_gate, make_matrix, output, read_files, thresholds, updated_tops,
)
from avito_candidates import NUMBER_RE
from avito_data import load_rows, score


NON_TEXT_SPACE = re.compile(r"\s+")


def masked_messages(row):
    buyer, seller, dialogue = [], [], []
    for message in row["payload"]:
        raw = NUMBER_RE.sub(" сумма ", message["text"].casefold())
        text = NON_TEXT_SPACE.sub(" ", raw).strip()
        if message["side"]:
            seller.append(text)
            dialogue.append("smsg " + text)
        else:
            buyer.append(text)
            dialogue.append("bmsg " + text)
    vertical = "vertical_" + row["vertical"].casefold()
    return (
        vertical + " bmsg " + " bmsg ".join(buyer),
        vertical + " smsg " + " smsg ".join(seller),
        vertical + " " + " ".join(dialogue),
    )


def sparse_dialogues(rows):
    texts = list(zip(*(masked_messages(row) for row in rows), strict=True))
    designs = (("char_wb", (3, 5), 2 ** 17), ("char_wb", (3, 5), 2 ** 16), ("word", (1, 2), 2 ** 16))
    columns = []
    for (kind, span, dimensions), samples in zip(designs, texts, strict=True):
        vectorizer = HashingVectorizer(
            analyzer=kind, ngram_range=span, n_features=dimensions,
            alternate_sign=False, norm=None, dtype=np.float32,
        )
        columns.append(vectorizer.transform(samples))
    return hstack(columns, format="csr")


def fit_presence(features, labels):
    model = make_pipeline(
        TfidfTransformer(sublinear_tf=True),
        LogisticRegression(C=1.0, solver="liblinear", max_iter=120, random_state=42),
    )
    model.fit(features, labels)
    return model


def gate_prediction(tops, features, one_feature, model, ids):
    matrix = np.column_stack((features, one_feature))
    return updated_tops(tops, ids, model.predict_proba(matrix)[:, 1])


def evaluate(rows, tops, ranked, path, started):
    groups = np.asarray([tops[row["row_id"]]["fold"] for row in rows])
    folds = sorted(set(groups))
    if len(folds) < 3 or min(folds) < 0:
        raise ValueError("Nested presence calibration requires at least three held-out folds.")
    labels = np.asarray([row["target"] != "NONE" for row in rows])
    raw = sparse_dialogues(rows)
    print(json.dumps({"dialogues": len(rows), "sparse_nonzero": raw.nnz, "feature_seconds": time.monotonic() - started}), flush=True)
    eligible, ids, matrix = make_matrix(rows, tops, ranked)
    row_positions = {row["row_id"]: index for index, row in enumerate(rows)}
    positions = np.asarray([row_positions[row_id] for row_id in ids])
    eligible_folds = groups[positions]
    nested_predictions = {fold: np.full(len(rows), np.nan) for fold in folds}
    oof_presence = np.full(len(rows), np.nan)
    for first, second in combinations(folds, 2):
        training = (groups != first) & (groups != second)
        model = fit_presence(raw[training], labels[training])
        for outer, inner in ((first, second), (second, first)):
            inner_rows = groups == inner
            nested_predictions[outer][inner_rows] = model.predict_proba(raw[inner_rows])[:, 1]
    print(json.dumps({"nested_presence_seconds": time.monotonic() - started}), flush=True)
    compiled = {"global": [], "vertical": []}
    cross_fitted = {}
    for outer in folds:
        train = groups != outer
        held = eligible_folds == outer
        training = [row for row, keep in zip(rows, train, strict=True) if keep]
        dev = [row for row, keep in zip(rows, train, strict=True) if not keep]
        presence_model = fit_presence(raw[train], labels[train])
        held_presence = presence_model.predict_proba(raw[~train])[:, 1]
        oof_presence[~train] = held_presence
        nested = nested_predictions[outer].copy()
        nested[~train] = held_presence
        controls = np.column_stack((matrix[~held], nested[positions[~held]]))
        gate = fit_gate([row for row, keep in zip(eligible, held, strict=True) if not keep], tops, controls)
        fold_tops = gate_prediction(tops, matrix, nested[positions], gate, ids)
        minimum = thresholds(training, fold_tops)
        cross_fitted[int(outer)] = minimum
        compiled["global"].extend(render_predictions(dev, fold_tops, lambda row: minimum["global"]))
        compiled["vertical"].extend(render_predictions(dev, fold_tops, lambda row: minimum["vertical"][row["vertical"]]))
    results = {}
    for variant, predictions in compiled.items():
        predictions.sort(key=lambda row: row["row_id"])
        predicted = {row["row_id"]: row["target_price"] for row in predictions}
        results[variant] = score(rows, [predicted[row["row_id"]] for row in rows])
    best = max(results, key=lambda variant: results[variant]["macro_f1"])
    output(path, compiled[best])
    gate = fit_gate(eligible, tops, np.column_stack((matrix, oof_presence[positions])))
    joined = gate_prediction(tops, matrix, oof_presence[positions], gate, ids)
    minimum = thresholds(rows, joined)
    presence_model = fit_presence(raw, labels)
    dump({"presence": presence_model, "gate": gate, "thresholds": minimum, "selection": best}, path / "gate_with_presence.joblib")
    results.update({"selected": best, "cross_fitted_thresholds": cross_fitted, "final_thresholds": minimum, "seconds": time.monotonic() - started})
    (path / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False), flush=True)


def predict(rows, tops, ranked, path, fitted):
    artifact = load(fitted)
    _, ids, matrix = make_matrix(rows, tops, ranked)
    if len(ids):
        row_index = {row["row_id"]: index for index, row in enumerate(rows)}
        probs = artifact["presence"].predict_proba(sparse_dialogues(rows))[:, 1]
        joined = gate_prediction(tops, matrix, probs[[row_index[row_id] for row_id in ids]], artifact["gate"], ids)
    else:
        joined = tops
    minimum = artifact["thresholds"]
    threshold = (lambda row: minimum["global"]) if artifact["selection"] == "global" else (lambda row: minimum["vertical"][row["vertical"]])
    output(path, render_predictions(rows, joined, threshold))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fitted", type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    tops, ranked = read_files(args.predictions)
    rows = [row for row in load_rows(args.data) if row["row_id"] in tops]
    if len(rows) != len(tops) or any(row["chat_id"] != tops[row["row_id"]]["chat_id"] for row in rows):
        raise ValueError("The CatBoost predictions do not match the supplied rows.")
    if args.fitted:
        predict(rows, tops, ranked, args.output, args.fitted)
    else:
        evaluate(rows, tops, ranked, args.output, start)


if __name__ == "__main__":
    main()
