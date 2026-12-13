"""Combine exact-string price candidates from held-out model predictions."""

import argparse
import csv
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from avito_data import NO_PRICE, N_FOLDS, VERTICALS, load_folds, load_rows, score
from avito_sparse import apply_thresholds, fit_thresholds


METHODS = ("blend", "meta")


@dataclass
class SourceRow:
    chat_id: str
    vertical: str
    output: str
    reported_top: str
    decision_score: float
    scores: dict


def read_source(path, candidate_path):
    records = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for entry in reader:
            row_id = int(entry["row_id"])
            if row_id in records:
                raise ValueError(f"Duplicate row_id in {path.name}")
            prediction = entry["target_price"]
            top = entry.get("top_text") or entry.get("best_candidate") or prediction
            scores = {}
            for candidate in json.loads(entry.get("candidates_json") or entry.get("nbest") or "[]"):
                text = candidate["text"]
                confidence = candidate.get("confidence", candidate.get("score"))
                record_candidate(scores, text, confidence)
            records[row_id] = SourceRow(
                entry["chat_id"], entry["vertical"], prediction, top, float(entry["confidence"]), scores,
            )

    if candidate_path:
        with candidate_path.open(encoding="utf-8-sig", newline="") as stream:
            for entry in csv.DictReader(stream):
                row_id = int(entry["row_id"])
                row = records.get(row_id)
                if row is None or entry["chat_id"] != row.chat_id:
                    raise ValueError(f"Candidate row does not match its prediction in {candidate_path.name}")
                record_candidate(row.scores, entry["target_price"], entry["confidence"])

    for record in records.values():
        if record.reported_top not in record.scores:
            record_candidate(record.scores, record.reported_top, record.decision_score)
        record.scores = dict(sorted(record.scores.items(), key=lambda item: (-item[1], item[0])))
    return records


def record_candidate(scores, text, confidence):
    value = float(confidence)
    if text != NO_PRICE and text.strip() and math.isfinite(value):
        scores[text] = max(scores.get(text, -math.inf), value)


def parse_paths(arguments):
    paths = {}
    for argument in arguments:
        name, separator, path = argument.partition("=")
        if not separator or not name or not path or name in paths:
            raise ValueError("Supply distinct arguments in NAME=PATH format")
        paths[name] = Path(path)
    return paths


def matched_examples(rows, sources):
    row_ids = {row["row_id"]: row for row in rows}
    for records in sources.values():
        for row_id, record in records.items():
            row = row_ids.get(row_id)
            if row is None or (row["chat_id"], row["vertical"]) != (record.chat_id, record.vertical):
                raise ValueError("Source predictions contain an unexpected or misaligned row")
    coverage = {name: len(records) for name, records in sources.items()}
    examples = [
        (row, {name: records[row["row_id"]] for name, records in sources.items()})
        for row in rows
        if all(row["row_id"] in records for records in sources.values())
    ]
    return examples, coverage


def confidence_scale(value, probability_source):
    if probability_source:
        clipped = min(1 - 1e-5, max(1e-5, value))
        return math.log(clipped / (1 - clipped))
    return min(10.0, max(-10.0, value / 5.0))


def source_features(vertical, record, probability_source, decision_evidence):
    if not record.scores:
        return {}
    scaled = {
        text: confidence_scale(value, probability_source)
        for text, value in record.scores.items()
    }
    top, *others = scaled.values()
    gap = top - others[0] if others else 0.0
    features = {
        text: {
            "score": value,
            "top_score": top,
            "gap_to_top": top - value,
            "top_margin": gap,
            "rank_inverse": 1 / rank,
            "is_top": rank == 1,
            "accepted": record.output == text,
            "count": math.log1p(len(scaled)),
            "vertical": vertical,
            f"score_vertical_{vertical}": value,
        }
        for rank, (text, value) in enumerate(scaled.items(), start=1)
    }
    if decision_evidence and record.reported_top in scaled:
        raw_score = scaled[record.reported_top]
        decision = confidence_scale(record.decision_score, probability_source)
        delta = decision - raw_score
        for text in features:
            features[text]["decision_delta"] = delta
            features[text]["decision_support"] = delta if text == record.reported_top else 0.0
    return features


def features_for_examples(examples, probability_sources, decision_evidence):
    prepared = []
    for row, sources in examples:
        individual = {
            name: source_features(row["vertical"], record, probability_sources[name], decision_evidence)
            for name, record in sources.items()
        }
        texts = dict.fromkeys(text for feats in individual.values() for text in feats)
        combined = {}
        for text in texts:
            features = {
                "vertical": row["vertical"],
                "characters": math.log1p(len(text)),
                "digits": len(re.findall(r"\d", text)),
                "words": len(re.findall(r"[^\W\d_]+", text)),
                "sources": sum(text in feats for feats in individual.values()),
                "competing_prefix": any(text != other and other.startswith(text) for other in texts),
                "extends_another": any(text != other and text.startswith(other) for other in texts),
            }
            for name, feats in individual.items():
                if text in feats:
                    features[f"{name}_present"] = True
                    features.update(
                        (f"{name}_{feature}", value)
                        for feature, value in feats[text].items()
                        if feature != "vertical"
                    )
                else:
                    features[f"{name}_present"] = False
            combined[text] = features
        prepared.append((row, individual, combined))
    return prepared


def fit_logistic(observations):
    inputs, labels = zip(*observations, strict=True)
    vectorizer = DictVectorizer()
    matrix = vectorizer.fit_transform(inputs)
    estimator = LogisticRegression(C=0.6, solver="liblinear", max_iter=200, random_state=42)
    estimator.fit(matrix, labels)
    return vectorizer, estimator


def fit_tree(observations):
    inputs, labels = zip(*observations, strict=True)
    vectorizer = DictVectorizer(sparse=False)
    matrix = vectorizer.fit_transform(inputs)
    estimator = HistGradientBoostingClassifier(
        learning_rate=0.06, max_iter=140, max_leaf_nodes=15, min_samples_leaf=35,
        l2_regularization=2.0, early_stopping=False, random_state=42,
    )
    estimator.fit(matrix, labels)
    return vectorizer, estimator


def fit_models(examples, tree_meta=False, decision_evidence=False):
    names = tuple(examples[0][1])
    probability_sources = {
        name: all(
            0.0 <= raw <= 1.0
            for _, sources in examples
            for raw in sources[name].scores.values()
        )
        for name in names
    }
    prepared = features_for_examples(examples, probability_sources, decision_evidence)
    calibrators = {}
    for name in names:
        single = [
            (features, text == row["target"])
            for row, individual, _ in prepared
            for text, features in individual[name].items()
        ]
        calibrators[name] = fit_logistic(single)
    combined = [
        (features, text == row["target"])
        for row, _, meta_features in prepared
        for text, features in meta_features.items()
    ]
    fitted = {
        "names": names, "probability_sources": probability_sources,
        "calibrators": calibrators, "meta": fit_logistic(combined),
        "decision_evidence": decision_evidence,
    }
    if tree_meta:
        fitted["tree"] = fit_tree(combined)
    return fitted


def model_probabilities(model, inputs):
    if not inputs:
        return []
    vectorizer, estimator = model
    return estimator.predict_proba(vectorizer.transform(inputs))[:, 1]


def make_rankings(scores):
    return [
        sorted(
            ({"text": text, "confidence": float(value)} for text, value in records.items()),
            key=lambda item: (-item["confidence"], item["text"]),
        )
        for records in scores
    ]


def predict_rankings(models, examples):
    prepared = features_for_examples(examples, models["probability_sources"], models.get("decision_evidence", False))
    blend_scores = [{} for _ in examples]
    for name, calibrator in models["calibrators"].items():
        candidates = [
            (index, text, features)
            for index, (_, individual, _) in enumerate(prepared)
            for text, features in individual[name].items()
        ]
        probabilities = model_probabilities(calibrator, [feats for _, _, feats in candidates])
        for (index, text, _), probability in zip(candidates, probabilities, strict=True):
            record = blend_scores[index]
            record[text] = record.get(text, 0.0) + probability / len(models["names"])

    candidates = [
        (index, text, features)
        for index, (_, _, combined) in enumerate(prepared)
        for text, features in combined.items()
    ]
    rankings = {"blend": make_rankings(blend_scores)}
    features = [feats for _, _, feats in candidates]
    for name in ("meta", "tree"):
        if name not in models:
            continue
        probabilities = model_probabilities(models[name], features)
        merged_scores = [{} for _ in examples]
        for (index, text, _), probability in zip(candidates, probabilities, strict=True):
            merged_scores[index][text] = probability
        rankings[name] = make_rankings(merged_scores)
    return rankings


def candidate_coverage(examples):
    counts = {vertical: Counter(targets=0, available=0) for vertical in VERTICALS}
    for row, names in examples:
        if row["target"] == NO_PRICE:
            continue
        group = counts[row["vertical"]]
        group["targets"] += 1
        group["available"] += any(row["target"] in record.scores for record in names.values())
    return {
        vertical: {
            **group,
            "recall": group["available"] / group["targets"] if group["targets"] else 0.0,
        }
        for vertical, group in counts.items()
    }


def compare_folds(examples, folds, threshold_mode, tree_meta=False, decision_evidence=False):
    examples_by_fold = {}
    for example in examples:
        fold = folds[example[0]["row_id"]]
        examples_by_fold.setdefault(fold, []).append(example)
    fold_ids = sorted(examples_by_fold)
    if len(fold_ids) < 3:
        raise ValueError("Need at least three shared held-out folds to fit, calibrate, and evaluate")

    methods = (*METHODS, "tree") if tree_meta else METHODS
    results = {method: [] for method in methods}
    details = {}
    for index, test_id in enumerate(fold_ids):
        calibration_id = fold_ids[(index + 1) % len(fold_ids)]
        train = [
            example
            for fold_id, group in examples_by_fold.items()
            if fold_id not in {calibration_id, test_id}
            for example in group
        ]
        calibration = examples_by_fold[calibration_id]
        internal_test = examples_by_fold[test_id]
        models = fit_models(train, tree_meta, decision_evidence)
        calibration_rankings = predict_rankings(models, calibration)
        rankings = predict_rankings(models, internal_test)
        calibration_rows = [row for row, _ in calibration]
        test_rows = [row for row, _ in internal_test]
        details[test_id] = {"calibration_fold": calibration_id}
        for method in methods:
            thresholds = fit_thresholds(calibration_rows, calibration_rankings[method], threshold_mode)
            predictions = apply_thresholds(test_rows, rankings[method], thresholds)
            results[method].extend(zip(test_rows, rankings[method], predictions, strict=True))
            details[test_id][method] = {
                "thresholds": thresholds,
                "score": score(test_rows, predictions),
            }
    return results, details


def save_predictions(path, entries, folds):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("row_id", "chat_id", "vertical", "target_price", "confidence", "top_text", "fold", "candidates_json"))
        for row, ranking, prediction in entries:
            top = ranking[0] if ranking else {"text": NO_PRICE, "confidence": 0.0}
            writer.writerow((
                row["row_id"], row["chat_id"], row["vertical"], prediction, top["confidence"],
                top["text"], folds.get(row["row_id"], ""), json.dumps(ranking, ensure_ascii=False),
            ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--folds", type=Path, default=Path("data/folds.csv"))
    parser.add_argument("--source", action="append", required=True, metavar="NAME=FILE")
    parser.add_argument("--candidates", action="append", default=[], metavar="NAME=FILE")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", choices=("fixed", "global", "vertical"), default="vertical")
    parser.add_argument("--include-fold", type=int, choices=range(N_FOLDS), action="append", help="Restrict an OOF comparison to shared folds")
    parser.add_argument("--tree-meta", action="store_true", help="Also score a nonlinear boosted-tree meta model")
    parser.add_argument("--decision-evidence", action="store_true", help="Include gated confidence separately from candidate confidence")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save-model", type=Path, help="Fit a frozen ensemble on the shared OOF rows")
    mode.add_argument("--model", type=Path, help="Predict from a frozen ensemble without using labels")
    args = parser.parse_args()
    if args.model and args.include_fold:
        parser.error("--include-fold applies only to OOF evaluation")

    source_paths = parse_paths(args.source)
    candidate_paths = parse_paths(args.candidates)
    if len(source_paths) < 2 or not set(candidate_paths).issubset(source_paths):
        raise ValueError("Provide at least two sources and candidate files for known sources only")
    sources = {name: read_source(path, candidate_paths.get(name)) for name, path in source_paths.items()}
    rows = load_rows(args.rows)
    examples, source_row_counts = matched_examples(rows, sources)
    args.output.mkdir(parents=True, exist_ok=True)

    with threadpool_limits(limits=2):
        if args.model:
            frozen = joblib.load(args.model)
            if set(frozen["models"]["names"]) != set(sources) or len(examples) != len(rows):
                raise ValueError("Frozen sources must predict every requested row")
            ranked = predict_rankings(frozen["models"], examples)
            for method, rankings in ranked.items():
                predictions = apply_thresholds(rows, rankings, frozen["thresholds"][method])
                entries = zip(rows, rankings, predictions, strict=True)
                save_predictions(args.output / f"{method}.csv", entries, {})
            return

        folds = load_folds(args.folds)
        if set(folds) != {row["row_id"] for row in rows}:
            raise ValueError("Fold rows do not match the labeled input")
        if args.include_fold:
            examples = [
                example for example in examples if folds[example[0]["row_id"]] in args.include_fold
            ]
        results, details = compare_folds(examples, folds, args.threshold, args.tree_meta, args.decision_evidence)
        indexed_scores = {}
        for method, entries in results.items():
            save_predictions(args.output / f"{method}.csv", entries, folds)
            scored_rows, _, predictions = zip(*entries, strict=True)
            indexed_scores[method] = score(scored_rows, predictions)

        source_scores = {
            name: score(
                [row for row, _ in examples],
                [record[name].output for _, record in examples],
            )
            for name in sources
        }
        report = {
            "common_rows": len(examples), "source_row_counts": source_row_counts,
            "common_fold_counts": dict(Counter(folds[row["row_id"]] for row, _ in examples)),
            "candidate_union_coverage": candidate_coverage(examples),
            "sources": source_scores, "ensemble": indexed_scores, "folds": details,
        }
        (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: val for key, val in report.items() if key != "folds"}, indent=2))

        if args.save_model:
            thresholds = {}
            for method, entries in results.items():
                scored_rows, rankings, _ = zip(*entries, strict=True)
                thresholds[method] = fit_thresholds(scored_rows, rankings, args.threshold)
            frozen = {
                "models": fit_models(examples, args.tree_meta, args.decision_evidence),
                "thresholds": thresholds,
            }
            args.save_model.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(frozen, args.save_model)


if __name__ == "__main__":
    main()
