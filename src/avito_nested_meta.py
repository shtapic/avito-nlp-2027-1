"""Compare complete nested calibration for exact-string ensembles."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import chain, combinations
import json
from pathlib import Path
import time

import joblib
from threadpoolctl import threadpool_limits

from avito_data import N_FOLDS, load_folds, load_rows, score
from avito_ensemble import (
    METHODS, candidate_coverage, fit_models, matched_examples, parse_paths,
    predict_rankings, read_source, save_predictions,
)
from avito_sparse import apply_thresholds, fit_thresholds


THRESHOLD_MODES = ("global", "vertical")


def fit_subset(groups):
    return fit_models(list(chain.from_iterable(groups)), decision_evidence=True)


def compare_nested(groups, started):
    folds = sorted(groups)
    if folds != list(range(N_FOLDS)):
        raise ValueError("This comparison requires all five grouped folds.")
    fold_rows = {fold: [row for row, _ in group] for fold, group in groups.items()}
    inner_rankings = defaultdict(dict)
    for first, second in combinations(folds, 2):
        fit_folds = [fold for fold in folds if fold not in {first, second}]
        models = fit_subset(groups[fold] for fold in fit_folds)
        inner_rankings[first][second] = predict_rankings(models, groups[second])
        inner_rankings[second][first] = predict_rankings(models, groups[first])
    pair_count = len(folds) * (len(folds) - 1) // 2
    print(json.dumps({"pairwise_inner_fits": pair_count, "elapsed_seconds": time.monotonic() - started}), flush=True)

    output = {(method, mode): [] for method in METHODS for mode in THRESHOLD_MODES}
    details = {}
    for held in folds:
        fit_folds = [fold for fold in folds if fold != held]
        calibration_rows = [row for fold in fit_folds for row in fold_rows[fold]]
        models = fit_subset(groups[fold] for fold in fit_folds)
        evaluation_rows = fold_rows[held]
        evaluable = predict_rankings(models, groups[held])
        details[held] = {"calibration_folds": fit_folds, "calibration_rows": len(calibration_rows)}
        for method, rankings in evaluable.items():
            calibration_rankings = [ranking for fold in fit_folds for ranking in inner_rankings[held][fold][method]]
            for mode in THRESHOLD_MODES:
                thresholds = fit_thresholds(calibration_rows, calibration_rankings, mode)
                predictions = apply_thresholds(evaluation_rows, rankings, thresholds)
                output[method, mode].extend(zip(evaluation_rows, rankings, predictions, strict=True))
                details[held][f"{method}_{mode}"] = {"thresholds": thresholds, "score": score(evaluation_rows, predictions)}
    return output, details


def digest(path):
    with path.open("rb") as stream:
        return {"path": str(path), "sha256": sha256(stream.read()).hexdigest()}


def save_evaluation(args, examples, predictions_paths, candidate_paths, started):
    folds = load_folds(args.folds)
    if set(folds) != {row["row_id"] for row, _ in examples}:
        raise ValueError("Training rows, folds, and predictions must contain the same row IDs.")
    grouped = defaultdict(list)
    for row, source_records in examples:
        grouped[folds[row["row_id"]]].append((row, source_records))
    results, details = compare_nested(grouped, started)
    scores, final_thresholds = {}, {}
    for (method, mode), entries in results.items():
        entries.sort(key=lambda entry: entry[0]["row_id"])
        rows, rankings, predictions = zip(*entries, strict=True)
        scores[method, mode] = score(rows, predictions)
        final_thresholds[method, mode] = fit_thresholds(rows, rankings, mode)
        save_predictions(args.output / f"{method}_{mode}.csv", entries, folds)
    chosen = max(scores, key=lambda variant: scores[variant]["macro_f1"])
    best_modes = {method: max(THRESHOLD_MODES, key=lambda mode: scores[method, mode]["macro_f1"]) for method in METHODS}
    save_predictions(args.output / "predictions.csv", results[chosen], folds)
    manifest = {
        "rows": digest(args.rows), "folds": digest(args.folds),
        "predictions": {name: digest(path) for name, path in predictions_paths.items()},
        "candidate_sidecars": {name: digest(path) for name, path in candidate_paths.items()},
        "code": {str(path): digest(path)["sha256"] for path in (Path(__file__), Path(__file__).with_name("avito_ensemble.py"), Path(__file__).with_name("avito_sparse.py"))},
        "configuration": {"decision_evidence": True, "methods": METHODS, "meta_model": "logistic", "calibration": "nested"},
    }
    artifact_saved = args.save_model and (args.minimum is None or scores[chosen]["macro_f1"] > args.minimum)
    report = {
        "common_rows": len(examples), "fold_counts": Counter(folds.values()),
        "candidate_union_coverage": candidate_coverage(examples),
        "ensemble": {f"{method}_{mode}": value for (method, mode), value in scores.items()},
        "selected": "_".join(chosen), "best_mode_per_method": best_modes,
        "folds": details, "final_thresholds": {f"{method}_{mode}": value for (method, mode), value in final_thresholds.items()},
        "minimum_to_save": args.minimum, "deployable_model_saved": bool(artifact_saved),
        "elapsed_seconds": time.monotonic() - started,
    }
    if artifact_saved:
        artifact = {
            "models": fit_subset(grouped[fold] for fold in sorted(grouped)),
            "thresholds": {method: final_thresholds[method, mode] for method, mode in best_modes.items()},
            "selected_method": chosen[0], "threshold_modes": best_modes,
        }
        joblib.dump(artifact, args.output / "nested_ensemble.joblib")
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "folds"}, indent=2), flush=True)


def infer(args, examples, source_names):
    artifact = joblib.load(args.model)
    if set(artifact["models"]["names"]) != source_names:
        raise ValueError("Supplied sources differ from the fitted ensemble.")
    rows = [row for row, _ in examples]
    for method, rankings in predict_rankings(artifact["models"], examples).items():
        predictions = apply_thresholds(rows, rankings, artifact["thresholds"][method])
        entries = list(zip(rows, rankings, predictions, strict=True))
        save_predictions(args.output / f"{method}.csv", entries, {})
        if method == artifact["selected_method"]:
            save_predictions(args.output / "predictions.csv", entries, {})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--folds", type=Path, default=Path("data/folds.csv"))
    parser.add_argument("--source", action="append", required=True, metavar="NAME=FILE")
    parser.add_argument("--candidates", action="append", default=[], metavar="NAME=FILE")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--minimum", type=float, help="Minimum macro-F1 reference for saving a new artifact")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save-model", action="store_true")
    mode.add_argument("--model", type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    source_paths = parse_paths(args.source)
    candidate_paths = parse_paths(args.candidates)
    if len(source_paths) < 2 or not set(candidate_paths).issubset(source_paths):
        raise ValueError("Supply at least two sources and candidate paths for known sources only.")
    sources = {name: read_source(path, candidate_paths.get(name)) for name, path in source_paths.items()}
    rows = load_rows(args.rows)
    examples, _ = matched_examples(rows, sources)
    if len(examples) != len(rows):
        raise ValueError("Every source must supply a prediction on every row.")
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=2):
        if args.model:
            infer(args, examples, set(sources))
        else:
            save_evaluation(args, examples, source_paths, candidate_paths, started)


if __name__ == "__main__":
    main()
