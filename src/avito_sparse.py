"""Score exact price candidates with sparse character, word, and numeric features."""

import argparse
import csv
import json
import math
import re
import time
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from avito_candidates import candidates
from avito_data import NO_PRICE, N_FOLDS, VERTICALS, load_folds, load_rows, score


DIGITS = re.compile(r"\d+")
WORD = re.compile(r"[\w]+|[^\w\s]")


@dataclass(slots=True)
class Candidate:
    text: str
    context: str
    features: dict
    message_index: int
    start: int
    end: int


def normalized_text(text):
    folded = text.casefold().replace("ё", "е")
    return " ".join(DIGITS.sub(lambda match: "0" * min(len(match.group()), 6), folded).split())


def candidate_groups(rows):
    return [features_for_dialogue(row) for row in rows]


def features_for_dialogue(row):
    messages = row["payload"]
    pools = [
        candidates(message["text"]) if not message["side"] else []
        for message in messages
    ]
    candidate_count = sum(map(len, pools))
    if not candidate_count:
        return []
    highest = max(span.value for pool in pools for span in pool)

    previous_seller = []
    seller_message = ""
    for message in messages:
        previous_seller.append(seller_message[-64:])
        if message["side"]:
            seller_message = message["text"]

    following_seller = []
    seller_message = ""
    for message in reversed(messages):
        following_seller.append(seller_message[:64])
        if message["side"]:
            seller_message = message["text"]
    following_seller.reverse()

    records = []
    for index, spans in enumerate(pools):
        text = messages[index]["text"]
        history = normalized_text(previous_seller[index])
        reply = normalized_text(following_seller[index])
        for span in spans:
            exact = text[span.start:span.end]
            before = normalized_text(text[max(0, span.start - 90):span.start])
            after = normalized_text(text[span.end:span.end + 90])
            amount = normalized_text(exact)
            left_words = WORD.findall(before)
            right_words = WORD.findall(after)
            features = {
                "vertical": row["vertical"],
                "candidate_shape": span.shape,
                "scale": str(span.scale),
                "amount_magnitude": str(int(math.log10(max(1, span.value)))),
                "amount_log": math.log1p(span.value) / 10,
                "currency": span.currency,
                "largest": span.value == highest,
                "year_like": 1900 <= span.value <= 2100 and exact.isdigit(),
                "length": min(len(exact), 30) / 10,
                "position_in_message": span.start / max(1, len(text)),
                "position_in_dialogue": index / max(1, len(messages) - 1),
                "log_candidates": math.log1p(candidate_count),
                "log_messages": math.log1p(len(messages)),
            }
            features.update({f"left_{i}": word for i, word in enumerate(reversed(left_words[-4:]))})
            features.update({f"right_{i}": word for i, word in enumerate(right_words[:4])})
            context = (
                f"{row['vertical']} {before} ⟦{amount}⟧ {after}"
                f" ⟨продавец_до⟩ {history} ⟨продавец_после⟩ {reply}"
            )
            records.append(Candidate(exact, context, features, index, span.start, span.end))
    return records


def new_vectorizers():
    return (
        TfidfVectorizer(
            analyzer="char", ngram_range=(3, 5), min_df=3,
            max_features=120_000, sublinear_tf=True, dtype=np.float32,
        ),
        TfidfVectorizer(
            ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b|[⟦⟧?₽$%]",
            min_df=3, max_features=85_000, sublinear_tf=True, dtype=np.float32,
        ),
        DictVectorizer(dtype=np.float32),
    )


def candidate_matrix(vectorizers, flat_candidates, *, fit):
    columns = (
        [candidate.context for candidate in flat_candidates],
        [candidate.context for candidate in flat_candidates],
        [candidate.features for candidate in flat_candidates],
    )
    matrices = [
        vectorizer.fit_transform(values) if fit else vectorizer.transform(values)
        for vectorizer, values in zip(vectorizers, columns, strict=True)
    ]
    return hstack(matrices, format="csr", dtype=np.float32)


def fit_classifier(rows, groups, regularization, seed):
    flat = []
    labels = []
    weights = []
    for row, group in zip(rows, groups, strict=True):
        if not group:
            continue
        target = row["target"]
        flat.extend(group)
        labels.extend(target != NO_PRICE and candidate.text == target for candidate in group)
        weights.extend([1 / math.sqrt(len(group))] * len(group))

    vectorizers = new_vectorizers()
    model = LogisticRegression(
        solver="liblinear", C=regularization, max_iter=200, random_state=seed,
    )
    features = candidate_matrix(vectorizers, flat, fit=True)
    model.fit(features, labels, sample_weight=weights)
    return vectorizers, model


def candidate_probabilities(classifier, groups):
    flat = [candidate for group in groups for candidate in group]
    if not flat:
        return [[] for group in groups]
    vectorizers, model = classifier
    features = candidate_matrix(vectorizers, flat, fit=False)
    probabilities = iter(model.predict_proba(features)[:, 1])

    rankings = []
    for group in groups:
        strongest = {}
        for candidate in group:
            probability = float(next(probabilities))
            previous = strongest.get(candidate.text)
            if previous is None or previous["confidence"] < probability:
                strongest[candidate.text] = {
                    "text": candidate.text,
                    "confidence": probability,
                    "message_index": candidate.message_index,
                    "start": candidate.start,
                    "end": candidate.end,
                }
        rankings.append(sorted(strongest.values(), key=lambda item: item["confidence"], reverse=True))
    return rankings


def fit_thresholds(rows, rankings, mode):
    if mode == "fixed":
        return dict.fromkeys(VERTICALS, 0.5)
    if mode == "global":
        return dict.fromkeys(VERTICALS, best_threshold(list(zip(rows, rankings, strict=True)), VERTICALS))
    return {
        vertical: best_threshold(
            [(row, ranking) for row, ranking in zip(rows, rankings, strict=True) if row["vertical"] == vertical],
            (vertical,),
        )
        for vertical in VERTICALS
    }


def best_threshold(examples, verticals):
    counts = {vertical: [0, 0, 0] for vertical in verticals}
    scored = []
    for row, ranking in examples:
        vertical = row["vertical"]
        target = row["target"]
        counts[vertical][1] += target != NO_PRICE
        if ranking:
            top = ranking[0]
            scored.append((top["confidence"], vertical, top["text"] == target and target != NO_PRICE))

    best_f1, threshold = 0.0, 1.01
    scored.sort(reverse=True)
    for probability, atoms in groupby(scored, key=lambda atom: atom[0]):
        for _, vertical, exact in atoms:
            counts[vertical][0] += 1
            counts[vertical][2] += exact
        f1_total = sum(2 * c / (p + t) for p, t, c in counts.values() if p + t)
        if f1_total > best_f1:
            best_f1, threshold = f1_total, probability
    return threshold


def apply_thresholds(rows, rankings, thresholds):
    return [
        ranking[0]["text"]
        if ranking and ranking[0]["confidence"] >= thresholds[row["vertical"]]
        else NO_PRICE
        for row, ranking in zip(rows, rankings, strict=True)
    ]


def fold_data(rows, groups, folds, ids):
    selected = [
        (row, group)
        for row, group in zip(rows, groups, strict=True)
        if folds[row["row_id"]] in ids
    ]
    return (
        [row for row, _ in selected],
        [group for _, group in selected],
    )


def run_fold(rows, groups, folds, fold, args):
    cal_fold = (fold + 1) % N_FOLDS
    fit_rows, fit_groups = fold_data(rows, groups, folds, set(range(N_FOLDS)) - {fold, cal_fold})
    calibration_rows, calibration_groups = fold_data(rows, groups, folds, {cal_fold})
    eval_rows, eval_groups = fold_data(rows, groups, folds, {fold})
    classifier = fit_classifier(fit_rows, fit_groups, args.regularization, args.seed)
    calibration_rankings = candidate_probabilities(classifier, calibration_groups)
    thresholds = {
        mode: fit_thresholds(calibration_rows, calibration_rankings, mode)
        for mode in ("fixed", "global", "vertical")
    }
    if args.refit:
        refit_rows, refit_groups = fold_data(rows, groups, folds, set(range(N_FOLDS)) - {fold})
        classifier = fit_classifier(refit_rows, refit_groups, args.regularization, args.seed)
    rankings = candidate_probabilities(classifier, eval_groups)
    predictions = {
        mode: apply_thresholds(eval_rows, rankings, limits)
        for mode, limits in thresholds.items()
    }
    print(json.dumps({
        "fold": fold, "calibration_fold": cal_fold, "refit": args.refit, "thresholds": thresholds,
        "scores": {mode: score(eval_rows, output) for mode, output in predictions.items()},
    }), flush=True)
    return eval_rows, rankings, predictions[args.threshold]


def write_rankings(path, rows, rankings, predictions, folds):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("row_id", "chat_id", "vertical", "target_price", "confidence", "top_text", "fold", "candidates_json"))
        for row, ranking, prediction in zip(rows, rankings, predictions, strict=True):
            top = ranking[0] if ranking else {"text": NO_PRICE, "confidence": 0.0}
            writer.writerow((
                row["row_id"], row["chat_id"], row["vertical"], prediction, top["confidence"],
                top["text"], folds.get(row["row_id"], ""), json.dumps(ranking, ensure_ascii=False),
            ))


def fit_frozen_model(train_rows, train_groups, folds, args):
    cal_rows, cal_groups = fold_data(train_rows, train_groups, folds, {1})
    fit_rows, fit_groups = fold_data(train_rows, train_groups, folds, {0, 2, 3, 4})
    classifier = fit_classifier(fit_rows, fit_groups, args.regularization, args.seed)
    thresholds = fit_thresholds(cal_rows, candidate_probabilities(classifier, cal_groups), args.threshold)
    if args.refit:
        classifier = fit_classifier(train_rows, train_groups, args.regularization, args.seed)
    return {"classifier": classifier, "thresholds": thresholds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--folds", type=Path, default=Path("data/folds.csv"))
    parser.add_argument("--out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fold", type=int, choices=range(N_FOLDS), default=0)
    mode.add_argument("--oof", action="store_true")
    mode.add_argument("--predict", type=Path, help="Labeled validation or unlabeled test CSV")
    mode.add_argument("--fit-only", action="store_true", help="Freeze a model before loading any external split")
    parser.add_argument("--save-model", type=Path, help="Save fitted vocabulary, model, and thresholds")
    parser.add_argument("--model", type=Path, help="Reuse a frozen model with --predict")
    parser.add_argument("--threshold", choices=("fixed", "global", "vertical"), default="vertical")
    parser.add_argument("--regularization", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--refit", action="store_true", help="Train on all non-evaluation folds after threshold calibration")
    args = parser.parse_args()
    if args.model and not args.predict:
        parser.error("--model requires --predict")
    if args.fit_only and not args.save_model:
        parser.error("--fit-only requires --save-model")
    if args.save_model and (args.model or not (args.fit_only or args.predict)):
        parser.error("--save-model requires fitting through --fit-only or --predict")
    if not args.fit_only and args.out is None:
        parser.error("--out is required when writing predictions")

    started = time.perf_counter()
    with threadpool_limits(limits=args.threads):
        if args.model:
            frozen = joblib.load(args.model)
        else:
            train_rows = load_rows(args.train)
            folds = load_folds(args.folds)
            if set(folds) != {row["row_id"] for row in train_rows}:
                raise ValueError("Fold rows do not match the training data")
            train_groups = candidate_groups(train_rows)
            if args.fit_only or args.predict:
                frozen = fit_frozen_model(train_rows, train_groups, folds, args)
        if args.save_model:
            args.save_model.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(frozen, args.save_model)
        if args.fit_only:
            print(json.dumps({
                "seconds": round(time.perf_counter() - started, 2),
                "saved_model": str(args.save_model),
                "thresholds": frozen["thresholds"],
            }))
            return
        if args.predict:
            rows = load_rows(args.predict)
            rankings = candidate_probabilities(frozen["classifier"], candidate_groups(rows))
            predictions = apply_thresholds(rows, rankings, frozen["thresholds"])
            write_rankings(args.out, rows, rankings, predictions, {})
        else:
            rows, rankings, predictions = [], [], []
            for fold in range(N_FOLDS) if args.oof else (args.fold,):
                fold_rows, fold_rankings, fold_predictions = run_fold(
                    train_rows, train_groups, folds, fold, args,
                )
                rows.extend(fold_rows)
                rankings.extend(fold_rankings)
                predictions.extend(fold_predictions)
            write_rankings(args.out, rows, rankings, predictions, folds)
    print(json.dumps({"seconds": round(time.perf_counter() - started, 2), "row_count": len(rows)}))


if __name__ == "__main__":
    main()
