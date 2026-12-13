"""Rule-based and CatBoost baselines for exact buyer price extraction."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd

from avito_candidates import candidates
from avito_data import load_folds, load_rows, score


CONTEXT = {
    "offer": r"\b(?:готов\w*|заб[её]р\w*|купл\w*|покупа\w*|возьм\w*|взя[лт]\w*|заплач\w*|плачу|предлага\w*|предлож\w*|даю|дам|отдам\w*|устро\w*|соглаш\w*|соглас\w*)\b",
    "budget": r"\b(?:бюджет\w*|макс\w*|потолок\w*|предел\w*|лимит\w*|располага\w*|с\s+собой|на\s+руках|не\s+более|не\s+больше)\b",
    "agree": r"\b(?:смож\w*|мог\w*|могу|могли|можн\w*|подойд\w*|сойдет|норм\w*|пойд\w*|устраива\w*)\b",
    "price": r"\b(?:цен\w*|ценник\w*|прайс\w*|стоим\w*|стои[лт]\w*|обойд\w*|сколько|сумм\w*|оплат\w*|плат\w*|налич\w*|рубл\w*)\b|₽",
    "ask_seller": r"\b(?:отдад\w*|отда[её]т\w*|продад\w*|прода[её]т\w*|уступ\w*|сдела\w*|рассмотр\w*|сойд[её]м\w*)\b",
    "negation": r"\b(?:нет|не|нельзя|никогда|отказыва\w*|дорого\w*|дороговато|дороже|сверх|дорог\w*|непотян\w*|невозможно)\b",
    "discount": r"\b(?:скид\w*|скине\w*|торг\w*|сниж\w*|сниз\w*|дешев\w*|дешёв\w*|дешевл\w*|меньше)\b",
    "shipping": r"\b(?:достав\w*|самовывоз\w*|почт\w*|авито\s+достав\w*|отправ\w*|курьер\w*|транспортиров\w*)\b",
    "quantity": r"\b(?:количеств\w*|штук\w*|метр\w*|объ[её]м\w*|килограмм\w*|литр\w*|комплект\w*|площад\w*|квадрат\w*|кг|кв|этаж\w*|комнат\w*)\b",
    "time": r"\b(?:год\w*|месяц\w*|час\w*|минут\w*|дн\w*|мес|дата|сегодня|завтра|недел\w*|числ\w*|врем\w*)\b",
    "terms": r"\b(?:взнос\w*|коммунал\w*|счетчик\w*|платеж\w*|залог\w*|комисси\w*|доплат\w*|доплачу|рассроч\w*|ипотек\w*|обмен\w*)\b",
    "describe": r"\b(?:пробег\w*|артикул\w*|телефон\w*|размер\w*|вес\w*|маршрут\w*|номер\w*|выпуск\w*|мощност\w*|скорост\w*|паспорт\w*)\b",
    "appointment": r"\b(?:забрать|посмотр\w*|приед\w*|приех\w*|встреч\w*|адрес\w*|подъед\w*|подъех\w*|зайду|подойти)\b",
    "seller_quote": r"\b(?:написан\w*|указан\w*|объявлен\w*|постав\w*|пишете|написали|ваша\s+цен\w*|та\s+цен\w*)\b",
}
CONTEXT = {name: re.compile(pattern, re.I) for name, pattern in CONTEXT.items()}
PREFIX = {
    "for": r"(?:^|\b)за\s*[,=:–-]*\s*$",
    "up_to": r"\b(?:до|максимум|не\s+(?:больше|более)|в\s+пределах|порядка)\s*[,=:–-]*\s*$",
    "at": r"\b(?:в|по|на)\s*[,=:–-]*\s*$",
    "from": r"\b(?:от|ровно|около|примерно)\s*[,=:–-]*\s*$",
    "offer": r"\b(?:за\s+это|беру|возьму|дам|могу|заплачу|готов|бюджет|рассмотрю|предлагаю|плачу|есть)\s*[,=:–-]*\s*$",
    "seller_mentions": r"\b(?:продав[а-яё]*|ваша|ваша цена|указали|указано|цена|поставили)\s*[,=:–-]*\s*$",
}
PREFIX = {name: re.compile(pattern, re.I) for name, pattern in PREFIX.items()}
SUFFIX = {
    "negative": r"^\s*[,.:–-]*\s*(?:нет|дорог\w*|не\s+(?:могу|смогу|потян\w*|интерес\w*|готов\w*|подойд\w*|устро\w*))\b",
    "offer": r"^\s*[,.:–-]*\s*(?:заб[её]р\w*|купл\w*|возьм\w*|устро\w*|пойд\w*|готов\w*|заплач\w*|плачу|отда\w*|продад\w*)\b",
    "time": r"^\s*(?:г\.|год\w*|час\w*|мин\w*|мес\w*|лет|числа|число|недел\w*)\b",
    "unit": r"^\s*(?:т\s*\.?\s*р|р\.?|к|руб\w*|тыс\w*|млн|₽|\$|€)\b",
    "range": r"^\s*(?:[-–—]\s*|до\s+|или\s+)\d",
}
SUFFIX = {name: re.compile(pattern, re.I) for name, pattern in SUFFIX.items()}
CLAUSE_BREAK = re.compile(r"[!?;\n]|(?<!\d)\.(?!\d)|(?<!\d),(?!\d)")
WORD = re.compile(r"[а-яёa-z]+|\d+|\?|[₽$€]", re.I)
NUM = re.compile(r"\d")
WORD_REST = re.compile(r"[a-zа-яё]", re.I)
RANGE_PREFIX = re.compile(r"\d(?:[.,]\d+)?\s*(?:[-–—]|до|или)\s*$", re.I)
CATEGORICAL = (
    "vertical", "shape", "left_word", "right_word", "left_pair", "right_pair", "surface_tail",
    "before_character", "after_character", "surface_format",
)


def bounded_log(value):
    return math.log1p(min(abs(value), 1e14))


@lru_cache(maxsize=32768)
def context_indicators(context):
    return tuple((label, int(bool(pattern.search(context)))) for label, pattern in CONTEXT.items())


def context_features(result, name, context):
    for label, present in context_indicators(context):
        result[f"{name}_{label}"] = present


def tokens(text):
    return ["#" if token.isdecimal() else token for token in WORD.findall(text.casefold())]


def price_ratio(left, right):
    return abs(bounded_log(left) - bounded_log(right)) if left > 0 and right > 0 else -1


def approximate_values(values, n):
    if not values:
        return -1, -1, -1, -1
    position = bisect_right(values, n)
    share_higher = (len(values) - position) / len(values)
    present = position > 0 and values[position - 1] == n
    return price_ratio(n, values[0]), price_ratio(n, values[-1]), share_higher, float(present)


def collect_features(row):
    messages = row["payload"]
    spans_by_message = [candidates(message["text"]) for message in messages]
    buyer_messages = [index for index, message in enumerate(messages) if not message["side"]]
    seller_messages = [index for index, message in enumerate(messages) if message["side"]]
    seller_texts = [messages[index]["text"].casefold() for index in seller_messages]
    buyer = [(index, span) for index in buyer_messages for span in spans_by_message[index]]
    marked_seller = [span.value for index in seller_messages for span in spans_by_message[index] if span.scale > 1 or span.currency or span.value >= 1000]
    seller_reference = float(np.median(marked_seller)) if marked_seller else 0.0
    buyer_by_value = Counter(span.value for _, span in buyer)
    buyer_values = sorted(buyer_by_value)
    seller_values = sorted({span.value for index in seller_messages for span in spans_by_message[index]})
    prior_seller = {}
    near_reply = {}
    last_seller = -1
    for index, message in enumerate(messages):
        if message["side"]:
            last_seller = index
        else:
            prior_seller[index] = last_seller
    next_seller = -1
    for index in range(len(messages) - 1, -1, -1):
        if messages[index]["side"]:
            next_seller = index
        else:
            near_reply[index] = next_seller
    buyer_ordinals = {index: ordinal for ordinal, index in enumerate(buyer_messages)}
    for index, span in buyer:
        text = messages[index]["text"]
        raw = text[span.start:span.end]
        left = text[max(0, span.start - 120):span.start]
        right = text[span.end:span.end + 120]
        lclause = CLAUSE_BREAK.split(left)[-1]
        rclause = CLAUSE_BREAK.split(right)[0]
        left_tokens = tokens(left[-65:])
        right_tokens = tokens(right[:65])
        previous = prior_seller[index]
        following = near_reply[index]
        raw_neighbours = [other for other in spans_by_message[index] if other.start == span.start and other.end != span.end]
        left_nearest = max((other.end for other in spans_by_message[index] if other.end <= span.start), default=-1)
        right_nearest = min((other.start for other in spans_by_message[index] if other.start >= span.end), default=-1)
        text_folded = raw.casefold()
        suffix = re.sub(r"^.*\d", "", text_folded).strip() if NUM.search(raw) else "<words>"
        format_surface = re.sub(r"\d+", "#", text_folded)
        format_surface = re.sub(r"\s+", " ", format_surface) if NUM.search(raw) else "<words>"
        seller_min, seller_max, seller_rank, seller_eq = approximate_values(seller_values, span.value)
        head_min, head_max, head_rank, _ = approximate_values(buyer_values, span.value)
        approximations = [span.value * factor for factor in (1, 1000, 1_000_000) if span.value * factor <= 1e12]
        adjusted_value = min(approximations, key=lambda value: price_ratio(seller_reference, value)) if seller_reference and approximations else span.value
        before_char = left[-1:] or "<start>"
        after_char = right[:1] or "<end>"
        features = {
            "vertical": row["vertical"], "shape": span.shape,
            "left_word": left_tokens[-1] if left_tokens else "<start>",
            "right_word": right_tokens[0] if right_tokens else "<end>",
            "left_pair": " ".join(left_tokens[-2:]), "right_pair": " ".join(right_tokens[:2]),
            "surface_tail": suffix[:18], "surface_format": format_surface[:25],
            "before_character": before_char.casefold() if not before_char.isdecimal() else "#",
            "after_character": after_char.casefold() if not after_char.isdecimal() else "#",
            "length": len(raw), "message_length": len(text), "trim_left": len(left.strip()),
            "trim_right": len(right.strip()), "message_num": index, "messages_after": len(messages) - index - 1,
            "buyer_num": buyer_ordinals[index], "buyer_after": len(buyer_messages) - buyer_ordinals[index] - 1,
            "seller_gap_before": index - previous if previous >= 0 else -1,
            "seller_gap_after": following - index if following >= 0 else -1,
            "buyer_message_count": len(buyer_messages), "seller_message_count": len(seller_messages),
            "buyers_with_price": sum(bool(spans_by_message[buyer_index]) for buyer_index in buyer_messages),
            "candidates": len(buyer), "distinct_values": len(buyer_values),
            "num_digits": sum(character.isdecimal() for character in raw),
            "has_letters": int(bool(WORD_REST.search(raw))), "decimal_marks": raw.count(".") + raw.count(","),
            "space_marks": sum(character.isspace() for character in raw), "currency": int(span.currency),
            "value": bounded_log(span.value), "raw_magnitude": bounded_log(span.value / span.scale),
            "currency_scale": math.log10(span.scale), "adjusted_value": bounded_log(adjusted_value),
            "seller_reference": bounded_log(seller_reference), "seller_ratio": price_ratio(seller_reference, adjusted_value),
            "seller_min_ratio": seller_min, "seller_max_ratio": seller_max,
            "seller_rank": seller_rank, "seller_eq": seller_eq,
            "buyer_head_distance": head_min, "buyer_top_distance": head_max, "buyer_rank": head_rank,
            "buyer_copies": buyer_by_value[span.value],
            "seller_shared_spell": int(any(text_folded in seller_text for seller_text in seller_texts)),
            "prefix_length": len(lclause), "suffix_length": len(rclause),
            "negative_question": int("?" in right[:18]), "has_question": int("?" in text),
            "other_left_gap": span.start - left_nearest if left_nearest >= 0 else -1,
            "other_right_gap": right_nearest - span.end if right_nearest >= 0 else -1,
            "variant_count": len(raw_neighbours), "variant_is_longest": int(not any(other.end > span.end for other in raw_neighbours)),
            "range_before": int(bool(RANGE_PREFIX.search(left))),
            "bare_number": int(raw.isdecimal()), "all_words": int(not NUM.search(raw)),
            "round_10": int(span.value % 10 == 0), "round_100": int(span.value % 100 == 0),
            "round_1000": int(span.value % 1000 == 0), "year_number": int(1900 <= span.value <= 2040),
            "ends_period": int(raw.endswith(".")), "ends_word": int(raw[-1].isalpha()),
        }
        for name, pattern in PREFIX.items():
            features[f"prefix_{name}"] = int(bool(pattern.search(left)))
        for name, pattern in SUFFIX.items():
            features[f"suffix_{name}"] = int(bool(pattern.search(right)))
        context_features(features, "local_left", lclause[-85:])
        context_features(features, "local_right", rclause[:85])
        context_features(features, "full_message", text)
        context_features(features, "last_seller", messages[previous]["text"] if previous >= 0 else "")
        context_features(features, "next_seller", messages[following]["text"] if following >= 0 else "")
        yield raw, features


def rule_confidence(row):
    scoring = (
        1.55 * row["prefix_for"] + 1.5 * row["prefix_up_to"] + 1.1 * row["prefix_offer"]
        + 1.25 * row["local_left_offer"] + 1.25 * row["local_right_offer"]
        + 0.95 * row["local_left_budget"] + 0.8 * row["local_right_budget"]
        + 0.55 * row["local_left_ask_seller"] + 0.55 * row["local_right_ask_seller"]
        + 0.3 * row["local_left_agree"] + 0.5 * row["prefix_at"]
        + 0.25 * row["variant_is_longest"] + 0.55 * row["range_before"]
        + 0.23 * row["currency"] + 0.1 * row["currency_scale"] + 0.025 * row["adjusted_value"]
        - 1.5 * row["suffix_negative"] - 0.45 * row["local_right_negation"]
        - 1.1 * row["local_left_terms"] - 0.9 * row["local_right_terms"]
        - 0.7 * row["local_right_shipping"] - 0.7 * row["local_left_shipping"]
        - 1.2 * row["suffix_time"] - 0.65 * row["local_left_describe"]
        - 0.9 * row["suffix_unit"] - 0.9 * row["suffix_range"]
        - 0.55 * (row["shape"] == "range_whole") - 0.55 * row["ends_period"]
    )
    return 1 / (1 + math.exp(2 - scoring))


def feature_block(rows):
    row_ids, exact, values, rules, features = [], [], [], [], []
    for row in rows:
        for raw, span_features in collect_features(row):
            row_ids.append(row["row_id"])
            exact.append(int(row.get("target", "NONE") == raw))
            values.append(raw)
            rules.append(rule_confidence(span_features))
            features.append(span_features)
    matrix = pd.DataFrame(features)
    for column in matrix.columns:
        if column not in CATEGORICAL:
            matrix[column] = matrix[column].astype(np.float32)
    return matrix, np.asarray(row_ids), np.asarray(exact, dtype=np.int8), values, np.asarray(rules)


def rank_predictions(rows, folds, selection, scores, ids, values):
    group = defaultdict(dict)
    for index, confidence in zip(selection, scores, strict=True):
        row_id = int(ids[index])
        value = values[index]
        group[row_id][value] = max(float(confidence), group[row_id].get(value, -1.0))
    candidates_by_row = {}
    top_by_row = {}
    for row in rows:
        row_id = row["row_id"]
        ranked = sorted(group.get(row_id, {}).items(), key=lambda pair: -pair[1])
        candidates_by_row[row_id] = ranked
        text, confidence = ranked[0] if ranked else ("NONE", 0.0)
        top_by_row[row_id] = {
            "row_id": row_id, "chat_id": row["chat_id"], "vertical": row["vertical"],
            "top_text": text, "confidence": confidence, "fold": folds.get(row_id, -1),
        }
    return candidates_by_row, top_by_row


def optimal_threshold(rows, tops):
    positives = Counter({row["vertical"]: 0 for row in rows})
    positives.update(row["vertical"] for row in rows if row["target"] != "NONE")
    ordered = []
    for row in rows:
        top = tops[row["row_id"]]
        if top["top_text"] != "NONE":
            ordered.append((top["confidence"], row["vertical"], row["target"] == top["top_text"]))
    ordered.sort(reverse=True)
    predicted, correct = Counter(), Counter()
    best, threshold = 0.0, 1.1
    for index, (confidence, vertical, good) in enumerate(ordered):
        predicted[vertical] += 1
        correct[vertical] += good
        if index + 1 < len(ordered) and ordered[index + 1][0] == confidence:
            continue
        result = sum(2 * correct[name] / (predicted[name] + true_count) for name, true_count in positives.items()
                     if predicted[name] + true_count) / len(positives)
        if result > best:
            best, threshold = result, confidence
    return threshold


def render_predictions(rows, top, threshold):
    predictions = []
    for row in rows:
        record = dict(top[row["row_id"]])
        minimum = threshold(row)
        record["target_price"] = record["top_text"] if record["confidence"] >= minimum else "NONE"
        predictions.append(record)
    return predictions


def evaluate(rows, ranked, top, fixed_threshold, fitted_thresholds=True):
    predicted = render_predictions(rows, top, lambda row: fixed_threshold)
    overall = score(rows, [record["target_price"] for record in predicted])
    oracle = score(rows, [row["target"] if any(candidate == row["target"] for candidate, _ in ranked[row["row_id"]]) else "NONE" for row in rows])
    coverage = {}
    for vertical in overall["per_vertical"]:
        covered = oracle["counts"][vertical]["C"]
        positive = oracle["counts"][vertical]["T"]
        coverage[vertical] = {"found": covered, "positive": positive, "recall": covered / positive if positive else 0.0}
    metrics = {"fixed": overall, "fixed_threshold": fixed_threshold, "coverage": coverage, "candidate_oracle": oracle}
    fold_set = sorted({entry["fold"] for entry in top.values()})
    if fitted_thresholds and len(fold_set) > 1:
        global_thresholds = {}
        vertical_thresholds = {}
        for fold in fold_set:
            calibration = [row for row in rows if top[row["row_id"]]["fold"] != fold]
            global_thresholds[fold] = optimal_threshold(calibration, top)
            vertical_thresholds[fold] = {vertical: optimal_threshold([row for row in calibration if row["vertical"] == vertical], top) for vertical in coverage}
        global_pred = render_predictions(rows, top, lambda row: global_thresholds[top[row["row_id"]]["fold"]])
        vertical_pred = render_predictions(rows, top, lambda row: vertical_thresholds[top[row["row_id"]]["fold"]][row["vertical"]])
        metrics["oof_global"] = score(rows, [record["target_price"] for record in global_pred])
        metrics["oof_vertical"] = score(rows, [record["target_price"] for record in vertical_pred])
        metrics["thresholds_global"] = global_thresholds
        metrics["thresholds_vertical"] = vertical_thresholds
        metrics["final_calibration"] = {"global": optimal_threshold(rows, top), "vertical": {
            vertical: optimal_threshold([row for row in rows if row["vertical"] == vertical], top) for vertical in coverage}}
        if metrics["oof_vertical"]["macro_f1"] > max(metrics["oof_global"]["macro_f1"], overall["macro_f1"]):
            predicted = vertical_pred
            metrics["selected"] = "oof_vertical"
        elif metrics["oof_global"]["macro_f1"] > overall["macro_f1"]:
            predicted = global_pred
            metrics["selected"] = "oof_global"
    metrics.setdefault("selected", "fixed")
    return metrics, predicted


def write_predictions(path, predictions, ranked):
    path.mkdir(parents=True, exist_ok=True)
    with (path / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["row_id", "chat_id", "vertical", "target_price", "confidence", "top_text", "fold"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(predictions)
    with (path / "candidates.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("row_id", "chat_id", "fold", "target_price", "confidence", "rank"))
        for entry in predictions:
            for rank, (text, confidence) in enumerate(ranked[entry["row_id"]], 1):
                writer.writerow((entry["row_id"], entry["chat_id"], entry["fold"], text, confidence, rank))


def model_arguments(parser):
    parser.add_argument("--iterations", type=int, default=550)
    parser.add_argument("--depth", type=int, default=7)
    parser.add_argument("--learning-rate", type=float, default=0.075)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vertical-weight-power", type=float, default=0.0)


def make_model(args):
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        iterations=args.iterations, depth=args.depth, learning_rate=args.learning_rate,
        random_seed=args.seed, thread_count=args.threads, loss_function="Logloss",
        allow_writing_files=False, verbose=False,
    )


def configuration(args):
    return {key: getattr(args, key) for key in (
        "iterations", "depth", "learning_rate", "threads", "seed", "vertical_weight_power"
    )}


def training_weights(args, matrix, rows, eligible):
    if args.vertical_weight_power == 0:
        return None
    positives = Counter(row["vertical"] for row in rows if eligible(row) and row["target"] != "NONE")
    weights = np.array([max(positives[vertical], 1) ** -args.vertical_weight_power for vertical in matrix["vertical"]])
    return weights / np.mean(weights)


def run_folds(args):
    started = time.monotonic()
    rows = load_rows(args.train)
    folds = load_folds(args.folds)
    path = Path(args.output)
    matrix, ids, labels, values, rule_scores = feature_block(rows)
    fold_ids = np.asarray([folds[int(row_id)] for row_id in ids])
    requested = sorted(set(folds.values())) if args.eval_folds == "all" else [int(fold) for fold in args.eval_folds.split(",")]
    subset = [row for row in rows if folds[row["row_id"]] in requested]
    selection = np.flatnonzero(np.isin(fold_ids, requested))
    print(json.dumps({"generated_candidates": len(matrix), "feature_seconds": round(time.monotonic() - started, 2), "folds": requested}), flush=True)
    results = {}
    if args.model in ("rules", "both"):
        ranked, tops = rank_predictions(subset, folds, selection, rule_scores[selection], ids, values)
        results["rules"], predicted = evaluate(subset, ranked, tops, args.threshold)
        write_predictions(path / "rules", predicted, ranked)
        print(json.dumps({"rules": results["rules"]}, ensure_ascii=False), flush=True)
    if args.model in ("catboost", "both"):
        span_scores = np.full(len(matrix), np.nan)
        stage = time.monotonic()
        for fold in requested:
            dev = fold_ids == fold
            estimator = make_model(args)
            training = matrix.loc[~dev]
            weights = training_weights(args, training, rows, lambda row: folds[row["row_id"]] != fold)
            estimator.fit(training, labels[~dev], cat_features=list(CATEGORICAL), sample_weight=weights)
            span_scores[dev] = estimator.predict_proba(matrix.loc[dev])[:, 1]
            if args.save_models:
                (path / "catboost").mkdir(parents=True, exist_ok=True)
                estimator.save_model(str(path / "catboost" / f"fold_{fold}.cbm"))
            print(json.dumps({"trained_fold": fold, "catboost_elapsed_seconds": round(time.monotonic() - stage, 2)}), flush=True)
        ranked, tops = rank_predictions(subset, folds, selection, span_scores[selection], ids, values)
        results["catboost"], predicted = evaluate(subset, ranked, tops, args.threshold)
        results["catboost"]["config"] = configuration(args)
        write_predictions(path / "catboost", predicted, ranked)
        print(json.dumps({"catboost": results["catboost"]}, ensure_ascii=False), flush=True)
    results["seconds"] = round(time.monotonic() - started, 2)
    results["rows"] = len(subset)
    with (path / "metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(results, stream, ensure_ascii=False, indent=2)


def fit_model(args):
    model_rows = load_rows(args.train)
    matrix, _, labels, _, _ = feature_block(model_rows)
    model = make_model(args)
    weights = training_weights(args, matrix, model_rows, lambda row: True)
    model.fit(matrix, labels, cat_features=list(CATEGORICAL), sample_weight=weights)
    return model, len(model_rows)


def fit(args):
    start = time.monotonic()
    model, row_count = fit_model(args)
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    model.save_model(str(destination / "model.cbm"))
    metadata = {"trained_on": args.train, "rows": row_count, "config": configuration(args),
                "candidate_source_sha256": sha256(Path(__file__).with_name("avito_candidates.py").read_bytes()).hexdigest(),
                "seconds": round(time.monotonic() - start, 2)}
    (destination / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False))


def predict(args):
    eval_rows = load_rows(args.data)
    eval_matrix, ids, _, values, _ = feature_block(eval_rows)
    if eval_matrix.empty:
        span_scores = np.array([], dtype=float)
    elif args.fitted:
        from catboost import CatBoostClassifier

        span_scores = np.zeros(len(eval_matrix))
        for path in args.fitted:
            model = CatBoostClassifier().load_model(path)
            span_scores += model.predict_proba(eval_matrix, thread_count=args.threads)[:, 1]
        span_scores /= len(args.fitted)
    else:
        model, _ = fit_model(args)
        span_scores = model.predict_proba(eval_matrix, thread_count=args.threads)[:, 1]
    ranked, top = rank_predictions(eval_rows, {}, range(len(ids)), span_scores, ids, values)
    thresholds = {"global": args.threshold, "vertical": {}}
    if args.calibration:
        calibration = json.loads(Path(args.calibration).read_text(encoding="utf-8"))["catboost"]
        if calibration["selected"] != "fixed":
            thresholds = calibration["final_calibration"]
            if calibration["selected"] == "oof_global":
                thresholds["vertical"] = {}
    predictions = render_predictions(eval_rows, top, lambda row: thresholds["vertical"].get(row["vertical"], thresholds["global"]))
    write_predictions(Path(args.output), predictions, ranked)
    if eval_rows and "target" in eval_rows[0]:
        result = score(eval_rows, [entry["target_price"] for entry in predictions])
        (Path(args.output) / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    children = parser.add_subparsers(required=True, dest="command")
    evaluation = children.add_parser("evaluate")
    evaluation.add_argument("--train", default="data/train.csv")
    evaluation.add_argument("--folds", default="data/folds.csv")
    evaluation.add_argument("--eval-folds", default="0")
    evaluation.add_argument("--model", choices=("rules", "catboost", "both"), default="both")
    evaluation.add_argument("--output", required=True)
    evaluation.add_argument("--threshold", type=float, default=0.5)
    evaluation.add_argument("--save-models", action="store_true")
    model_arguments(evaluation)
    training = children.add_parser("fit")
    training.add_argument("--train", default="data/train.csv")
    training.add_argument("--output", required=True)
    model_arguments(training)
    prediction = children.add_parser("predict")
    prediction.add_argument("--train", default="data/train.csv")
    prediction.add_argument("--data", required=True)
    prediction.add_argument("--output", required=True)
    prediction.add_argument("--fitted", action="append", help="Predict with this fitted .cbm; repeat to average fitted models")
    prediction.add_argument("--threshold", type=float, default=0.5)
    prediction.add_argument("--calibration", help="OOF metrics JSON from evaluate")
    model_arguments(prediction)
    args = parser.parse_args()
    if args.command == "evaluate":
        run_folds(args)
    elif args.command == "fit":
        fit(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()
