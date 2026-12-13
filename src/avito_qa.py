"""Train and run a buyer-only, extractive question-answering model locally."""

import argparse
from bisect import bisect_right
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

import torch
from safetensors.torch import load_file, save_file
import transformers
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from avito_data import load_folds, load_rows, score


DEFAULT_MODEL = "runs/qa_assets/xlmr-distilled"
NUMBER_WORD = re.compile(
    r"\b(?:нол|нул|один|одна|одно|дв[ае]|тр[ие]|четыр|пят|шест|сем|восем|девят|"
    r"десят|двадцат|тридцат|сорок|пятьдес|шестьдес|семьдес|восемьдес|девяност|"
    r"ст[оа]\b|сот|тысяч|миллион|миллиард|лям|косар|полтин|полтор|поллям|полмилл)",
    re.IGNORECASE,
)


@dataclass
class Window:
    row_id: int
    inputs: list[int]
    token_types: list[int] | None
    starts: list[int]
    ends: list[int]
    owners: list[int]
    gold: list[tuple[int, int]]


@dataclass
class Dialogue:
    context: str
    buyer_messages: list[tuple[int, int, int]]
    gold_spans: list[tuple[int, int]]
    message_offsets: dict[int, int]


def make_dialogue(row):
    parts, buyer_messages, gold_spans, message_offsets = [], [], [], {}
    offset = 0
    target = row.get("target", "NONE")
    for message_index, message in enumerate(row["payload"]):
        buyer = message["side"] is False
        prefix = "Покупатель: " if buyer else "Продавец: "
        utterance = message["text"]
        start = offset + len(prefix)
        end = start + len(utterance)
        parts.extend((prefix, utterance, "\n"))
        offset = end + 1
        if not buyer:
            continue
        buyer_messages.append((start, end, message_index))
        message_offsets[message_index] = start
        if target != "NONE":
            for match in re.finditer(re.escape(target), utterance):
                a, b = match.span()
                split_left_digit = a and target[0].isdigit() and utterance[a - 1].isdigit()
                split_right_digit = b < len(utterance) and target[-1].isdigit() and utterance[b].isdigit()
                if not (split_left_digit or split_right_digit):
                    gold_spans.append((start + a, start + b))
    return Dialogue("".join(parts), buyer_messages, gold_spans, message_offsets)


def make_window(encoded, index, row_id, dialogue):
    offsets = encoded["offset_mapping"][index]
    starts, ends, owners = [-1] * len(offsets), [-1] * len(offsets), [-1] * len(offsets)
    buyer_starts = [start for start, _, _ in dialogue.buyer_messages]
    token_start, token_end = {}, {}
    for position, (segment, (a, b)) in enumerate(zip(encoded.sequence_ids(index), offsets)):
        if segment != 1 or a == b:
            continue
        while a < b and dialogue.context[a].isspace():
            a += 1
        while b > a and dialogue.context[b - 1].isspace():
            b -= 1
        buyer_index = bisect_right(buyer_starts, a) - 1
        if a == b or buyer_index < 0:
            continue
        _, message_end, owner = dialogue.buyer_messages[buyer_index]
        if b > message_end:
            continue
        starts[position], ends[position], owners[position] = a, b, owner
        token_start.setdefault(a, position)
        token_end[b] = position
    gold = [
        (token_start[a], token_end[b])
        for a, b in dialogue.gold_spans
        if a in token_start and b in token_end
        and token_start[a] <= token_end[b]
        and owners[token_start[a]] == owners[token_end[b]]
    ]
    token_types = encoded.get("token_type_ids")
    return Window(row_id, encoded["input_ids"][index], token_types[index] if token_types else None,
                  starts, ends, owners, gold)


def prepare(rows, tokenizer, max_length, stride, training):
    dialogues = {} if training else {row["row_id"]: make_dialogue(row) for row in rows}
    stats = Counter()
    windows = []
    for head in range(0, len(rows), 96):
        chunk = rows[head:head + 96]
        conversations = ([make_dialogue(row) for row in chunk] if training else
                         [dialogues[row["row_id"]] for row in chunk])
        encoded = tokenizer(
            [f"Какая максимальная цена покупателя? Категория {row['vertical']}." for row in chunk],
            [item.context for item in conversations], max_length=max_length, stride=stride,
            truncation="only_second", return_offsets_mapping=True, return_overflowing_tokens=True,
        )
        groups = [[] for _ in chunk]
        for index, sample in enumerate(encoded["overflow_to_sample_mapping"]):
            groups[sample].append(make_window(encoded, index, chunk[sample]["row_id"], conversations[sample]))
        for row, conversation, features in zip(chunk, conversations, groups):
            positive = row.get("target", "NONE") != "NONE"
            if positive:
                stats["positive_rows"] += 1
                stats["positive_raw_match"] += bool(conversation.gold_spans)
                stats["positive_token_match"] += any(feature.gold for feature in features)
            if not training or not positive:
                windows.extend(features)
            elif any(feature.gold for feature in features):
                windows.extend(feature for feature in features if feature.gold)
                first_local_negative = next((feature for feature in features if not feature.gold), None)
                if first_local_negative is not None:
                    windows.append(first_local_negative)
    stats["rows"] = len(rows)
    stats["windows"] = len(windows)
    return windows, dialogues, stats


def batches(windows, batch_size, rng=None):
    if rng is None:
        indices = sorted(range(len(windows)), key=lambda index: len(windows[index].inputs))
        return [indices[start:start + batch_size] for start in range(0, len(indices), batch_size)]
    indices = list(range(len(windows)))
    rng.shuffle(indices)
    bucket_size = batch_size * 64
    groups = []
    for offset in range(0, len(indices), bucket_size):
        bucket = sorted(indices[offset:offset + bucket_size], key=lambda index: len(windows[index].inputs))
        groups.extend(bucket[start:start + batch_size] for start in range(0, len(bucket), batch_size))
    rng.shuffle(groups)
    return groups


def collate(features, pad_id, device, training=False):
    width = max(len(feature.inputs) for feature in features)
    inputs, attention, allowed, types, gold = [], [], [], [], []
    gold_width = max((len(feature.gold) for feature in features), default=1)
    gold_width = max(gold_width, 1)
    for feature in features:
        tail = width - len(feature.inputs)
        inputs.append(feature.inputs + [pad_id] * tail)
        attention.append([1] * len(feature.inputs) + [0] * tail)
        allowed.append([True] + [owner >= 0 for owner in feature.owners[1:]] + [False] * tail)
        if feature.token_types is not None:
            types.append(feature.token_types + [0] * tail)
        if training:
            pairs = feature.gold or [(0, 0)]
            gold.append(pairs + [(-1, -1)] * (gold_width - len(pairs)))
    model_input = {
        "input_ids": torch.tensor(inputs, device=device),
        "attention_mask": torch.tensor(attention, device=device),
    }
    if types:
        model_input["token_type_ids"] = torch.tensor(types, device=device)
    mask = torch.tensor(allowed, device=device)
    return model_input, mask, torch.tensor(gold, device=device) if training else None


def marginal_loss(output, allowed, gold):
    start = output.start_logits.masked_fill(~allowed, -1e4).log_softmax(dim=1)
    end = output.end_logits.masked_fill(~allowed, -1e4).log_softmax(dim=1)
    positions = gold.clamp_min(0)
    joint = start.gather(1, positions[:, :, 0]) + end.gather(1, positions[:, :, 1])
    joint = joint.masked_fill(gold[:, :, 0] < 0, -1e4)
    return -joint.logsumexp(dim=1).mean() / 2


def plausible_price(value):
    return any(char.isdecimal() for char in value) or NUMBER_WORD.search(value) is not None


def review_window(window, dialogue, starts, ends, null, span_width, unique):
    for start_score, first in starts:
        owner = window.owners[first] if first < len(window.owners) else -1
        if owner < 0:
            continue
        for end_score, last in ends:
            if (last < first or last - first + 1 > span_width or last >= len(window.owners)
                    or window.owners[last] != owner):
                continue
            a, b = window.starts[first], window.ends[last]
            if b <= a:
                continue
            value = dialogue.context[a:b].rstrip("?").rstrip()
            if not value or not plausible_price(value):
                continue
            margin = start_score + end_score - null
            previous = unique.get(value)
            if previous is None or margin > previous["score"]:
                start = a - dialogue.message_offsets[owner]
                unique[value] = {"text": value, "score": margin, "message_index": owner,
                                 "start": start, "end": start + len(value)}


@torch.inference_mode()
def predict(model, windows, dialogues, rows, tokenizer, device, args, *, stop_file=None):
    model.eval()
    predictions = {row["row_id"]: {} for row in rows}
    for group in batches(windows, args.eval_batch_size):
        if stop_file is not None and stop_file.is_file():
            return None
        features = [windows[index] for index in group]
        batch, allowed, _ = collate(features, tokenizer.pad_token_id, device)
        output = model(**batch)
        positions = allowed.clone()
        positions[:, 0] = False
        count = min(args.decode_top, positions.shape[1])
        starts, start_positions = output.start_logits.masked_fill(~positions, -1e4).topk(count, dim=1)
        ends, end_positions = output.end_logits.masked_fill(~positions, -1e4).topk(count, dim=1)
        null_scores = (output.start_logits[:, 0] + output.end_logits[:, 0]).tolist()
        for feature, sv, si, ev, ei, null in zip(
            features, starts.tolist(), start_positions.tolist(), ends.tolist(), end_positions.tolist(),
            null_scores,
        ):
            review_window(feature, dialogues[feature.row_id], zip(sv, si), list(zip(ev, ei)), null,
                          args.span_width, predictions[feature.row_id])
    records = []
    for row in rows:
        exact = predictions[row["row_id"]]
        nbest = sorted(exact.values(), key=lambda item: -item["score"])[:args.nbest]
        best = nbest[0]["text"] if nbest else "NONE"
        confidence = nbest[0]["score"] if nbest else -10000.0
        records.append({"row_id": row["row_id"], "chat_id": row["chat_id"], "vertical": row["vertical"],
                        "target_price": best if confidence >= args.threshold else "NONE",
                        "confidence": confidence, "best_candidate": best, "nbest": nbest})
    return records


def write_predictions(path, records):
    fields = ["row_id", "chat_id", "vertical", "target_price", "confidence", "best_candidate", "nbest"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow({**row, "nbest": json.dumps(row["nbest"], ensure_ascii=False)})


def merge_predictions(prediction_sets, threshold, nbest_size):
    """Average candidate distributions from models that read the same dialogue."""
    if len(prediction_sets) == 1:
        return prediction_sets[0]
    merged = []
    for predictions in zip(*prediction_sets, strict=True):
        identity = tuple(predictions[0][key] for key in ("row_id", "chat_id", "vertical"))
        totals, identified = Counter(), {}
        no_price_total = 0.0
        for prediction in predictions:
            if tuple(prediction[key] for key in ("row_id", "chat_id", "vertical")) != identity:
                raise ValueError("QA checkpoints produced incompatible row ordering")
            candidates = prediction["nbest"]
            shift = max(0.0, max((item["score"] for item in candidates), default=0.0))
            no_price_weight = math.exp(-shift)
            weights = [math.exp(item["score"] - shift) for item in candidates]
            normalization = no_price_weight + sum(weights)
            no_price_total += no_price_weight / normalization
            for item, weight in zip(candidates, weights, strict=True):
                text = item["text"]
                probability = weight / normalization
                totals[text] += probability
                if text not in identified or probability > identified[text][0]:
                    identified[text] = probability, item
        denominator = math.log(max(no_price_total, 1e-300))
        ranked = sorted(totals, key=lambda text: (-totals[text], text))[:nbest_size]
        nbest = [
            {**identified[text][1], "score": math.log(max(totals[text], 1e-300)) - denominator}
            for text in ranked
        ]
        best = nbest[0]["text"] if nbest else "NONE"
        confidence = nbest[0]["score"] if nbest else -10000.0
        merged.append({"row_id": identity[0], "chat_id": identity[1], "vertical": identity[2],
                       "target_price": best if confidence >= threshold else "NONE", "confidence": confidence,
                       "best_candidate": best, "nbest": nbest})
    return merged


def report_score(rows, records):
    results = score(rows, [row["target_price"] for row in records])
    coverage = Counter()
    positive = Counter()
    for row, prediction in zip(rows, records):
        if row["target"] != "NONE":
            positive[row["vertical"]] += 1
            coverage[row["vertical"]] += any(item["text"] == row["target"] for item in prediction["nbest"])
    results["nbest_recall"] = {vertical: coverage[vertical] / count for vertical, count in positive.items()}
    return results


def configure_model(path, device, top_layers=None):
    model = AutoModelForQuestionAnswering.from_pretrained(path, local_files_only=True,
                                                        use_safetensors=True)
    if top_layers is not None:
        model.base_model.requires_grad_(False)
        if top_layers:
            layers = model.base_model.encoder.layer
            for layer in layers[-top_layers:]:
                layer.requires_grad_(True)
    return model.to(device)


def save_checkpoint(model, path):
    weights = {name: parameter.detach().cpu().contiguous() for name, parameter in model.named_parameters()
               if parameter.requires_grad}
    staging = path.with_suffix(path.suffix + ".tmp")
    save_file(weights, staging)
    staging.replace(path)


def log(values):
    print(json.dumps(values, ensure_ascii=True), flush=True)


def fit(args, tokenizer, device):
    rows = load_rows(args.train)
    fold_by_row = load_folds(args.folds)
    fitting = [row for row in rows if fold_by_row[row["row_id"]] != args.fold]
    checking = [row for row in rows if fold_by_row[row["row_id"]] == args.fold]
    rng = random.Random(args.seed)
    if args.limit_train:
        fitting = rng.sample(fitting, min(args.limit_train, len(fitting)))
    if args.limit_eval:
        checking = rng.sample(checking, min(args.limit_eval, len(checking)))
    if not fitting or not checking:
        raise ValueError(f"Fold {args.fold} must leave both training and evaluation rows")
    start = time.perf_counter()
    train_windows, _, train_stats = prepare(fitting, tokenizer, args.max_length, args.stride, True)
    eval_windows, dialogues, eval_stats = prepare(checking, tokenizer, args.max_length, args.stride, False)
    model = configure_model(args.model, device, args.top_layers)
    if args.warm_start is not None:
        state = load_file(args.warm_start)
        trainable_names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
        if state.keys() != trainable_names:
            raise ValueError("Warm-start weights must match the trainable model parameters")
        model.load_state_dict(state, strict=False)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(batches(train_windows, args.batch_size)) / args.accumulate)
    total_steps = (args.schedule_epochs or args.epochs) * steps_per_epoch
    warmup_steps = max(1, round(total_steps * 0.08))

    def learning_rate(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return max(0.1, (total_steps - step) / max(1, total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate)
    log({"stage": "prepared", "train": train_stats, "eval": eval_stats,
         "trainable_parameters": sum(parameter.numel() for parameter in trainable),
         "elapsed_seconds": round(time.perf_counter() - start, 2), "device": str(device)})
    metrics = []
    for epoch_index in range(1, args.epochs + 1):
        epoch = args.previous_epochs + epoch_index
        model.train()
        groups = batches(train_windows, args.batch_size, rng)
        steps = 0
        loss_sum, item_count = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        training_start = time.perf_counter()
        for number, group in enumerate(groups, start=1):
            features = [train_windows[index] for index in group]
            batch, allowed, gold = collate(features, tokenizer.pad_token_id, device, training=True)
            output = model(**batch)
            loss = marginal_loss(output, allowed, gold)
            accumulation = min(args.accumulate, len(groups) - (number - 1) // args.accumulate * args.accumulate)
            (loss / accumulation).backward()
            loss_sum += loss.detach().item() * len(group)
            item_count += len(group)
            if number % args.accumulate == 0 or number == len(groups):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                steps += 1
                if steps == 10 or steps % args.log_steps == 0:
                    elapsed = time.perf_counter() - training_start
                    log({"stage": "training", "epoch": epoch, "step": steps, "steps_total": steps_per_epoch,
                         "loss": round(loss_sum / item_count, 5),
                         "windows_per_second": round(item_count / elapsed, 2),
                         "estimated_training_seconds_remaining": round(elapsed / steps * (steps_per_epoch - steps)),
                         "vram_peak_mb": round(torch.cuda.max_memory_allocated() / 1024**2)
                         if device.type == "cuda" else None})
                if args.stop_file is not None and args.stop_file.is_file():
                    checkpoint = args.output / f"paused_epoch{epoch}_step{steps}.safetensors"
                    save_checkpoint(model, checkpoint)
                    status = {"stage": "paused", "epoch": epoch, "optimizer_steps": steps,
                              "last_scored_epoch": metrics[-1]["epoch"] if metrics else None,
                              "checkpoint": str(checkpoint), "training_seconds": round(time.perf_counter() - training_start, 2)}
                    (args.output / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
                    log(status)
                    return
        training_seconds = time.perf_counter() - training_start
        if args.evaluate_last_only and epoch_index != args.epochs:
            log({"stage": "trained", "epoch": epoch, "training_seconds": round(training_seconds, 2)})
            continue
        epoch_prefix = args.output / f"epoch{epoch}"
        checkpoint = epoch_prefix.with_suffix(".safetensors")
        save_checkpoint(model, checkpoint)
        inference_start = time.perf_counter()
        records = predict(model, eval_windows, dialogues, checking, tokenizer, device, args, stop_file=args.stop_file)
        if records is None:
            status = {"stage": "paused_during_evaluation", "epoch": epoch,
                      "checkpoint": str(checkpoint), "training_seconds": round(training_seconds, 2)}
            (args.output / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
            log(status)
            return
        write_predictions(epoch_prefix.with_suffix(".csv"), records)
        current = {"epoch": epoch, "training_seconds": round(training_seconds, 2),
                   "inference_seconds": round(time.perf_counter() - inference_start, 2),
                   "vram_peak_mb": round(torch.cuda.max_memory_allocated() / 1024**2)
                   if device.type == "cuda" else None,
                   **report_score(checking, records)}
        metrics.append(current)
        (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        log({"stage": "scored", **current})


def inference(args, tokenizer, device):
    rows = load_rows(args.predict_file)
    windows, dialogues, stats = prepare(rows, tokenizer, args.max_length, args.stride, False)
    model = configure_model(args.model, device)
    start = time.perf_counter()
    prediction_sets, trained_parameters = [], None
    for checkpoint in args.checkpoint:
        state = load_file(checkpoint)
        names = set(state)
        if not names or not names <= model.state_dict().keys():
            raise ValueError(f"Checkpoint {checkpoint} does not match the base model")
        if trained_parameters is not None and names != trained_parameters:
            raise ValueError("QA checkpoints must train the same model parameters")
        trained_parameters = names
        model.load_state_dict(state, strict=False)
        prediction_sets.append(predict(model, windows, dialogues, rows, tokenizer, device, args))
    records = merge_predictions(prediction_sets, args.threshold, args.nbest)
    write_predictions(args.output / "predictions.csv", records)
    result = {"inference_seconds": round(time.perf_counter() - start, 2), "stats": stats}
    if rows and "target" in rows[0]:
        result.update(report_score(rows, records))
        (args.output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    log(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--folds", type=Path, default=Path("data/folds.csv"))
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--predict-file", type=Path)
    parser.add_argument("--checkpoint", type=Path, action="append",
                        help="Trained weights. Repeat to average QA checkpoint predictions.")
    parser.add_argument("--warm-start", type=Path,
                        help="Start training from saved trainable weights with a fresh optimizer and schedule")
    parser.add_argument("--previous-epochs", type=int, default=0,
                        help="Count earlier epochs when naming a warm-start run's outputs")
    parser.add_argument("--limit-train", type=int)
    parser.add_argument("--limit-eval", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--schedule-epochs", type=int,
                        help="Keep a longer learning-rate schedule when reproducing an early checkpoint")
    parser.add_argument("--evaluate-last-only", action="store_true",
                        help="Evaluate and save only the final training epoch")
    parser.add_argument("--stop-file", type=Path,
                        help="Stop at an optimizer step or evaluation batch after this file appears")
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--stride", type=int, default=96)
    parser.add_argument("--top-layers", type=int, default=4)
    parser.add_argument("--decode-top", type=int, default=12)
    parser.add_argument("--span-width", type=int, default=12)
    parser.add_argument("--nbest", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--log-steps", type=int, default=100)
    args = parser.parse_args()
    if (args.predict_file is None) != (args.checkpoint is None):
        parser.error("--predict-file and --checkpoint must be used together")
    if args.warm_start is not None and args.predict_file is not None:
        parser.error("--warm-start applies only to training")
    if args.previous_epochs < 0 or (args.previous_epochs and args.warm_start is None):
        parser.error("--previous-epochs must be nonnegative and requires --warm-start when nonzero")
    if args.max_length < 48 or not 0 <= args.stride < args.max_length - 40:
        parser.error("--stride must leave room for the question and at least one new context token")
    if args.schedule_epochs is not None and args.schedule_epochs < args.epochs:
        parser.error("--schedule-epochs must be at least --epochs")
    if min(args.batch_size, args.eval_batch_size, args.epochs, args.accumulate, args.log_steps,
           args.decode_top, args.span_width, args.nbest, args.threads) < 1 or args.top_layers < 0:
        parser.error("Sizes must be positive; --top-layers may also be zero")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    runtime = {"torch": torch.__version__, "transformers": transformers.__version__, "device": str(device)}
    if args.predict_file is None:
        for name, path in (("train", args.train), ("folds", args.folds), ("warm_start", args.warm_start)):
            if path is None:
                continue
            with path.open("rb") as stream:
                runtime[f"{name}_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    config = {**vars(args), "runtime": runtime}
    (args.output / "config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    if not tokenizer.is_fast:
        raise RuntimeError("The model needs a fast tokenizer with Unicode offsets")
    if args.predict_file is None:
        fit(args, tokenizer, device)
    else:
        inference(args, tokenizer, device)


if __name__ == "__main__":
    main()
