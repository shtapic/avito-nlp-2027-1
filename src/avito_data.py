"""Prepare the official Avito data, assign local folds, and score predictions."""

import argparse
import csv
import hashlib
import json
import shutil
import tempfile
import unicodedata
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile


VERTICALS = ("Goods", "Transport", "Realty", "Services")
NO_PRICE = "NONE"
N_FOLDS = 5
FOLD_SEED = 42
ARCHIVE_URL = (
    "https://stepik.org/media/attachments/lesson/2756239/"
    "%D0%94%D0%B0%D0%BD%D0%BD%D1%8B%D0%B5_%D0%B4%D0%BB%D1%8F_"
    "%D0%BA%D0%B0%D0%BD%D0%B4%D0%B8%D0%B4%D0%B0%D1%82%D0%BE%D0%B2.zip"
)


def load_rows(path):
    """Load a CSV in source order, preserving every ID, target, and message string."""
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not {"chat_id", "vertical", "payload"}.issubset(fields):
            raise ValueError(f"Missing or duplicate columns in {path.name}")

        rows = []
        for row_id, data in enumerate(reader):
            if None in data or any(value is None for value in data.values()):
                raise ValueError(f"Wrong number of fields at row {row_id} in {path.name}")
            if not data["chat_id"].strip() or data["vertical"] not in VERTICALS:
                raise ValueError(f"Invalid identifier or vertical at row {row_id} in {path.name}")
            try:
                messages = json.loads(data["payload"])
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid payload JSON at row {row_id} in {path.name}") from error
            if not isinstance(messages, list) or any(
                not isinstance(message, dict)
                or not isinstance(message.get("side"), bool)
                or not isinstance(message.get("text"), str)
                for message in messages
            ):
                raise ValueError(f"Invalid messages at row {row_id} in {path.name}")
            if "target" in data and not data["target"].strip():
                raise ValueError(f"Empty target at row {row_id} in {path.name}")
            rows.append({**data, "row_id": row_id, "payload": messages})
    return rows


def score(rows, predictions):
    """Return the official macro-F1 and the P, T, C counts for each vertical."""
    if len(rows) != len(predictions):
        raise ValueError("There must be exactly one prediction per labeled row")
    counts = {vertical: {"P": 0, "T": 0, "C": 0} for vertical in VERTICALS}
    for row, prediction in zip(rows, predictions, strict=True):
        if not isinstance(prediction, str) or not prediction.strip():
            raise ValueError("Predictions must be nonempty strings")
        target = row["target"]
        group = counts[row["vertical"]]
        group["P"] += prediction != NO_PRICE
        group["T"] += target != NO_PRICE
        group["C"] += target != NO_PRICE and prediction == target

    per_vertical = {}
    for vertical, group in counts.items():
        denominator = group["P"] + group["T"]
        per_vertical[vertical] = 2 * group["C"] / denominator if denominator else 0.0
    return {
        "macro_f1": sum(per_vertical.values()) / len(VERTICALS),
        "per_vertical": per_vertical,
        "counts": counts,
    }


def _dialogue_groups(rows):
    # Group transitively when rows share an ID or a normalized role-aware dialogue.
    parents = list(range(len(rows)))
    by_id = {}
    by_dialogue = {}

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, row in enumerate(rows):
        dialogue = tuple(
            (
                message["side"],
                " ".join(unicodedata.normalize("NFKC", message["text"]).casefold().split()),
            )
            for message in row["payload"]
        )
        for previous in (
            by_id.setdefault(row["chat_id"], index),
            by_dialogue.setdefault(dialogue, index),
        ):
            parents[root(index)] = root(previous)
    return [root(index) for index in range(len(rows))]


def make_folds(rows):
    """Keep grouped duplicates together and stratify by vertical and target presence."""
    from sklearn.model_selection import StratifiedGroupKFold

    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=FOLD_SEED)
    strata = [f"{row['vertical']}:{row['target'] != NO_PRICE}" for row in rows]
    groups = _dialogue_groups(rows)
    return {
        rows[index]["row_id"]: fold
        for fold, (_, indices) in enumerate(splitter.split(rows, strata, groups))
        for index in indices
    }


def load_folds(path):
    assignments = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["row_id", "fold"]:
            raise ValueError("Expected fold columns row_id,fold")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError("Invalid fold row")
            row_id, fold = int(row["row_id"]), int(row["fold"])
            if row_id < 0 or row_id in assignments or not 0 <= fold < N_FOLDS:
                raise ValueError("Duplicate row ID or invalid fold")
            assignments[row_id] = fold
    return assignments


def check_folds(rows, assignments):
    if set(assignments) != {row["row_id"] for row in rows}:
        raise ValueError("Fold rows do not match train.csv")
    if set(assignments.values()) != set(range(N_FOLDS)):
        raise ValueError("All five folds must be present")
    groups = {}
    for row, group in zip(rows, _dialogue_groups(rows), strict=True):
        fold = assignments[row["row_id"]]
        if groups.setdefault(group, fold) != fold:
            raise ValueError("Duplicate dialogue group spans multiple folds")
    return dict(sorted(Counter(assignments.values()).items()))


def _write_folds(path, assignments):
    with _atomic_output(path) as stream:
        writer = csv.writer(stream)
        writer.writerow(("row_id", "fold"))
        writer.writerows(sorted(assignments.items()))


def _predictions_by_key(path, key, *, strict_header=False):
    predictions = {}
    with Path(path).open(encoding="utf-8" if strict_header else "utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        if strict_header and fields != ["chat_id", "target_price"]:
            raise ValueError("Expected exact answer header chat_id,target_price")
        if len(fields) != len(set(fields)) or not {key, "target_price"}.issubset(fields):
            raise ValueError(f"Expected columns {key} and target_price")
        for line, row in enumerate(reader, start=2):
            if None in row or None in row.values() or not row[key].strip():
                raise ValueError(f"Invalid prediction record {line}")
            identifier = int(row[key]) if key == "row_id" else row[key]
            if identifier in predictions or not row["target_price"].strip():
                raise ValueError(f"Duplicate ID or empty prediction at record {line}")
            predictions[identifier] = row["target_price"]
    return predictions


def _align_predictions(rows, predictions, key):
    identifiers = [row[key] for row in rows]
    unique = set(identifiers)
    if len(identifiers) != len(unique):
        raise ValueError(f"Input IDs are not unique for {key}; use row_id for labeled splits")
    missing = len(unique - predictions.keys())
    unexpected = len(predictions.keys() - unique)
    if missing or unexpected:
        raise ValueError(f"Prediction ID mismatch: {missing} missing, {unexpected} unexpected")
    return [predictions[identifier] for identifier in identifiers]


def check_buyer_surfaces(rows, predictions):
    """Reject output strings that cannot be copied from a buyer's own message."""
    failures = []
    for index, (row, prediction) in enumerate(zip(rows, predictions, strict=True)):
        if prediction != NO_PRICE and not any(
            not message["side"] and prediction in message["text"]
            for message in row["payload"]
        ):
            failures.append(row.get("row_id", index))
    if failures:
        sample = ", ".join(map(str, failures[:20]))
        raise ValueError(
            f"{len(failures)} prices are not literal buyer substrings"
            f" (zero-based test row IDs: {sample})"
        )


def validate_answer(rows, path, *, require_buyer_surfaces=False):
    """Check the official header, exact test IDs, and optionally buyer substrings."""
    predictions = _predictions_by_key(path, "chat_id", strict_header=True)
    aligned = _align_predictions(rows, predictions, "chat_id")
    if require_buyer_surfaces:
        check_buyer_surfaces(rows, aligned)
    return len(predictions)


def write_answer(rows, predictions, path):
    """Write the official answer CSV. Matching and quoting use the original strings."""
    if len(rows) != len(predictions):
        raise ValueError("There must be exactly one prediction per test row")
    if len({row["chat_id"] for row in rows}) != len(rows):
        raise ValueError("Test IDs must be unique")
    if any(not isinstance(value, str) or not value.strip() for value in predictions):
        raise ValueError("Predictions must be nonempty strings")
    with _atomic_output(Path(path)) as stream:
        writer = csv.writer(stream)
        writer.writerow(("chat_id", "target_price"))
        writer.writerows((row["chat_id"], value) for row, value in zip(rows, predictions, strict=True))


@contextmanager
def _atomic_output(destination, *, binary=False):
    settings = {"mode": "wb"} if binary else {"mode": "w", "encoding": "utf-8", "newline": ""}
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False, **settings) as output:
        temporary = Path(output.name)
        try:
            yield output
            output.close()
            temporary.replace(destination)
        finally:
            output.close()
            temporary.unlink(missing_ok=True)


def prepare(data_dir, splits):
    """Extract only the explicitly requested official CSV splits."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    archive_path = data_dir / "avito.zip"
    missing = [f"{split}.csv" for split in splits if not (data_dir / f"{split}.csv").exists()]
    if missing:
        if not archive_path.exists():
            request = Request(ARCHIVE_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urlopen(request, timeout=60) as source, _atomic_output(archive_path, binary=True) as output:
                shutil.copyfileobj(source, output)
        with ZipFile(archive_path) as archive:
            for name in missing:
                with archive.open(name) as source, _atomic_output(data_dir / name, binary=True) as output:
                    shutil.copyfileobj(source, output)
    return [data_dir / f"{split}.csv" for split in splits]


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare_parser = commands.add_parser("prepare", help="Download data and extract selected CSVs")
    prepare_parser.add_argument("--data-dir", type=Path, default=Path("data"))
    prepare_parser.add_argument("--split", choices=("train", "val", "test"), action="append")

    folds_parser = commands.add_parser("folds", help="Generate fixed grouped training folds")
    folds_parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    folds_parser.add_argument("--output", type=Path, default=Path("data/folds.csv"))

    check_folds_parser = commands.add_parser("check-folds", help="Verify training fold assignments")
    check_folds_parser.add_argument("--train", type=Path, required=True)
    check_folds_parser.add_argument("--folds", type=Path, required=True)

    score_parser = commands.add_parser("score", help="Score a labeled prediction CSV")
    score_parser.add_argument("--labels", type=Path, required=True)
    score_parser.add_argument("--predictions", type=Path, required=True)
    score_parser.add_argument("--id-column", choices=("row_id", "chat_id"), default="row_id")
    score_parser.add_argument("--fold", type=int, choices=range(N_FOLDS))
    score_parser.add_argument("--folds", type=Path, default=Path("data/folds.csv"))

    check_parser = commands.add_parser("check-answer", help="Validate an answer CSV against test IDs")
    check_parser.add_argument("--test", type=Path, default=Path("data/test.csv"))
    check_parser.add_argument("--answer", type=Path, default=Path("answer.csv"))

    answer_parser = commands.add_parser("make-answer", help="Materialize an answer CSV from predictions")
    answer_parser.add_argument("--test", type=Path, required=True)
    answer_parser.add_argument("--predictions", type=Path, required=True)
    answer_parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "prepare":
        for path in prepare(args.data_dir, args.split or ["train"]):
            print(f"{path} SHA-256 {_sha256(path)}")
    elif args.command == "folds":
        rows = load_rows(args.train)
        assignments = make_folds(rows)
        _write_folds(args.output, assignments)
        print(json.dumps({
            "seed": FOLD_SEED,
            "sizes": dict(sorted(Counter(assignments.values()).items())),
            "sha256": _sha256(args.output),
        }))
    elif args.command == "check-folds":
        print(json.dumps({"sizes": check_folds(load_rows(args.train), load_folds(args.folds))}))
    elif args.command == "score":
        rows = load_rows(args.labels)
        if args.fold is not None:
            assignments = load_folds(args.folds)
            if assignments.keys() != {row["row_id"] for row in rows}:
                raise ValueError("Fold rows do not match the labeled input")
            rows = [row for row in rows if assignments[row["row_id"]] == args.fold]
        predictions = _predictions_by_key(args.predictions, args.id_column)
        aligned = _align_predictions(rows, predictions, args.id_column)
        print(json.dumps(score(rows, aligned), indent=2))
    elif args.command == "make-answer":
        rows = load_rows(args.test)
        predictions = _predictions_by_key(args.predictions, "chat_id")
        aligned = _align_predictions(rows, predictions, "chat_id")
        check_buyer_surfaces(rows, aligned)
        write_answer(rows, aligned, args.output)
        print(f"Wrote {validate_answer(rows, args.output, require_buyer_surfaces=True)} rows to {args.output}")
    else:
        row_count = validate_answer(load_rows(args.test), args.answer, require_buyer_surfaces=True)
        print(f"Valid answer with {row_count} rows")


if __name__ == "__main__":
    main()
