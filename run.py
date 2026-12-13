"""Train on grouped folds, evaluate on validation, then export test answers."""
import argparse
from pathlib import Path
import subprocess
import shutil
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "src"


def run(module, *args):
    subprocess.run([sys.executable, str(SOURCE / ("avito_" + module + ".py")), *map(str, args)],
                   cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory with the three original CSV files")
    parser.add_argument("--work", type=Path, required=True, help="New directory outside the repository")
    parser.add_argument("--models", type=Path, help="Reuse a previous work directory's fitted models")
    parser.add_argument("--validation-only", action="store_true", help="Train and score val without accessing test.csv")
    parser.add_argument("--folds", type=Path, help="Existing row_id,fold assignments for train.csv")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--iterations", type=int, default=550)
    args = parser.parse_args()
    if args.threads < 1 or args.iterations < 1:
        parser.error("threads and iterations must be positive")
    if args.models and args.folds:
        parser.error("--folds is only used when training")
    data, work = args.data.resolve(), args.work.resolve()
    if work.is_relative_to(ROOT):
        parser.error("Choose a work directory outside the source tree")
    train, val = data / "train.csv", data / "val.csv"
    splits = [val] if args.validation_only else [val, data / "test.csv"]
    for path in splits + ([] if args.models else [train]):
        if not path.is_file():
            parser.error(f"Missing file: {path}")
    work.mkdir(parents=True, exist_ok=False)
    models = args.models.resolve() if args.models else work
    cat = models / "baseline_oof_v1"
    gate = models / "baseline_oof_intent_gate"
    if not args.models:
        folds = work / "folds.csv"
        if args.folds:
            shutil.copyfile(args.folds, folds)
            run("data", "check-folds", "--train", train, "--folds", folds)
        else:
            run("data", "folds", "--train", train, "--output", folds)
        run("baseline", "evaluate", "--train", train, "--folds", folds, "--eval-folds", "all",
            "--model", "catboost", "--save-models", "--output", cat,
            "--threads", args.threads, "--iterations", args.iterations)
        run("presence", "--data", train, "--predictions", cat / "catboost", "--output", gate)
    weights = [arg for i in range(5) for arg in ("--fitted", cat / "catboost" / f"fold_{i}.cbm")]
    for path in splits:
        dest = work / path.stem
        run("baseline", "predict", "--data", path, "--output", dest / "catboost",
            "--calibration", cat / "metrics.json", "--threads", args.threads, *weights)
        run("presence", "--data", path, "--predictions", dest / "catboost",
            "--output", dest / "gate", "--fitted", gate / "gate_with_presence.joblib")
        predictions = dest / "gate" / "predictions.csv"
        if path == val:
            run("data", "score", "--labels", val, "--predictions", predictions)
    if args.validation_only:
        print(f"Validation predictions: {predictions}")
        return
    test = splits[-1]
    answer = work / "answer.csv"
    run("data", "make-answer", "--test", test, "--predictions", predictions, "--output", answer)
    run("data", "check-answer", "--test", test, "--answer", answer)
    print(answer)


if __name__ == "__main__":
    main()
