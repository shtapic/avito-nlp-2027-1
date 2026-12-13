"""Rebuild History A + ru_gate from CPU artifacts and QA predictions.

Supports retrained CPU artifacts or original frozen artifacts via run_original.py.
No test split is accessed unless the caller explicitly passes it to predict.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from avito_baseline import (CATEGORICAL, feature_block, make_model, rank_predictions,
                            render_predictions, write_predictions)
from avito_baseline_calibration import read_files
from avito_data import load_rows, load_folds, check_buyer_surfaces, score, write_answer, _dialogue_groups
from avito_ensemble import matched_examples, predict_rankings, read_source, save_predictions
from avito_history import history
from avito_presence import evaluate as fit_gate, predict as predict_gate
from avito_sparse import apply_thresholds

SERVICES_THRESHOLD = 0.28016277931080497


def command(module, *args):
    subprocess.run([sys.executable, str(ROOT / 'src' / ('avito_' + module + '.py')), *map(str, args)],
                   cwd=ROOT / 'src', check=True)


def features(rows, with_history):
    X, ids, y, texts, _ = feature_block(rows)
    if with_history and len(X):
        extra = pd.DataFrame([f for row in rows for f in history(row)], dtype=np.float32)
        if extra.shape != (len(X), 30):
            raise ValueError('History features do not match base candidates')
        X = pd.concat([X, extra], axis=1)
    return X, ids, y, texts


def fit(args):
    work, cpu = args.work.resolve(), args.cpu_run.resolve()
    rows = load_rows(args.train)
    folds = load_folds(args.folds)
    if set(folds) != {r['row_id'] for r in rows} or set(folds.values()) != set(range(5)):
        raise ValueError('Expected five complete folds')
    group_folds = {}
    for row, group in zip(rows, _dialogue_groups(rows), strict=True):
        f = folds[row['row_id']]
        if group_folds.setdefault(group, f) != f:
            raise ValueError('Dialogue group crosses folds')
    if folds != load_folds(cpu / 'folds.csv'):
        raise ValueError('CPU and History folds differ')
    base_raw = cpu / 'baseline_oof_v1/catboost'
    base_gate = cpu / 'baseline_oof_intent_gate/predictions.csv'
    # Validate QA identities before expensive training.
    source = read_source(args.tiny_oof, None)
    examples, _ = matched_examples(rows, {'tiny': source})
    if len(examples) != len(rows):
        raise ValueError('Tiny QA OOF must cover all train rows')
    work.mkdir(parents=True, exist_ok=False)
    hist = work / 'history'
    hist.mkdir()
    X, ids, y, texts = features(rows, True)
    assignments = np.asarray([folds[int(i)] for i in ids])
    p = np.full(len(ids), np.nan)
    cfg = SimpleNamespace(iterations=args.iterations, depth=7, learning_rate=.075, seed=42, threads=args.threads)
    for fold in range(5):
        train = assignments != fold
        dev = ~train
        model = make_model(cfg)
        model.fit(X.loc[train], y[train], cat_features=list(CATEGORICAL))
        model.save_model(str(hist / f'fold_{fold}.cbm'))
        p[dev] = model.predict_proba(X.loc[dev], thread_count=args.threads)[:, 1]
        print(f'History fold {fold} fitted', flush=True)
    if not np.isfinite(p).all():
        raise ValueError('Missing OOF scores')
    ranked, tops = rank_predictions(rows, folds, range(len(ids)), p, ids, texts)
    write_predictions(hist / 'oof', render_predictions(rows, tops, lambda _: .5), ranked)
    (hist / "gate").mkdir()
    tops, ranked = read_files(hist / "oof")
    fit_gate(rows, tops, ranked, hist / 'gate', time.monotonic())
    command('sparse', '--train', args.train.resolve(), '--folds', args.folds.resolve(), '--oof', '--out', work / 'sparse_oof.csv', '--threads', args.threads)
    command('sparse', '--train', args.train.resolve(), '--folds', args.folds.resolve(), '--fit-only', '--save-model', work / 'sparse.joblib', '--threads', args.threads)
    # A must be fitted using original CPU CatBoost, not History CatBoost.
    command('nested_meta', '--rows', args.train.resolve(), '--folds', args.folds.resolve(),
            '--source', f'catboost={base_gate}', '--candidates', f'catboost={base_raw / "candidates.csv"}',
            '--source', f'sparse={work / "sparse_oof.csv"}', '--source', f'tiny={args.tiny_oof.resolve()}',
            '--output', work / 'A', '--save-model')
    print('History and A fitted. Original QA weights were not recreated by this command.')


def rank_split(rows, model_dir, gate_path, dest, with_history, threads):
    X, ids, _, texts = features(rows, with_history)
    probs = np.zeros(len(ids))
    for fold in range(5):
        model_path = model_dir[fold] if isinstance(model_dir, (tuple, list)) else model_dir / f'fold_{fold}.cbm'
        model = CatBoostClassifier().load_model(str(model_path))
        if len(ids):
            if list(model.feature_names_) != list(X.columns):
                raise ValueError('CatBoost feature mismatch')
            probs += model.predict_proba(X, thread_count=threads)[:, 1]
    ranked, tops = rank_predictions(rows, {}, range(len(ids)), probs / 5, ids, texts)
    write_predictions(dest / 'raw', render_predictions(rows, tops, lambda _: .5), ranked)
    # Match original transfer: re-read exported rankings before Gate inference.
    tops, ranked = read_files(dest / 'raw')
    predict_gate(rows, tops, ranked, dest / 'gate', gate_path)


def read_aligned(path, rows):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        records = {}
        for record in csv.DictReader(stream):
            i = int(record['row_id'])
            if i in records:
                raise ValueError(f'Duplicate row_id: {path}')
            records[i] = record
    if set(records) != {r['row_id'] for r in rows}:
        raise ValueError(f'Incomplete predictions: {path}')
    for r in rows:
        record = records[r['row_id']]
        if (record['chat_id'], record['vertical']) != (r['chat_id'], r['vertical']):
            raise ValueError(f'Identity mismatch: {path}')
    return records


def service_answer(gate, qa):
    text = gate['top_text']
    if text == 'NONE':
        return 'NONE'
    margins = {}
    for item in json.loads(qa['nbest']):
        if item['text'] != 'NONE':
            m = float(item['score'])
            if not math.isfinite(m):
                raise ValueError('Nonfinite QA margin')
            margins[item['text']] = max(m, margins.get(item['text'], -math.inf))
    origin = max([0.0, *margins.values()])
    terms = {t: math.exp(v-origin) for t, v in margins.items()}
    support = terms.get(text, 0.0) / (math.exp(-origin) + sum(terms.values()))
    combined = (2 * float(gate['confidence']) + support) / 3
    return text if combined >= SERVICES_THRESHOLD else 'NONE'


def predict(args):
    models, cpu, dest = args.work.resolve(), args.cpu_run.resolve(), args.output.resolve()
    rows = load_rows(args.rows)
    qa = read_aligned(args.ru, rows)
    read_aligned(args.tiny, rows)
    dest.mkdir(parents=True, exist_ok=False)
    rank_split(rows, cpu / 'baseline_oof_v1/catboost', cpu / 'baseline_oof_intent_gate/gate_with_presence.joblib', dest / 'control', False, args.threads)
    history_models = getattr(args, 'history_models', models / 'history')
    history_gate = getattr(args, 'history_gate', models / 'history/gate/gate_with_presence.joblib')
    sparse_model = getattr(args, 'sparse_model', models / 'sparse.joblib')
    ensemble_dir = getattr(args, 'ensemble_dir', models / 'A')
    rank_split(rows, history_models, history_gate, dest / 'history', True, args.threads)
    command('sparse', '--model', sparse_model, '--predict', args.rows.resolve(), '--out', dest / 'sparse.csv', '--threads', args.threads)
    sources = {'catboost': read_source(dest / 'history/gate/predictions.csv', dest / 'history/raw/candidates.csv'),
               'sparse': read_source(dest / 'sparse.csv', None), 'tiny': read_source(args.tiny, None)}
    examples, _ = matched_examples(rows, sources)
    if len(examples) != len(rows):
        raise ValueError('Missing A inputs')
    frozen = joblib.load(ensemble_dir / 'nested_ensemble.joblib')
    metrics = json.loads((ensemble_dir / 'metrics.json').read_text())
    thresholds = metrics['final_thresholds']['blend_vertical']
    ranks = predict_rankings(frozen['models'], examples)['blend']
    values = apply_thresholds(rows, ranks, thresholds)
    a = dest / 'history_a.csv'
    save_predictions(a, zip(rows, ranks, values, strict=True), {})
    command('ru_blend', '--a', a, '--qa', args.ru.resolve(), '--output', dest / 'history_ru_a.csv', '--a-metrics', ensemble_dir / 'metrics.json', '--threshold-mode', 'A')
    hybrid = read_aligned(dest / 'history_ru_a.csv', rows)
    gate = read_aligned(dest / 'control/gate/predictions.csv', rows)
    predictions = []
    for r in rows:
        i = r['row_id']
        if r['vertical'] == 'Services':
            value = service_answer(gate[i], qa[i])
        elif r['vertical'] == 'Realty':
            value = gate[i]['target_price']
        else:
            value = hybrid[i]['target_price']
        predictions.append(value)
    check_buyer_surfaces(rows, predictions)
    write_answer(rows, predictions, dest / 'answer.csv')
    if rows and 'target' in rows[0]:
        report = score(rows, predictions)
        (dest / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(report, indent=2))
    print(dest / 'answer.csv')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    for mode in ('fit', 'predict'):
        s = sub.add_parser(mode)
        s.add_argument('--work', type=Path, required=True)
        s.add_argument('--cpu-run', type=Path, required=True)
        s.add_argument('--threads', type=int, default=2)
        if mode == 'fit':
            s.add_argument('--train', type=Path, required=True)
            s.add_argument('--folds', type=Path, required=True)
            s.add_argument('--tiny-oof', type=Path, required=True)
            s.add_argument('--iterations', type=int, default=550)
        else:
            s.add_argument('--rows', type=Path, required=True)
            s.add_argument('--tiny', type=Path, required=True)
            s.add_argument('--ru', type=Path, required=True)
            s.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.work.resolve().is_relative_to(ROOT) or (args.mode == 'predict' and args.output.resolve().is_relative_to(ROOT)):
        p.error('Keep models and predictions outside the repository')
    (fit if args.mode == 'fit' else predict)(args)


if __name__ == '__main__':
    main()
