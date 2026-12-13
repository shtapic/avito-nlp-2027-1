"""Replay the frozen original hybrid from an existing, trusted runs directory."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent


def paths(runs):
    return {
        'history_models': [runs / 'dec12_v2_history/history.cbm', *[runs / f'dec12_v2_history/oof/fold_{i}.cbm' for i in range(1, 5)]],
        'history_gate': runs / 'sol_transfer/history_gate_oof/gate_with_presence.joblib',
        'sparse_model': runs / 'sparse_frozen.joblib',
        'ensemble_dir': runs / 'ensemble_nested_tiny_gate',
    }


def qa_args(runs, rows, output, kind, device, threads):
    tiny = kind == 'tiny'
    base = runs / ('qa_assets/rubert-tiny2' if tiny else 'qa_assets/ruRoberta-large')
    checkpoints = [runs / f'qa_tiny_fold{i}/epoch3.safetensors' for i in range(5)] if tiny else [runs / 'dec12_roberta/run/epoch4.safetensors']
    args = ['--model', base, '--predict-file', rows, '--output', output,
            '--device', device, '--threads', threads, '--seed', 42,
            '--max-length', 224, '--stride', 80, '--decode-top', 12,
            '--span-width', 12, '--nbest', 8, '--threshold', 0,
            '--eval-batch-size', 24 if tiny else 12]
    for checkpoint in checkpoints:
        args += ['--checkpoint', checkpoint]
    return args, [base / 'config.json', base / 'model.safetensors', *checkpoints]


def check_files(files):
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError('Missing original artifacts:\n' + '\n'.join(missing))


def verify(runs):
    hashes = json.loads((ROOT / 'original_model_hashes.json').read_text(encoding='utf-8'))
    for name, expected in hashes.items():
        with (runs / name).open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != expected:
            raise ValueError(f'Original artifact hash mismatch: {name}')
    print(f'Verified {len(hashes)} original artifact hashes', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, default=ROOT / 'runs', help='Bundled runs directory or original external runs directory')
    p.add_argument('--rows', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--qa-python', default=sys.executable, help='Python interpreter with QA dependencies')
    p.add_argument('--tiny-device', choices=['cpu', 'cuda', 'auto'], default='cpu')
    p.add_argument('--ru-device', choices=['cpu', 'cuda', 'auto'], default='cuda')
    p.add_argument('--threads', type=int, default=3)
    p.add_argument('--check-only', action='store_true', help='Verify artifacts without reading input rows or running QA')
    p.add_argument('--resume-qa', action='store_true', help='Reuse both QA predictions in output; use exactly the same input rows and original weights')
    a = p.parse_args()
    runs, output, rows = a.runs.resolve(), a.output.resolve(), a.rows.resolve()
    if output.is_relative_to(ROOT) or output.is_relative_to(runs):
        p.error('Keep outputs outside the repository and weights directory')
    if runs.is_relative_to(ROOT) and runs != ROOT / 'runs':
        p.error('Bundled weights must be in runs/ at repository root')
    if not a.check_only:
        if a.resume_qa:
            if not output.is_dir():
                p.error('--resume-qa requires an existing output directory')
            if (output / 'hybrid').exists():
                p.error('Hybrid output already exists; move it aside before resuming')
        elif output.exists():
            p.error('Output directory must not already exist; use --resume-qa for completed QA')
    m = paths(runs)
    files = [*m['history_models'], m['history_gate'], m['sparse_model'],
             m['ensemble_dir'] / 'nested_ensemble.joblib', m['ensemble_dir'] / 'metrics.json',
             runs / 'baseline_oof_intent_gate/gate_with_presence.joblib',
             *[runs / f'baseline_oof_v1/catboost/fold_{i}.cbm' for i in range(5)]]
    jobs = []
    for kind, device, threads in [('tiny', a.tiny_device, 10), ('ru', a.ru_device, 2)]:
        args, required = qa_args(runs, rows, output / kind, kind, device, threads)
        files += required
        jobs.append(args)
    check_files(files)
    verify(runs)
    if a.check_only:
        return
    if not rows.is_file():
        p.error('Input rows file not found')
    # Fail before the expensive neural inference if CPU dependencies are missing.
    from run_best import predict, read_aligned
    from avito_data import load_rows
    if a.resume_qa:
        cached = [output / kind / 'predictions.csv' for kind in ('tiny', 'ru')]
        check_files(cached)
        input_rows = load_rows(rows)
        for path in cached:
            read_aligned(path, input_rows)
        print('Reusing both saved QA predictions; skipping neural inference', flush=True)
    else:
        for args in jobs:
            subprocess.run([a.qa_python, str(ROOT / 'src/avito_qa.py'), *map(str, args)], check=True, cwd=ROOT)
    predict(SimpleNamespace(rows=rows, work=runs, cpu_run=runs, output=output / 'hybrid',
                            tiny=output / 'tiny/predictions.csv', ru=output / 'ru/predictions.csv',
                            threads=a.threads, **m))
    print('Final answer:', output / 'hybrid/answer.csv')


if __name__ == '__main__':
    main()
