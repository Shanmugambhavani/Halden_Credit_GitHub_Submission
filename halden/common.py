"""Shared constants and safe reproducibility helpers for the Halden assignment."""
from pathlib import Path
import json
import sys
import datetime as dt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
MODELS = ROOT / 'models'
RESULTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)
SEED = 42
DESKS = [
    'Credit reporting', 'Debt collection', 'Cards', 'Bank and transfers',
    'Mortgage', 'Student loan', 'Vehicle loan', 'Other lending'
]


def write_json(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')


def read_json(path, default=None):
    p = Path(path)
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else default


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def stats(y_true, pred):
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
    valid = [p if p in DESKS else '__INVALID__' for p in pred]
    result = {
        'count': int(len(y_true)),
        'correct': int(sum(a == b for a, b in zip(y_true, valid))),
        'accuracy': float(accuracy_score(y_true, valid)),
        'macro_f1': float(f1_score(y_true, valid, labels=DESKS, average='macro', zero_division=0)),
        'misroutes_per_1000': float(1000 * (1 - accuracy_score(y_true, valid))),
        'unparseable': int(sum(p == '__INVALID__' for p in valid)),
        'labels': DESKS,
        'confusion_matrix': confusion_matrix(y_true, valid, labels=DESKS + ['__INVALID__']).tolist(),
        'per_desk': classification_report(y_true, valid, labels=DESKS, output_dict=True, zero_division=0)
    }
    return result


def add_experiment(name, parameters, metrics, artifact_files, metadata=None):
    """Write verifiable offline evidence. Import it into native MLflow with import_mlflow.py.
    This DOES NOT claim an MLflow run exists before import.
    """
    path = RESULTS / 'experiments.json'
    records = read_json(path, [])
    records = [r for r in records if r['name'] != name]
    records.append({
        'name': name, 'recorded_at': now(),
        'parameters': parameters,
        'metrics': {k: float(v) for k, v in metrics.items() if isinstance(v, (float, int))},
        'artifacts': [str(Path(p).relative_to(ROOT)) for p in artifact_files if Path(p).exists()],
        'metadata': metadata or {}
    })
    write_json(path, records)
