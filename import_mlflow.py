"""Create native MLflow experiment runs from verified evidence files (not synthetic scores).
Prerequisite: pip install -r requirements.txt
Usage: python import_mlflow.py
Run this once in your own Python environment. MLflow is unavailable in the artifact-building environment.
"""
import sys
from halden.common import ROOT, RESULTS, read_json

try:
    import mlflow
except ImportError as e:
    print('MLflow not installed. Run: python -m pip install mlflow\n'
          'Recorded experiments remain in results/experiments.json (real measurements).')
    raise SystemExit(1)

uri=(ROOT/'mlruns').resolve().as_uri()
mlflow.set_tracking_uri(uri)
mlflow.set_experiment('Halden Credit - Complaint Desk Triage')
records=read_json(RESULTS/'experiments.json',[])
if not records: raise RuntimeError('No experiment evidence. Run python run_offline.py first.')
print('Recording',len(records),'experiments into',uri)
for record in records:
    with mlflow.start_run(run_name=record['name']):
        mlflow.set_tag('source','real measured experiment output')
        mlflow.set_tag('pipeline','halden_credit')
        for key,val in record['parameters'].items():
            mlflow.log_param(key,str(val))
        for key,val in record['metrics'].items():
            mlflow.log_metric(key,float(val))
        for filename in record['artifacts']:
            p=ROOT/filename
            if p.is_file():
                mlflow.log_artifact(str(p),artifact_path='evidence')
        mlflow.log_dict(record,'evidence/experiment_manifest.json')
        print('  logged',record['name'])
print('DONE. View with: mlflow ui --backend-store-uri ./mlruns --port 5000')
