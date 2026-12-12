"""Reproducible C1-C2, B1-B2, A3 and partial Bonus analyses without an API key.
Run from the project folder: python run_offline.py
This script intentionally DOES NOT inspect eval_pool.csv.
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from halden.common import ROOT, DATA, RESULTS, MODELS, DESKS, SEED, write_json, stats, add_experiment


def make_model(params):
    return Pipeline([
        ('tfidf', TfidfVectorizer(
            ngram_range=tuple(params['ngram_range']),
            max_features=params['max_features'],
            min_df=params['min_df'],
            sublinear_tf=True
        )),
        ('logistic', LogisticRegression(
            C=params['C'],
            class_weight=params['class_weight'],
            solver='lbfgs', max_iter=600,
            random_state=SEED
        ))
    ])


def save_confusion(cm, title, dest, labels=DESKS):
    fig, ax = plt.subplots(figsize=(10.5, 7.6))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(len(labels)), labels, rotation=50, ha='right')
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel('Predicted desk')
    ax.set_ylabel('Actual desk')
    ax.set_title(title)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = cm[i,j]
            if val:
                ax.text(j,i,str(int(val)), ha='center',va='center',fontsize=8,
                        color='white' if val >= max(1, np.max(cm)*0.5) else '#253149')
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    fig.tight_layout()
    fig.savefig(dest, dpi=140)
    plt.close(fig)


def audit(df):
    shares = df['desk'].value_counts().reindex(DESKS,fill_value=0)
    text = df['narrative'].fillna('')
    first60 = text.str[:60]
    duplicated = first60.duplicated(keep=False)
    info = {
        'rows': int(len(df)),
        'columns': list(df.columns),
        'missing_narratives': int(df['narrative'].isna().sum()),
        'desk_counts': {k:int(v) for k,v in shares.items()},
        'desk_shares': {k:float(v / len(df)) for k,v in shares.items()},
        'majority_desk': shares.idxmax(),
        'majority_baseline_accuracy': float(shares.max()/len(df)),
        'narrative_median_characters': float(text.str.len().median()),
        'narrative_p99_characters': float(text.str.len().quantile(.99)),
        'mask_XXXX_count': int(text.str.contains('XXXX',regex=False).sum()),
        'mask_XXXX_share': float(text.str.contains('XXXX',regex=False).mean()),
        'rows_with_duplicate_first60': int(duplicated.sum()),
        'unique_openings_repeated': int(first60[duplicated].nunique()),
        'casefold_duplicate_first60_rows': int(first60.str.casefold().duplicated(keep=False).sum())
    }
    write_json(RESULTS/'audit.json', info)
    pd.DataFrame({'desk':shares.index,'count':shares.values,'share':shares.values/len(df)}).to_csv(RESULTS/'desk_mix.csv',index=False)
    print('C1 audit:',json.dumps({k:v for k,v in info.items() if k not in ['desk_counts','desk_shares']}, indent=2))
    return info


def train_once(name, params, X_train, y_train, X_test, y_test, ids, save_model=False):
    print('Training',name,flush=True)
    clf=make_model(params)
    clf.fit(X_train,y_train)
    predicted=clf.predict(X_test)
    report=stats(y_test.tolist(),predicted.tolist())
    selected={k:report[k] for k in ['accuracy','macro_f1','misroutes_per_1000','unparseable']}
    full={**report,'name':name,'parameters':params,'seed':SEED,
          'split':'stratified_80_20' if not name.startswith('grouped') else 'opening_grouped_80_20'}
    report_path=RESULTS/(name+'_metrics.json')
    prediction_path=RESULTS/(name+'_predictions.csv')
    confusion_path=RESULTS/(name+'_confusion.png')
    write_json(report_path,full)
    pd.DataFrame({'complaint_id':ids, 'actual_desk':y_test.values, 'predicted_desk':predicted,
                  'correct':predicted==y_test.values,
                  'narrative':X_test.values}).to_csv(prediction_path,index=False)
    cm=np.array(report['confusion_matrix'])[:8,:8]
    save_confusion(cm, name.replace('_',' ').title(),confusion_path)
    add_experiment(name, {**params,'seed':SEED,'split':full['split']},selected,
                   [report_path,prediction_path,confusion_path],
                   {'evidence_status':'measured locally; awaiting native MLflow import'})
    if save_model:
        joblib.dump(clf, MODELS/(name+'.joblib'),compress=3)
    print(name, {k:round(v,4) if isinstance(v,float) else v for k,v in selected.items()},flush=True)
    return clf, report


def error_analysis(df, best_name, report):
    predictions=pd.read_csv(RESULTS/(best_name+'_predictions.csv'))
    mistakes=predictions[predictions.actual_desk!=predictions.predicted_desk].copy()
    cross={}
    for _,r in mistakes.iterrows():
        pair=tuple(sorted((r['actual_desk'],r['predicted_desk'])))
        cross[pair]=cross.get(pair,0)+1
    ranked=sorted(cross.items(),key=lambda x:-x[1])
    top=[]
    for (a,b),n in ranked[:3]:
        rows=mistakes[(mistakes.actual_desk.isin([a,b]))&(mistakes.predicted_desk.isin([a,b]))]
        samples=[]
        for _,r in rows.head(5).iterrows():
            samples.append({'complaint_id':int(r['complaint_id']), 'actual':r['actual_desk'],
                           'predicted':r['predicted_desk'],
                           'narrative_excerpt':str(r['narrative'])[:600]})
        top.append({'pair':[a,b],'confused_count':int(n),'examples':samples,
                    'learner_cause_explanation':'REVIEW TEXT: write a specific, evidence-based cause.'})
    write_json(RESULTS/'error_analysis.json',{'three_most_confused_pairs':top})
    lines=['# B2 - Three most confused desk pairs','',
           'These are measured errors, not invented cases. Read each example before writing the cause.','']
    for rec in top:
        lines.append(f"## {rec['pair'][0]} vs {rec['pair'][1]} ({rec['confused_count']} mistakes)")
        for e in rec['examples']:
            lines.append(f"- ID {e['complaint_id']} | actual **{e['actual']}** | predicted **{e['predicted']}**: {e['narrative_excerpt'][:300].replace(chr(10),' ')}...")
        lines.append('**Specific cause (fill from the cases above):** ______________________')
        lines.append('')
    (RESULTS/'error_analysis_review.md').write_text('\n'.join(lines),encoding='utf-8')
    return top


def drift_check(model, df, heldout_report, audit_info):
    drift=pd.read_csv(DATA/'drift_window.csv')
    pred=model.predict(drift['narrative'].fillna(''))
    rpt=stats(drift['desk'].tolist(),pred.tolist())
    mix=drift['desk'].value_counts(normalize=True).reindex(DESKS,fill_value=0)
    baseline=pd.Series(audit_info['desk_shares']).reindex(DESKS,fill_value=0)
    table=pd.DataFrame({'desk':DESKS,'train_share':baseline.values,'drift_share':mix.values,
                        'change_pp':(mix.values-baseline.values)*100})
    table.to_csv(RESULTS/'drift_desk_mix.csv',index=False)
    details={
        'drift_rows':len(drift),
        'drift_date_range':[drift['date_received'].min(),drift['date_received'].max()],
        'median_narrative_length_train':audit_info['narrative_median_characters'],
        'median_narrative_length_drift':float(drift['narrative'].fillna('').str.len().median()),
        'heldout_accuracy':heldout_report['accuracy'], 'heldout_macro_f1':heldout_report['macro_f1'],
        'drift_accuracy':rpt['accuracy'],'drift_macro_f1':rpt['macro_f1'],
        'accuracy_change_pp':float((rpt['accuracy']-heldout_report['accuracy'])*100),
        'macro_f1_change':float(rpt['macro_f1']-heldout_report['macro_f1']),
        'desk_share_change_pp':{k:float(v) for k,v in zip(DESKS,(mix.values-baseline.values)*100)},
        'note':'Measure drift without inventing an alarming story; compare mix and performance.'
    }
    write_json(RESULTS/'drift_metrics.json',details)
    report_path=RESULTS/'drift_scoring.json'
    write_json(report_path,rpt)
    add_experiment('A3_drift_check',{'evaluation_window':'Nov-Dec 2025','trained_on':'halden_sample full'},
                   {'accuracy':rpt['accuracy'],'macro_f1':rpt['macro_f1']},
                   [RESULTS/'drift_metrics.json',RESULTS/'drift_desk_mix.csv',report_path])
    print('A3 drift: heldout',round(heldout_report['accuracy'],4),round(heldout_report['macro_f1'],4),
          '; drift',round(rpt['accuracy'],4),round(rpt['macro_f1'],4),flush=True)
    return details


def main():
    df=pd.read_csv(DATA/'halden_sample.csv')
    audit_info=audit(df)
    X=df['narrative'].fillna('')
    y=df['desk']
    ids=df['complaint_id']
    X_train, X_test,y_train,y_test,id_train,id_test=train_test_split(
        X,y,ids,test_size=.2,stratify=y,random_state=SEED
    )
    defaults={'ngram_range':[1,2], 'max_features':50000, 'min_df':2,
              'C':1.0,'class_weight':None}
    variants={
        'C2_baseline':defaults,
        'B1_balanced_weights':{**defaults,'class_weight':'balanced'},
        'B1_lower_regularization_C':{**defaults,'C':0.5},
        'B1_unigrams_only':{**defaults,'ngram_range':[1,1]},
    }
    all_reports={}
    for name, params in variants.items():
        _,report=train_once(name,params,X_train,y_train,X_test,y_test,id_test.values)
        all_reports[name]=report
    winner=max(all_reports,key=lambda n:all_reports[n]['macro_f1'])
    print('Winner by macro-F1:',winner,flush=True)
    winparams=variants[winner]
    validation_model=make_model(winparams).fit(X_train,y_train)
    joblib.dump(validation_model,MODELS/'validation_router.joblib',compress=3)
    grouped = GroupShuffleSplit(n_splits=1, test_size=.2,random_state=SEED)
    groups=X.str[:60]
    train_idx,test_idx=next(grouped.split(X,y,groups))
    gtrain=set(groups.iloc[train_idx]); gtest=set(groups.iloc[test_idx])
    assert not (gtrain & gtest),'Group split leaked identical openings'
    _,greport=train_once('grouped_split',winparams,
                         X.iloc[train_idx],y.iloc[train_idx],
                         X.iloc[test_idx],y.iloc[test_idx],ids.iloc[test_idx].values)
    grouped_comparison={
        'winning_model':winner,
        'stratified_train_size':len(X_train),'stratified_test_size':len(X_test),
        'grouped_train_size':len(train_idx),'grouped_test_size':len(test_idx),
        'shared_first60_groups':0,
        'stratified_accuracy':all_reports[winner]['accuracy'],
        'grouped_accuracy':greport['accuracy'],
        'stratified_macro_f1':all_reports[winner]['macro_f1'],
        'grouped_macro_f1':greport['macro_f1'],
        'accuracy_change_pp':(greport['accuracy']-all_reports[winner]['accuracy'])*100,
        'macro_f1_change':greport['macro_f1']-all_reports[winner]['macro_f1'],
        'warning':'GroupShuffleSplit is grouped but not stratified; also inspect desk mix.'
    }
    write_json(RESULTS/'grouped_split_comparison.json',grouped_comparison)
    error_analysis(df,winner,all_reports[winner])
    final_model=make_model(winparams).fit(X,y)
    joblib.dump(final_model,MODELS/'final_router.joblib',compress=3)
    drift_details=drift_check(final_model,df,all_reports[winner],audit_info)
    predictions=all_reports[winner]
    summary={
        'status':'CLASSICAL ANALYSIS VERIFIED; LLM API EXPERIMENTS NOT RUN',
        'winner':winner,
        'parameters':winparams,
        'majority_desk_baseline':audit_info['majority_baseline_accuracy'],
        'stratified_heldout_accuracy':predictions['accuracy'],
        'stratified_heldout_macro_f1':predictions['macro_f1'],
        'stratified_heldout_misroutes_per_1000':predictions['misroutes_per_1000'],
        'grouped_accuracy':greport['accuracy'],
        'grouped_macro_f1':greport['macro_f1'],
        'drift_accuracy_full_train_model':drift_details['drift_accuracy'],
        'drift_macro_f1_full_train_model':drift_details['drift_macro_f1'],
        'models_evaluated':{name:{'accuracy':val['accuracy'],'macro_f1':val['macro_f1']}
                            for name,val in all_reports.items()}
    }
    write_json(RESULTS/'classical_summary.json', summary)
    pd.DataFrame([{'run':name,'accuracy':val['accuracy'],'macro_f1':val['macro_f1'],
                   'misroutes_per_1000':val['misroutes_per_1000']}
                  for name,val in all_reports.items()]).to_csv(RESULTS/'experiments_table.csv',index=False)
    print('Finished measured offline analysis. Files in results/ and models/.',flush=True)

if __name__=='__main__':
    main()
