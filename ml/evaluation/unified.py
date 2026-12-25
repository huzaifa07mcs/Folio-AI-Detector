"""Calibrate using held-out first windows. Evaluate average scores on whole unseen inputs."""
import csv,hashlib,json,shutil,sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.special import expit,logit
from ml.evaluation.document_calibration import calibrate
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,brier_score_loss
from ml.models.unified import margins,D
from ml.features.signals import norm

root=Path(sys.argv[1])
src=Path('work/unified')
out=Path('artifacts/unified')
out.mkdir(parents=True,exist_ok=True)
counts=list(csv.DictReader((src/'fitted.csv').open()))
totals={k:sum(int(r[k]) for r in counts) for k in ('human','ai','documents')}
assert totals['human']+totals['ai']==10000000
w=np.fromfile(src/'weights.f32',dtype='<f4')
assert len(w)==D and np.isfinite(w).all()
c=np.loadtxt(src/'cal.csv',delimiter=',')
cal=LogisticRegression(class_weight='balanced').fit(c[:,1:],c[:,0])
a,b=float(cal.coef_[0,0]),float(cal.intercept_[0])
assert a>0
report=dict(totals=totals,sources=counts,calibration=len(c),slope=a,intercept=b,
            sha256=hashlib.sha256(w.tobytes()).hexdigest(),evaluation={},
            source_sha256=json.loads((src/'sources.json').read_text()))
report['source_sha256'].update(json.loads((src/'paired.json').read_text()))
print('fit',totals,'cal',len(c),a,b,flush=True)
doc=calibrate(root,w,a,b)
report['document_calibration']=doc
def evaluate(name,rows):
    predictions=[]
    for text,y,d in rows:
        t=norm(text)
        if len(t.split())<100 or len(t)>50000 or len(set(t.lower().split()))<12:continue
        p=expit(a*margins(t,w)+b)
        if len(p):
            score=expit(doc['slope']*logit(np.clip(p.mean(),1e-6,1-1e-6))+doc['intercept'])
            predictions.append((int(y),float(score),d))
    y,z,d=map(np.asarray,zip(*predictions))
    for group in ['all',*sorted(set(d))]:
        sel=y>=0 if group=='all' else d==group
        t,p=y[sel],z[sel]
        r=dict(human=int(sum(t==0)),ai=int(sum(t==1)),false_flags=int(sum((t==0)&(p>=.9))),
               detected=int(sum((t==1)&(p>=.9))),low_ai=int(sum((t==1)&(p<=.1))),
               auc=float(roc_auc_score(t,p)) if len(set(t))==2 else None,brier=float(brier_score_loss(t,p,pos_label=1)))
        report['evaluation'][name+'/'+group]=r
        if group=='all' or name in ('external','independent'):print(name,group,r,flush=True)
evaluate('synthetic',[(s,1,'technical') for s in Path('tests/technical_probes.txt').read_text(encoding='utf8').strip().split('\n\n')])
for name in ['external','independent']:
    evaluate(name,[json.loads(l) for l in Path('work/sections',name+'.jsonl').read_text(encoding='utf8').splitlines()])
evaluate('pmc',[(t,0,'fpga') for _,t in json.loads(Path('work/technical/pmc.json').read_text())['rows']])
for name in ['v2_holdout_unseen_model_labeled','v2_holdout_labeled']:
    table=pq.read_table(root/(name+'.parquet'),columns=['text','label','register'])
    evaluate(name,zip(*(col.to_pylist() for col in table.columns)))
def recent():
    import random
    rng=random.Random(714)
    table=pq.read_table(root/'paired_test.parquet',columns=['text','kind','dataset_id'])
    rows=[(t,int(k==1),d) for t,k,d in zip(*(c.to_pylist() for c in table.columns)) if k in (0,1) and 100<=len(t.split())<=800]
    rng.shuffle(rows)
    return rows[:5000]
evaluate('recent',recent())
shutil.copy2(src/'weights.f32',out/'weights.f32')
(out/'report.json').write_text(json.dumps(report,indent=2))
