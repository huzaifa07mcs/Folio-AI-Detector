"""Select calibration only on reserved validation records, grouped by document ID."""
import hashlib,json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.special import logit,expit
from sklearn.linear_model import LogisticRegression

from ml.models.unified import margins
from ml.features.signals import norm

def calibrate(root,w,a,b):
    path=root/'paired_validation.parquet'
    table=pq.read_table(path,columns=['text','kind','doc_id'])
    rng=np.random.default_rng(714)
    data=[]
    for i in rng.permutation(len(table)):
        t,k,doc=(c[int(i)].as_py() for c in table.columns)
        if k not in (0,1):continue
        t=norm(t)
        if not 100<=len(t.split())<=800 or len(set(t.lower().split()))<12:continue
        group=int(hashlib.sha256(doc.encode()).hexdigest()[:8],16)%4
        data.append((k,expit(a*margins(t,w)+b).mean(),group))
        if len(data)>=9000:break
    y,p,g=np.array(data).T
    x=logit(np.clip(p,1e-6,1-1e-6))[:,None]
    fit=g!=0
    model=LogisticRegression(class_weight='balanced').fit(x[fit],y[fit])
    q=model.predict_proba(x)[:,1]
    def metrics(scores):
        return dict(brier=float(np.mean((scores[~fit]-y[~fit])**2)),
                    fpr=float(np.mean(scores[(~fit)&(y==0)]>=.9)),
                    recall=float(np.mean(scores[(~fit)&(y==1)]>=.9)))
    before,after=metrics(p),metrics(q)
    use=after['brier']<before['brier'] and after['fpr']<=.02 and model.coef_[0,0]>0
    info=dict(fit=int(fit.sum()),validation=int((~fit).sum()),baseline=before,candidate=after,selected=bool(use),
              slope=float(model.coef_[0,0]) if use else 1.,intercept=float(model.intercept_[0]) if use else 0.,
              sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    print(info,flush=True)
    return info
