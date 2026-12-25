"""Train a field-independent English model. Prepare data with ml.training.prepare33."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from ml.models.cross import ROOT,design
from pathlib import Path
from sklearn.linear_model import SGDClassifier,LogisticRegression
from scipy.sparse import save_npz,load_npz
import numpy as np
import random,hashlib,collections,json,itertools
src=Path('work/cross')
ROOT.mkdir(parents=True,exist_ok=True)
def batches(part):
    with (src/(part+'.jsonl')).open(encoding='utf8') as f:
        while rows:=list(itertools.islice(f,2000)):
            texts,labels,domains=zip(*(json.loads(line) for line in rows))
            yield design(texts),np.array(labels),domains
def train():
    model=SGDClassifier(loss='log_loss',alpha=1e-6,average=True,random_state=937)
    stats=collections.Counter()
    parts=[]
    for i,(X,y,ds) in enumerate(batches('fit')):
        stats.update(ds)
        p=src/(str(i)+'.npz')
        save_npz(p,X,compressed=False)
        parts.append((p,y))
        model.partial_fit(X,y,classes=[0,1])
        if i%10==0:print('Fit',sum(stats.values()),flush=True)
    rng=random.Random(937)
    for epoch in range(4):
        rng.shuffle(parts)
        for p,y in parts:model.partial_fit(load_npz(p),y)
        print('Epoch',epoch+2,flush=True)
    w=model.coef_[0].astype('<f4')
    margins=[];labels=[]
    for X,y,_ in batches('cal'):
        margins.extend(X@w)
        labels.extend(y)
    cal=LogisticRegression().fit(np.array(margins)[:,None],labels)
    blob=w.tobytes()
    (ROOT/'weights.f32').write_bytes(blob)
    r=dict(fit=sum(stats.values()),groups=len(stats),calibration=len(labels),scale=float(cal.coef_[0,0]),
           bias=float(cal.intercept_[0]),sha256=hashlib.sha256(blob).hexdigest())
    (ROOT/'report.json').write_text(json.dumps(r,indent=2))
    print(r,flush=True)
if __name__=='__main__':train()
