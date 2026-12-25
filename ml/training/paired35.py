"""Fit supplemental classifiers only on the development training split."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import random,json,hashlib
import pyarrow.parquet as pq
import numpy as np
from sklearn.svm import LinearSVC
from ml.models import evidence
from ml.features.signals import norm
p=Path('work/check35')
def load(name):return json.loads((p/(name+'.json')).read_text(encoding='utf8'))
def run():
    rng=random.Random(842)
    rows=load('fit')
    neg=[json.loads(l)[0] for l in Path('work/cross/fit.jsonl').open(encoding='utf8') if json.loads(l)[1]==0]
    rng.shuffle(neg)
    rows.extend([t,0,'other'] for t in neg[:8000])
    for i in range(10):
        for _,t in json.loads(Path(f'work/check34/control{i}.json').read_text(encoding='utf8')):rows.append([norm(t),0,'other'])
    for group in ['abstracts','books']:
        data=pq.read_table('../v2_train_labeled.parquet',filters=[('register','=','raid_'+group)],columns=['text','label','generator'])
        for t,y,model in zip(*(c.to_pylist() for c in data.columns)):
            if not y or model in ['gpt4','chatgpt','mistral-chat','llama-chat','gpt3','cohere']:rows.append([norm(t),y,group])
    y=np.array([r[1] for r in rows]);g=np.array([r[2] for r in rows])
    X=evidence.design(r[0] for r in rows)
    print(X.shape,flush=True)
    weights=[];bias=[]
    for group in ('academic','books','abstracts'):
        pick=(g==group)|(g=='other')
        model=LinearSVC(C=3,class_weight='balanced',dual=True,random_state=842,max_iter=1200).fit(X[pick],y[pick])
        weights.append(model.coef_[0]);bias.append(model.intercept_[0])
        print(group,int(pick.sum()),flush=True)
    w=np.asarray(weights,dtype='<f4')
    np.savez(p/'model.npz',w=w,b=bias)

if __name__=='__main__':run()
