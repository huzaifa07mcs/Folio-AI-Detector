"""Train supplementary linear classifiers and estimate human reference tails."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import random,hashlib,json,re,collections
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from sklearn.svm import LinearSVC
from ml.models.evidence import ROOT,design
from ml.features.signals import norm
base=Path('work/check34')
def texts(name):
    for l in Path('work/cross',name+'.jsonl').open(encoding='utf8'):
        t,y,g=json.loads(l)
        if not y:yield t
def digest(t):return hashlib.sha256(' '.join(t.lower().split()[:32]).encode()).digest()
def unique(ts,seen):
    for t in ts:
        k=digest(t)
        if k in seen or len(t.split())<32:continue
        seen.add(k)
        yield t
def prepare():
    rng=random.Random(418)
    seen=set()
    for f in ['v2_holdout_labeled','v2_holdout_unseen_model_labeled']:
        for t in pq.read_table('../'+f+'.parquet',columns=['text'])['text'].to_pylist():seen.add(digest(norm(t)))
    for l in Path('work/cross/test.jsonl').open(encoding='utf8'):seen.add(digest(json.loads(l)[0]))
    for path in list(Path('..').glob('human*.jsonl'))+list(Path('..').glob('ai_generated*.jsonl')):
        for l in path.open(encoding='utf8'):seen.add(digest(norm(json.loads(l)['text'])))
    for r in json.loads(Path('work/technical/pmc.json').read_text())['rows']:seen.add(digest(norm(r[1])))
    medical=[]
    for i in range(16):
        for _,t in json.loads((base/f'control{i}.json').read_text()):
            t=norm(re.sub(r'<[^<>]*>',' ',t))
            if len(t.split())>=100:medical.append(t)
    medical=list(unique(medical,seen));rng.shuffle(medical)
    hold=medical[:800]
    cal=medical[800:1800]+list(unique(texts('cal'),seen))
    human=medical[1800:]
    positives=[Path('ml/training/synthetic_results.txt').read_text(encoding='utf8').strip().split('\n\n'),[],[]]
    for i,g in enumerate(['raid_books','raid_abstracts'],1):
        for t,y in [(r['text'],r['label']) for r in pq.read_table('../v2_train_labeled.parquet',filters=[('register','=',g)],columns=['text','label']).to_pylist()]:
            target=positives[i] if y else human
            target.extend(unique([norm(t)],seen))
    pool=list(unique(texts('fit'),seen))
    rng.shuffle(pool)
    human+=pool[:6500]
    cal+=pool[6500:10500]
    return human,positives,cal,hold
def batches(texts,w,b):
    return np.vstack([design(texts[i:i+256])@w.T+b for i in range(0,len(texts),256)])
if __name__=='__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    human,pos,cal,hold=prepare()
    print('Groups',len(human),list(map(len,pos)),len(cal),len(hold),flush=True)
    X=design(human+sum(pos,[]))
    w=[];b=[]
    start=len(human)
    for i,ts in enumerate(pos):
        ids=np.r_[0:len(human),start:start+len(ts)]
        y=np.zeros(len(ids));y[len(human):]=1
        model=LinearSVC(C=5,class_weight='balanced',dual=True,random_state=418,max_iter=2000).fit(X[ids],y)
        w.append(model.coef_[0]);b.append(model.intercept_[0]);start+=len(ts)
    w=np.asarray(w,dtype='<f4')
    scores=batches(cal,w,b)
    np.save(base/'cal.npy',scores)
    (base/'held.json').write_text(json.dumps(hold))
    blob=w.tobytes()
    (ROOT/'weights.f32').write_bytes(blob)
    info=dict(human=len(human),ai=list(map(len,pos)),validation=len(cal),bias=b,sha256=hashlib.sha256(blob).hexdigest(),
        upper=np.max(scores,axis=0).tolist(),tails=np.quantile(scores,[.99,.999,.9995,.9999],axis=0).tolist())
    (ROOT/'report.json').write_text(json.dumps(info,indent=2))
    print(info)
