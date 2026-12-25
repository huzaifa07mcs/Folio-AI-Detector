"""Run from the repository root. Local inputs in ../languages."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import random,json,re,hashlib
from collections import defaultdict,Counter
import pyarrow.parquet as pq
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.special import expit
from ml.models.languages import ROOT,NAMES,vectorize,tokens,join
from ml.features.signals import norm

root=Path('../languages')
ROOT.mkdir(parents=True,exist_ok=True)
rng=random.Random(714)
data=defaultdict(list)
langs={v.lower():k for k,v in NAMES.items()}
def read_rows(path):
    decoder=json.JSONDecoder()
    with path.open(encoding='utf8') as f:
        buf=''
        while True:
            part=f.read(2**21)
            buf+=part
            pos=0
            while pos<len(buf):
                if buf[pos] in '[,] \n\r\t':
                    pos+=1;continue
                try:r,pos=decoder.raw_decode(buf,pos)
                except json.JSONDecodeError:break
                yield r
            buf=buf[pos:]
            if not part:
                assert not buf.strip()
                return
for r in read_rows(root/'general.json'):
    lang=langs[r['lang']]
    data[lang].append((r['split'],r['human_written_text'][:1000],r['llm_generated_text'][:1000],r['domain']))
print('Pairs',[(k,len(v)) for k,v in data.items()],flush=True)
tab=pq.read_table(root/'train.parquet',columns=['text','source','label'],filters=[('source','in',['urdu','bulgarian','indonesian'])])
extra=defaultdict(list)
for t,s,y in zip(*(c.to_pylist() for c in tab.columns)):extra[langs[s],y].append(t[:1000])
for lang in ['ur','bg','id']:
    h,a=extra[lang,0],extra[lang,1]
    rng.shuffle(h);rng.shuffle(a)
    for i,(x,z) in enumerate(zip(h,a)):data[lang].append(('test' if i%5==0 else 'train',x,z,'SemEval'))
del extra,tab
report={'languages':{}}
for lang in NAMES:
    pairs=data.pop(lang)
    rng.shuffle(pairs)
    pairs.sort(key=lambda r:r[0]!='test')
    seen=set()
    splits=defaultdict(list)
    factor=2 if lang=='zh' else 1
    lengths=[32*factor,48*factor,64*factor]
    for split,h,a,d in pairs:
        if not h or not a:continue
        x,y=[tokens(norm(t),lang) for t in (h,a)]
        if min(len(x),len(y))<lengths[0]:continue
        keys=[join(z[:lengths[0]],lang).lower() for z in (x,y)]
        if keys[0]==keys[1] or any(k in seen for k in keys):continue
        seen.update(keys)
        part='test' if split=='test' else ('cal' if rng.random()<.15 else 'fit')
        if len(splits[part])>=dict(test=600,cal=550,fit=3000)[part]:continue
        splits[part].append((x,y,d))
    print(lang,{k:len(v) for k,v in splits.items()},flush=True)
    if min(len(splits[k]) for k in ['fit','cal','test'])<60:continue
    def batch(part,n=None):
        texts=[]
        for x,y,d in splits[part]:
            m=min(len(x),len(y),lengths[-1])
            if n and m<n:continue
            size=n or rng.randint(lengths[0],m)
            for t in (x,y):texts.append(join(t[:size],lang))
        return vectorize(texts,lang),np.tile([0,1],len(texts)//2)
    X,y=batch('fit')
    model=LinearSVC(C=1.5,random_state=714).fit(X,y)
    w=model.coef_[0].astype('<f4')
    del X
    X,y=batch('cal')
    cal=LogisticRegression().fit((X@w)[:,None],y)
    scale,bias=float(cal.coef_[0,0]),float(cal.intercept_[0])
    def metrics(part,n):
        X,y=batch(part,n)
        p=expit(scale*(X@w)+bias)
        return dict(pairs=len(y)//2,auc=round(float(roc_auc_score(y,p)),4),
            human_flagged=int(sum((y==0)&(p>=.9))),ai_flagged=int(sum((y==1)&(p>=.9))))
    validation={n:metrics('cal',n) for n in lengths}
    eligible=[n for n,m in validation.items() if m['auc']>=.75 and m['human_flagged']<=.05*m['pairs']]
    minimum=min(eligible,default=lengths[-1])
    tests={n:metrics('test',n) for n in lengths}
    print(lang,minimum,tests,flush=True)
    (ROOT/(lang+'.f32')).write_bytes(w.tobytes())
    report['languages'][lang]=dict(minimum=minimum,width=lengths[-1],scale=scale,bias=bias,
        fit=2*len(splits['fit']),domains=dict(Counter(d for _,_,d in splits['fit'])),
        validation=validation,tests=tests,sha256=hashlib.sha256(w.tobytes()).hexdigest())
    (ROOT/'report.json').write_text(json.dumps(report,indent=2))
