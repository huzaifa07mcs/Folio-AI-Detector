"""Additional calibration data drawn from training only. No test labels."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from ml.models import cross, languages, unified
from ml.features.signals import norm
import json,random,collections,hashlib
from pathlib import Path
import pyarrow.parquet as pq
src=Path('work/cross')
def key(t):return hashlib.sha256(' '.join(t.casefold().split()[:32]).encode()).digest()
rng=random.Random(740)
excluded=set()
for part in ['test','cal','fit']:
    with (src/(part+'.jsonl')).open(encoding='utf8') as f:
        for line in f:excluded.add(key(json.loads(line)[0]))
for part in ['v2_holdout_labeled','v2_holdout_unseen_model_labeled']:
    for t in pq.read_table('../'+part+'.parquet',columns=['text'])['text'].to_pylist():excluded.add(key(norm(t)))
groups=collections.defaultdict(list)
for batch in pq.ParquetFile('../v2_train_labeled.parquet').iter_batches(2048,columns=['text','register','label']):
    for t,d,y in zip(*(col.to_pylist() for col in batch.columns)):
        if d.startswith(('rewrite','respond','m4_')):continue
        d=d.removesuffix('_gpt').removesuffix('_ai')
        if d in ['writingprompts','blogs','gutenberg']:continue
        t=norm(t)
        if len(t.split())<32:continue
        k=key(t)
        if k in excluded:continue
        excluded.add(k)
        groups[d,y].append(t)
samples=[]
for d in sorted(set(d for d,y in groups)):
    n=min(550,len(groups[d,0]),len(groups[d,1]))
    print(d,n,flush=True)
    for y in [0,1]:
        samples.extend((t,y,d) for t in rng.sample(groups[d,y],n))
rows=[]
for i in range(0,len(samples),200):
    part=samples[i:i+200]
    for (text,y,d),p in zip(part,cross.predict([r[0] for r in part])):
        w=text.split()
        a=max(0,min(1,(len(w)-64)/32))
        score=a*unified.estimate(text)['score'] if a else 0
        if a<1:score+=(1-a)*languages.predict(w,'en')
        rows.append([y,d,len(w),score,float(p)])
(src/'extra-scores.json').write_text(json.dumps(rows))
