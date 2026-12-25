"""Prepare balanced English source groups. Run from the project root."""
from pathlib import Path
import random,hashlib,json,collections,re
import pyarrow.parquet as pq
from ml.features.signals import norm
root=Path('work/cross')
root.mkdir(parents=True,exist_ok=True)
rng=random.Random(911)
seen=set()
def key(t):return hashlib.sha256(' '.join(t.lower().split()[:32]).encode()).digest()[:16]
def category(d):
    if d.startswith('arxiv.org/cs.'):return 'Computer science'
    if d.startswith('arxiv.org'):return 'Science'
    if d.startswith('amazon.com/'):return 'Arts reviews' if d.split('/')[1] in ('Books','Movies_and_TV','Musical_Instruments','CDs_and_Vinyl') else 'Games'
    if d.startswith('r/'):return 'Creative writing' if d=='r/WritingPrompts' else 'Discussion'
    return d.split('/')[0]
for part,split,cap,limit in [('test','test',200,240),('cal','validation',180,180),('fit','train',5500,3200)]:
    groups=collections.defaultdict(list)
    for batch in pq.ParquetFile('../paired_'+split+'.parquet').iter_batches(4000,columns=['text','kind','domain','doc_id']):
        for t,y,d,doc in zip(*(col.to_pylist() for col in batch.columns)):
            if y not in (0,1) or len(t)>50000:continue
            field=category(d)
            t=norm(t)
            if len(t.split())<32:continue
            k=key(t)
            if k in seen:continue
            seen.add(k)
            groups[field,y].append(t[:8500] if part=='fit' else t)
    with open('work/technical/'+part+'.jsonl',encoding='utf8') as f:
        for line in f:
            t,y,d,_=json.loads(line)
            t=norm(t)
            k=key(t)
            if k in seen or len(t.split())<32:continue
            seen.add(k)
            groups['Research '+d,y].append(t)
    rows=[]
    counts={}
    for d in sorted(set(k[0] for k in groups)):
        n=min(limit if d.startswith('Research ') else cap,len(groups[d,0]),len(groups[d,1]))
        counts[d]=n
        for y in [0,1]:
            for t in rng.sample(groups[d,y],n):
                if part=='fit':
                    words=t.split()
                    length=min(len(words),rng.choice([48,80,144,220,320,320]))
                    start=rng.randint(0,len(words)-length) if rng.random()<.5 else 0
                    t=' '.join(words[start:start+length])
                rows.append([t,y,d])
    rng.shuffle(rows)
    print(part,len(rows),len(counts),flush=True)
    with (root/(part+'.jsonl')).open('w',encoding='utf8') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
