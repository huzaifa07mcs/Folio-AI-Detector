"""Partition newly acquired pairs by title before fitting the additional English model."""
from pathlib import Path
import pyarrow.parquet as pq
import collections,json,csv,hashlib,random,re
from ml.features.signals import norm
root=Path('work/check35')
def key(t):
    return hashlib.sha256(' '.join(re.findall(r'\w+',t.casefold())[:24]).encode()).digest()[:16]
blocked=set()
for f in ['v2_holdout_labeled','v2_holdout_unseen_model_labeled','v2_train_labeled']:
    for t in pq.read_table('../'+f+'.parquet',columns=['text'])['text'].to_pylist():blocked.add(key(t))
for p in list(Path('work/cross').glob('*.jsonl'))+list(Path('work/technical').glob('*.jsonl')):
    for l in p.open(encoding='utf8'):blocked.add(key(json.loads(l)[0]))
for p in Path('work/check34').glob('control*.json'):
    for _,t in json.loads(p.read_text()):blocked.add(key(re.sub('<[^>]*>',' ',t)))
groups=collections.defaultdict(list)
titles=set()
def pair(g,title,h,a):
    h=norm(h);a=norm(a)
    codes={key(h),key(a)}
    title=' '.join(title.casefold().split())
    if title in titles or len(codes)!=2 or not codes.isdisjoint(blocked):return
    if min(len(h.split()),len(a.split()))<60 or max(len(h),len(a))>50000:return
    titles.add(title)
    blocked.update(codes)
    groups[g].append((h,a))
for row in pq.read_table(root/'pairs.parquet').to_pylist():
    if row['domain'] in ['books','abstracts','news','reviews','wiki','recipes','reddit']:
        pair(row['domain'],row['title'] or row['prompt'] or row['pair_id'],row['human_text'],row['gpt4_text'])
x=collections.defaultdict(dict)
for r in csv.DictReader((root/'academic.csv').open(encoding='utf8')):
    x[r['title']][r['label']]=r['abstract']
for title,d in x.items():
    if len(d)==2:pair('academic',title,d['0'],d['1'])
out=collections.defaultdict(list)
for g,pairs in sorted(groups.items()):
    random.Random(3501).shuffle(pairs)
    n=min(250,len(pairs)//4)
    print(g,len(pairs),n,flush=True)
    for i,(h,a) in enumerate(pairs):
        if g not in ['books','abstracts','academic']:
            if i<150:out['other'].extend([(h,0,g),(a,1,g)])
            continue
        part='blind' if i<n else 'dev' if i<2*n else 'fit'
        out[part].extend([(h,0,g),(a,1,g)])
for k,rows in out.items():
    data=json.dumps(rows,ensure_ascii=False).encode()
    (root/(k+'.json')).write_bytes(data)
    print(k,len(rows),hashlib.sha256(data).hexdigest())
