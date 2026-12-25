"""Prepare equal-length English technical pairs. Run from root with the raw folder as argument."""
import csv, sys, hashlib, json, random, re
from collections import Counter,defaultdict
from pathlib import Path
import pyarrow.compute as pc
import pyarrow.parquet as pq

root=Path(sys.argv[1])
work=Path('work/technical')
work.mkdir(exist_ok=True,parents=True)
rng=random.Random(714)
rules={
 'FPGA':r'\bfpgas?\b|field[- ]programmable gate',
 'biomedical':r'\b(eeg|ecg|emg|fmri|mri|patient[s]?|clinical|seizures?|neuronal|epilepsy|biosensors?|biomedical|cardiac|electrocardiogram|electroencephalography|electroencephalogram|diagnostic|diagnosis|medical imaging|brain signals?|brain.computer|biomarkers?|cancer|tumou?rs?)\b',
 'ML':r'\b(cnn|svm|lstm|gnn|machine learning|deep learning|neural networks?|random forests?|classification accuracy|support vector|reinforcement learning|convolutional|training data|transformer models?|image classification)\b',
 'hardware':r'\b(asic|vlsi|verilog|vhdl|synthesis tool|dsp|luts?|hardware accelerator|digital circuits?|microcontrollers?|microprocessors?|cmos|integrated circuits?|logic gates?)\b'}
def domain(s):
    return next((k for k,r in rules.items() if re.search(r,s,re.I)),'other')
seen=set()
def clean(t):
    w=t.split()
    if len(w)<100:return
    key=hashlib.blake2b(' '.join(w[:24]).lower().encode(),digest_size=12).digest()
    if key in seen:return
    seen.add(key)
    return ' '.join(w[:500])

data=defaultdict(list)
sizes=Counter()
def add(h,a,d,src):
    if not h or not a:return
    x,z=h.split(),a.split()
    n=min(220,len(x),len(z))
    if n<100:return
    def crop(w):
        i=rng.randrange(len(w)-n+1)
        return ' '.join(w[i:i+n])
    u,v=crop(x),crop(z)
    if u.lower()==v.lower():return
    data[d,src].append((u,v))
    sizes[d]+=1

abstracts=root/'abstracts.csv'
assert hashlib.sha256(abstracts.read_bytes()).hexdigest()=='2f35d70de6d9f23c824dfef2d15917da0e17bfffc3a5e3e8d2c9f33ef0cf5fe2'
with abstracts.open(encoding='utf8',newline='') as stream:
    titles=set()
    for r in csv.DictReader(stream):
        title=r['title'].lower().strip()
        if not title or title in titles:continue
        titles.add(title)
        h,a=clean(r['real_abstract']),clean(r['generated_abstract'])
        if h and a:add(h,a,domain(title+' '+h),'abstract')
print('Abstract pairs',sizes,flush=True)
file=root/'academic.parquet'
with file.open('rb') as stream: sha=hashlib.file_digest(stream,'sha256').hexdigest()
table=pq.ParquetFile(file)
assert table.metadata.num_rows==669008
pools=defaultdict(list)
for batch in table.iter_batches(batch_size=4096,columns=['text','label','source']):
    text,label,source=batch.columns
    mask=pc.greater_equal(pc.count_substring(text,pattern=' '),99)
    text,label,source=[pc.filter(c,mask) for c in (text,label,source)]
    domains=pc.if_else(pc.is_valid(text),'other','other')
    for k,r in reversed(list(rules.items())):
        domains=pc.if_else(pc.match_substring_regex(text,r,ignore_case=True),k,domains)
    for t,y,s,d in zip(text.to_pylist(),label.to_pylist(),source.to_pylist(),domains.to_pylist()):
        assert y in (0,1) and (s=='arxiv')==(y==0),(s,y)
        t=clean(t)
        if t:pools[d,y].append((t,s))
print('Usable',[(k,len(v)) for k,v in pools.items()],flush=True)
for d in [*rules,'other']:
    h,a=pools[d,0],pools[d,1]
    rng.shuffle(h);rng.shuffle(a)
    for i,((x,_),(z,s)) in enumerate(zip(h,a)):
        if d=='other' and i>=65000:break
        add(x,z,d,s)
del pools
splits=defaultdict(list)
for (d,s),pairs in data.items():
    rng.shuffle(pairs)
    for i,(h,a) in enumerate(pairs):
        part='test' if i%10==0 else 'cal' if i%10==1 else 'fit'
        splits[part].extend([(h,0,d,s),(a,1,d,s)])
report={'sha256':sha,'rules':rules}
for k,rows in splits.items():
    rng.shuffle(rows)
    p=work/(k+'.jsonl')
    with p.open('w',encoding='utf8',newline='\n') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    with p.open('rb') as f:
        report[k]=dict(n=len(rows),domains=Counter(r[2] for r in rows),generators=Counter(r[3] for r in rows if r[1]),sha256=hashlib.file_digest(f,'sha256').hexdigest())
    print(k,report[k],flush=True)
(work/'data.json').write_text(json.dumps(report,indent=2))
