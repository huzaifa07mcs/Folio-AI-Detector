"""Write local training batches. Keep benchmarks first to exclude duplicate excerpts."""
import csv, json, sys, hashlib, struct, time
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc

root=Path(sys.argv[1])
work=Path('work/unified')
work.mkdir(exist_ok=True,parents=True)
manifest={}
def send(f,x,y):
    x=pc.fill_null(pc.cast(x,pa.string()),'')
    y=pc.cast(y,pa.uint8())
    assert len(x)==len(y) and not y.null_count and pc.max(y).as_py()<=1
    f.write(struct.pack('<I',len(x)))
    f.write(y.to_numpy().tobytes())
    offsets=x.buffers()[1]
    f.write(offsets.slice(x.offset*4,(len(x)+1)*4))
    start,end=struct.unpack_from('<i',offsets,x.offset*4)[0],struct.unpack_from('<i',offsets,(x.offset+len(x))*4)[0]
    f.write(x.buffers()[2].slice(start,end-start))

def write(name,iterator):
    path=work/(name+'.raw')
    count=0
    with path.open('wb') as f:
        for x,y in iterator:
            if len(x):send(f,x,y)
            count+=len(x)
    print(name,count,path.stat().st_size,flush=True)

def local():
    for file in ['independent','external']:
        rows=[json.loads(l) for l in Path('work/sections',file+'.jsonl').read_text(encoding='utf8').splitlines()]
        yield pa.array([r[0] for r in rows]),pa.array([r[1] for r in rows])
    for row in json.loads(Path('work/technical/pmc.json').read_text())['rows']:
        yield pa.array([row[1]]),pa.array([0])

def parquet(name):
    p=root/(name+'.parquet')
    deadline=time.time()+1200
    while True:
        try:
            f=pq.ParquetFile(p)
            break
        except (OSError,pa.ArrowInvalid):
            if time.time()>deadline:raise
            time.sleep(5)
    with p.open('rb') as stream:manifest[name]=hashlib.file_digest(stream,'sha256').hexdigest()
    pile=name.startswith('pile')
    for b in f.iter_batches(batch_size=4096,columns=['text','source' if pile else 'label']):
        x,y=b.columns
        if pile:
            y=pc.utf8_lower(y)
            assert pc.all(pc.is_in(y,value_set=pa.array(['human','ai']))).as_py(),pc.unique(y)
            y=pc.equal(y,'ai')
        yield x,y

def pairs():
    with (root/'abstracts.csv').open(encoding='utf8',newline='') as f:
        rows=list(csv.DictReader(f))
        for k,y in [('real_abstract',0),('generated_abstract',1)]:
            yield pa.array([r[k] for r in rows]),pa.array([y]*len(rows))
    for filename in ['wiki_csai','reddit_eli5']:
        with (root/(filename+'.jsonl')).open(encoding='utf8') as f:
            rows=[json.loads(l) for l in f]
        for y,k in enumerate(['human_answers','chatgpt_answers']):
            x=[r[k][0] for r in rows if r[k]]
            yield pa.array(x),pa.array([y]*len(x))
    for name in ['train','validation','test']:
        for b in pq.ParquetFile(root/(name+'.parquet')).iter_batches(batch_size=2048,columns=['text','multiclass_label','language','scenario']):
            x,kind,lang,scenario=b.columns
            mask=pc.and_(pc.equal(lang,'eng'),pc.is_in(scenario,value_set=pa.array(['generate_topic','human'])))
            yield pc.filter(x,mask),pc.filter(pc.equal(kind,'MGT'),mask)

def mage():
    path=root/'train.csv'
    with path.open('rb') as f:manifest['mage']=hashlib.file_digest(f,'sha256').hexdigest()
    assert manifest['mage']==json.loads(Path('artifacts/sources.json').read_text())['train.csv']['sha256']
    with path.open(encoding='utf8',newline='') as f:
        x=[];y=[]
        for text,label,source in csv.reader(f):
            if label=='1' and source.endswith('_human'):v=0
            elif label=='0' and '_machine_' in source and 'continuation' not in source:v=1
            else:continue
            x.append(text);y.append(v)
            if len(x)==4096:
                yield pa.array(x),pa.array(y)
                x=[];y=[]
        if x:yield pa.array(x),pa.array(y)

write('exclude',local())
for name in ['v2_holdout_labeled','v2_holdout_unseen_model_labeled','permissive_train','share-alike_train','academic','v2_train_labeled']:
    write(name,parquet(name))
write('pairs',pairs())
for i in range(2,7):write('pile'+str(i),parquet('pile'+str(i)))
write('mage',mage())
for i in range(2):write('pile'+str(i),parquet('pile'+str(i)))
(work/'sources.json').write_text(json.dumps(manifest,indent=2))
