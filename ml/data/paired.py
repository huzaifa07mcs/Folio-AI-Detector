"""Add paired modern examples. Keep the provider test split out of training."""
import sys,hashlib,json,time,struct
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc

root=Path(sys.argv[1])
work=Path('work/unified')
digests={}
for name,size in [('paired_test',84637136),('paired_train',672547075)]:
    src=root/(name+'.parquet')
    for _ in range(900):
        if src.exists() and src.stat().st_size==size:break
        time.sleep(2)
    assert src.stat().st_size==size
    with src.open('rb') as f:digests[name]=hashlib.file_digest(f,'sha256').hexdigest()
    with (work/(name+'.raw')).open('wb') as out:
        nrows=0
        for batch in pq.ParquetFile(src).iter_batches(batch_size=4096,columns=['text','kind']):
            text,kind=batch.columns
            keep=pc.is_in(kind,value_set=pa.array([0,1]))
            x=pc.cast(pc.filter(text,keep),pa.string())
            y=pc.cast(pc.equal(pc.filter(kind,keep),1),pa.uint8())
            assert not x.null_count and not y.null_count
            if not len(x):continue
            out.write(struct.pack('<I',len(x)))
            out.write(y.to_numpy().tobytes())
            out.write(x.buffers()[1].slice(0,(len(x)+1)*4))
            out.write(x.buffers()[2])
            nrows+=len(x)
    print(name,nrows,flush=True)
(work/'paired.json').write_text(json.dumps(digests,indent=2))
