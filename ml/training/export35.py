import json,hashlib,numpy as np
from pathlib import Path
p=Path('work/check35')
out=Path('artifacts/paired')
out.mkdir(parents=True,exist_ok=True)
a=np.load(p/'contrast.npz')
b=np.load(p/'model.npz')
raw=np.hstack([a['w'],b['w']]).astype('<f4').tobytes()
(out/'weights.f32').write_bytes(raw)
meta=dict(sha256=hashlib.sha256(raw).hexdigest(),bias=np.r_[a['b'],b['b']].tolist(),inputs={f:hashlib.sha256((p/f).read_bytes()).hexdigest() for f in ['pairs.parquet','academic.csv','fit.json','dev.json','blind.json','other.json']})
(out/'report.json').write_text(json.dumps(meta,indent=2))
