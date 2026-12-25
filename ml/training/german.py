"""Run python -m ml.training.german after ml.training.languages."""
import hashlib,json,random
import numpy as np
import pyarrow.parquet as pq
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from ml.models.languages import ROOT,vectorize
from ml.features.signals import norm

def train():
    rows=pq.read_table('../languages/dev.parquet',filters=[('source','=','german')]).to_pylist()
    random.Random(933).shuffle(rows)
    def batch(records):
        return vectorize([norm(i['text']) for i in records],'de'),np.array([i['label'] for i in records])
    X,y=batch(rows[:750])
    w=LinearSVC(random_state=933).fit(X,y).coef_[0].astype('<f4')
    X,y=batch(rows[750:])
    cal=LogisticRegression().fit((X@w)[:,None],y)
    blob=w.tobytes()
    (ROOT/'de_document.f32').write_bytes(blob)
    path=ROOT/'report.json'
    report=json.loads(path.read_text())
    report['de_document']=dict(fit=750,calibration=250,sha256=hashlib.sha256(blob).hexdigest(),
        scale=float(cal.coef_[0,0]),bias=float(cal.intercept_[0]))
    path.write_text(json.dumps(report,indent=2))

if __name__=='__main__':train()
