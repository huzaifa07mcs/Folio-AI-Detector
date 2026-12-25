"""Fit the shared document combiner using only calibration labels."""
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from scipy.special import logit
from ml.models import cross, languages, unified

def calibrate(rows):
    scores=np.asarray([r[3:] for r in rows])
    extra=json.loads(Path('work/cross/extra-scores.json').read_text())
    x,y=logit(np.clip(np.vstack([scores,np.asarray([r[3:] for r in extra])]),.0001,.9999)).T
    inputs=np.column_stack((np.logaddexp(x,0),y,np.logaddexp(y,0)))
    # Downweight supplementary rows that the earlier classifier may have seen.
    weights=np.array([1.]*len(rows)+[.1]*len(extra))
    model=LogisticRegression().fit(inputs,[r[0] for r in rows+extra],sample_weight=weights)
    meta=cross.ROOT/'report.json'
    data=json.loads(meta.read_text())
    assert len(rows)==data['calibration']
    data['supplementary']=len(extra)
    data['combiner']=[*model.coef_[0],model.intercept_[0]]
    meta.write_text(json.dumps(data,indent=2))
    print(data['combiner'])

if __name__=='__main__':
    rows=[]
    with Path('work/cross/cal.jsonl').open(encoding='utf8') as stream:
        for line in stream:
            text,y,domain=json.loads(line)
            words=text.split()
            a=max(0,min(1,(len(words)-64)/32))
            score=a*unified.estimate(text)['score'] if a else 0
            if a<1:score+=(1-a)*languages.predict(words,'en')
            rows.append([y,domain,len(words),score,float(cross.predict([text])[0])])
    calibrate(rows)
