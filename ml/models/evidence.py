"""Additional writing-pattern evidence. All English inputs use the same rules."""
from pathlib import Path
from functools import lru_cache
import json,hashlib,re
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from scipy.special import expit

D=2**19
ROOT=Path('artifacts/evidence')
vector=HashingVectorizer(n_features=D,token_pattern=r"(?u)\w+|[^\w\s]",ngram_range=(1,2),dtype=np.float32,binary=True,alternate_sign=False)
def clean(t):
    t=re.sub(r'<[^<>]{1,70}>',' ',t)
    return re.sub(r'\d+(?:[.,]\d+)*','0',t.lower().replace('’',"'"))
def design(texts):
    return vector.transform(clean(t) for t in texts)
@lru_cache(maxsize=1)
def load():
    report=json.loads((ROOT/'report.json').read_text())
    data=(ROOT/'weights.f32').read_bytes()
    if len(data)!=3*D*4 or hashlib.sha256(data).hexdigest()!=report['sha256']:
        raise ValueError('Evidence model verification failed')
    return np.frombuffer(data,dtype='<f4').reshape(3,D),report
def margins(texts):
    w,m=load()
    return design(texts)@w.T+m['bias']

def adjustment(values):
    """Conservative margin above the most extreme human validation score.

    One unit is the distance between the human 99th percentile and its maximum.
    Leave a further half-unit as a guard band. Ramp up over half a unit,
    capping the adjustment at eight log-odds units. Experimental score only.
    """
    m=load()[1]
    upper=np.asarray(m['upper'])
    width=np.maximum(upper-m['tails'][0],1e-6)
    excess=((np.asarray(values)-upper)/width).max(axis=-1)
    return 8*np.clip((excess-.5)*2,0.,1.)

def refine(previous,values):
    from scipy.special import logit
    delta=float(adjustment(values))
    if delta==0:
        return previous
    return float(expit(logit(previous)+delta))
