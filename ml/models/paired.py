"""Apply independent word and character pattern checks to English prose."""
from pathlib import Path
from functools import lru_cache
import hashlib,json,re
from scipy.sparse import hstack
from scipy.special import expit,logit
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from ml.models import evidence
ROOT=Path('artifacts/paired')
def design(ts):
    def stylistic(t):
        t=re.sub(r'\d+(?:[.,]\d+)*','0',t)
        return re.sub(r'\b[A-Z][a-z]+\b','NAME',t)
    char=HashingVectorizer(n_features=2**18,analyzer='char',ngram_range=(3,4),binary=True,alternate_sign=False,dtype=np.float32)
    return hstack((char.transform(stylistic(t) for t in ts),evidence.design(ts)),format='csr')

@lru_cache(maxsize=1)
def load():
    m=json.loads((ROOT/'report.json').read_text())
    data=(ROOT/'weights.f32').read_bytes()
    if len(data)!=3*(2*evidence.D+2**18)*4 or hashlib.sha256(data).hexdigest()!=m['sha256']:
        raise ValueError('Paired model verification failed')
    return np.frombuffer(data,dtype='<f4').reshape(3,-1),np.asarray(m['bias'])

def margins(texts):
    weights,bias=load()
    matrix=design(texts)
    return matrix @ weights[:,:2**18+evidence.D].T+bias[:3],matrix[:,2**18:] @ weights[:,2**18+evidence.D:].T+bias[3:]

def blend(previous,values,a,b):
    # Strong corroboration only. Lower confidence passages keep the earlier score.
    prior=logit(np.clip(previous,.001,.999))
    signals=np.array([b[0]-.60,
                      .8*a[0]+.2*values[0]+.05*prior+.50,
                      .5*(a[1]+b[1])+.10*prior-.45,
                      .5*(a[2]+b[2])-.40])
    strongest=float(signals.max())
    if strongest<=-.15:
        return previous
    confidence=expit(logit(.9)+min(2.5,10*strongest))
    ramp=min(1.,(strongest+.15)/.15)
    return float(previous+ramp*max(0.,confidence-previous))

def refine(text,previous,values):
    if previous>=.9:
        return previous
    a,b=margins([text])
    return blend(previous,values,a[0],b[0])
