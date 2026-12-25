"""One field-independent English classifier. No topic lookup at inference."""
import hashlib,json,re
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.sparse import hstack
from scipy.special import expit
from sklearn.feature_extraction.text import HashingVectorizer
ROOT=Path('artifacts/cross')
D=2**20
WORD=re.compile(r"[A-Za-z]+(?:['â€™][A-Za-z]+)?|\d+(?:[.,]\d+)*|[^\w\s]")
FUNCTION=set("""a an and are as at be been being but by can could did do does down each even for from had has have he her here him his how i if in into is it its may might more most much my no nor not of off on one only or other our out over own she should so some such than that the their them then there these they this those through to too under up us very was we were what when where which while who will with would you your about after also any before between both during few first for further just like many me now once same several since still until well why yet""".split())
def patterns(t):
    tokens=WORD.findall(t.replace('â€™',"'"))
    surface=[]
    shape=[]
    for token in tokens:
        w=token.lower()
        if w[0].isdigit():w='0'
        surface.append(w)
        if w in FUNCTION or len(w)==1:tag=w
        elif token.isupper():tag='ACR'
        elif "'" in w:tag='APO'
        elif token.istitle():tag='CAP'
        elif len(w)>4:tag='_'+w[-3:]
        else:tag='S'
        shape.append(tag)
    return ' '.join(surface),' '.join(shape)
def design(texts):
    x,y=zip(*(patterns(t) for t in texts))
    def vector(strings,n,width):
        return HashingVectorizer(n_features=width,tokenizer=str.split,token_pattern=None,
            lowercase=False,ngram_range=(1,n),dtype=np.float32).transform(strings)
    return hstack((vector(x,2,D),vector(y,3,D//2)*.75),format='csr')
@lru_cache(maxsize=1)
def load():
    meta=json.loads((ROOT/'report.json').read_text())
    data=(ROOT/'weights.f32').read_bytes()
    if len(data)!=6*D or hashlib.sha256(data).hexdigest()!=meta['sha256']:
        raise ValueError('Cross-domain model failed verification')
    return np.frombuffer(data,dtype='<f4'),meta
def predict(texts):
    w,m=load()
    return expit((design(texts)@w)*m['scale']+m['bias'])

def combine(previous,current):
    from scipy.special import logit
    a,b,c,d=load()[1]['combiner']
    x,y=logit(np.clip([previous,current],.0001,.9999))
    return float(expit(a*np.logaddexp(x,0)+b*y+c*np.logaddexp(y,0)+d))
