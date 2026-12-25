"""Language-aware scoring with local numeric coefficients."""
from functools import lru_cache
from pathlib import Path
import json, hashlib, re
import numpy as np
from scipy.sparse import hstack
from scipy.special import expit
from sklearn.feature_extraction.text import HashingVectorizer

ROOT=Path('artifacts/languages')
NAMES={'en':'English','ur':'Urdu','ar':'Arabic','zh':'Chinese','bg':'Bulgarian','id':'Indonesian',
       'fr':'French','de':'German','ru':'Russian','pt':'Portuguese','es':'Spanish'}
D=2**17
def tokens(text,lang):
    if lang=='zh':
        return re.findall(r'[\u3400-\u9fff]|[a-zA-Z0-9]+|[^\s]',text)
    return text.split()

def join(words,lang):
    return ('' if lang=='zh' else ' ').join(words)

def vectorize(texts,lang):
    clean=[re.sub(r'\d+','0',s.lower()) for s in texts]
    chars=HashingVectorizer(analyzer='char',ngram_range=(2,4),n_features=D,dtype=np.float32)
    words=HashingVectorizer(token_pattern=r'(?u)\w+|[^\w\s]',ngram_range=(1,2),n_features=D,dtype=np.float32)
    return hstack((chars.transform(clean),words.transform(clean)),format='csr')

@lru_cache(maxsize=1)
def metadata():
    return json.loads((ROOT/'report.json').read_text(encoding='utf8'))

@lru_cache(maxsize=12)
def weights(lang):
    info=metadata()[lang] if lang=='de_document' else metadata()['languages'][lang]
    data=(ROOT/(lang+'.f32')).read_bytes()
    if len(data)!=8*D or hashlib.sha256(data).hexdigest()!=info['sha256']:
        raise ValueError('Invalid model checksum')
    return np.frombuffer(data,dtype='<f4')

def predict(words,lang):
    info=metadata()['languages'][lang]
    width=min(len(words),info['width'])
    count=(len(words)+width-1)//width
    starts=[i*(len(words)-width)//max(1,count-1) for i in range(count)]
    texts=[join(words[i:i+width],lang) for i in starts]
    margins=vectorize(texts,lang) @ weights(lang)
    value=float(expit(margins*info['scale']+info['bias']).mean())
    if lang=='de' and len(words)>64:
        doc=metadata()['de_document']
        margin=(vectorize([' '.join(words)],lang) @ weights('de_document'))[0]
        p=float(expit(doc['scale']*margin+doc['bias']))
        blend=min(1.0,(len(words)-64)/64)
        value+=blend*(p-value)
    return value
