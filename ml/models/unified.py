"""Portable inference for the 64-word linear detector. Mirror unified.cpp exactly."""
import hashlib
import json
import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

D=1<<22
MASK=(1<<32)-1

def mix(x):
    x=((x^(x>>16))*0x7feb352d)&MASK
    x=((x^(x>>15))*0x846ca68b)&MASK
    return (x^(x>>16))&(D-1)

def features(text):
    tokens=re.findall(rb'[^\x00-\x20]+',re.sub(rb'[0-9]+',b'0',text.encode('utf8').lower()))
    result=[]
    # Spread complete windows across the input, including its final words.
    count=(len(tokens)+63)//64 if len(tokens)>=64 else 0
    for part in range(count):
        i=part*(len(tokens)-64)//max(1,count-1)
        keys=[]
        prev=0
        for word in tokens[i:i+64]:
            h=2166136261
            for ch in word:
                h=((h^ch)*16777619)&MASK
            keys.extend((mix(h),mix(h^((prev*16777619)&MASK)^0xabcdef01)))
            prev=h
        result.append(keys)
    return result

def margins(text,weights):
    keys=features(text)
    if not keys:return np.array([])
    return weights[np.asarray(keys)].sum(axis=1,dtype=np.float64)

@lru_cache(maxsize=1)
def load():
    folder=Path('artifacts/unified')
    meta=json.loads((folder/'report.json').read_text())
    blob=(folder/'weights.f32').read_bytes()
    if len(blob)!=D*4 or hashlib.sha256(blob).hexdigest()!=meta['sha256']:
        raise ValueError('Invalid weights')
    return np.frombuffer(blob,dtype='<f4'),meta

def estimate(text):
    try:
        weights,meta=load()
    except (OSError,KeyError,ValueError):
        return None
    z=margins(text,weights)
    if not len(z):return None
    scores=1/(1+np.exp(-np.clip(meta['slope']*z+meta['intercept'],-40,40)))
    doc=meta['document_calibration']
    mean=float(np.clip(scores.mean(),1e-6,1-1e-6))
    value=doc['slope']*math.log(mean/(1-mean))+doc['intercept']
    return dict(score=1/(1+math.exp(-value)),windows=len(z))
