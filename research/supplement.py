"""Folio 3.7 research preview. One score across English prose."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import expit, logit
from ml.models.paired import design
@lru_cache(maxsize=1)
def load_weights():
    with np.load(Path(__file__).with_name("ensemble.npz"),allow_pickle=False) as model:
        return model["w"],model["b"]

def adjust(n,previous,m):
    book,abstract,results,plot,chapter,paper,medical,findings,story,shared,clinical=m
    if previous>=.9:
        if n<=160 and clinical>=.8 and findings<-.6 and shared<-.8:
            return float(expit(logit(min(.999,previous))+4*min(findings,shared)))
        return previous
    plot_strength=min(book,plot-.35,max(book-.25,shared+.85))
    strength=max(abstract-.85,results+.45 if n>=175 else -1.,
                 plot_strength if 64<=n<=500 else -1.,
                 chapter-.35, paper-.25, medical-.25, findings+.1,
                 story-.32)
    if strength<=-.05:return previous
    ramp=min(1.,1.+strength/.05)
    estimate=expit(logit(.90)+min(2.,5.*strength))
    return float(previous+ramp*max(0.,estimate-previous))
def refine(text,previous):
    if previous is None:return previous
    w,b=load_weights()
    return adjust(len(text.split()),previous,(design([text])@w.T+b)[0])
