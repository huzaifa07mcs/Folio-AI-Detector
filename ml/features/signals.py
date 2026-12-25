import math,re,zlib,unicodedata
from collections import Counter
from statistics import fmean,pstdev
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
TOKEN=re.compile(r"[a-z]+(?:['’][a-z]+)?|\d+")
def norm(t):
    t=unicodedata.normalize('NFKC',t)
    t=re.sub(r'(?:https?://|www\.)\S+|(?<![\w.+-])[\w.+-]+@[\w.-]+\.\w+|(?<!\w)(?:\+?\d[\s().-]*){10,15}(?!\w)',' ',t)
    return ' '.join(t.split())
def mtld(words):
    types=set();n=0;chunks=0
    for w in words:
        n+=1;types.add(w)
        if len(types)/n<=.72:
            chunks+=1;n=0;types.clear()
    if n:chunks+=(1-len(types)/n)/.28
    return len(words)/max(chunks,1)
def features(text):
    s=text.lower()
    w=TOKEN.findall(s) or ['']
    n=len(w)
    c=Counter(w)
    sentences=[a for a in (TOKEN.findall(x) for x in re.split(r'[.!?]+(?:\s|$)',s)) if a] or [w]
    lengths=list(map(len,sentences))
    avg=fmean(lengths); sd=pstdev(lengths)
    sets=list(map(set,sentences))
    overlap=[len(a&b)/len(a|b) for a,b in zip(sets,sets[1:])]
    def freq(group):return sum(c[t] for t in group.split())/n
    def repeat(k):return 1-len(set(zip(*(w[i:] for i in range(k)))))/max(1,n-k+1)
    def entropy(counts,total):return -sum((a/total)*math.log2(a/total) for a in counts)
    f=dict(mean_sentence=avg,sentence_sd=sd,burstiness=(sd-avg)/(sd+avg),opening_diversity=len(set(a[0] for a in sentences))/len(sentences),
           avg_word=fmean(map(len,w)),long_word=sum(len(a)>7 for a in w)/n,diversity=len(c)/n,hapax=sum(v==1 for v in c.values())/n,
           mattr=fmean(len(set(w[i:i+40]))/min(n,40) for i in range(0,max(1,n-39),5)),mtld=mtld(w),entropy=entropy(c.values(),n),
           repeat2=repeat(2),repeat3=repeat(3),compression=len(zlib.compress(s.encode(),1))/max(1,len(s.encode())),
           uppercase=sum(ch.isupper() for ch in text)/n,numeric=sum(a.isdigit() for a in w)/n,
           adjacent_overlap=fmean(overlap or [0]),overlap_sd=pstdev(overlap or [0]),peak_frequency=max(c.values())/n,
           first_person=freq('i me my we our us mine ours'),second_person=freq('you your yours'),third_person=freq('he she it they their them his her its'),
           connectives=freq('however moreover furthermore therefore consequently finally although thus meanwhile instead yet also'),
           articles=freq('a an the'),conjunctions=freq('or and but so nor yet'),prepositions=freq('in by for of with to from on at through over into'),
           subordinate=freq('because while since when although if unless that which who'),modal=freq('could can should would might must may'),
           passive_proxy=len(re.findall(r'\b(?:was|were|is|are|be|been)\s+\w+ed\b',s))/n,
           adverb_proxy=sum(a.endswith('ly') for a in w)/n,reading_ease=206.835-1.015*avg-84.6*sum(max(1,len(re.findall('[aeiouy]+',a))) for a in w)/n)
    for k,chars in dict(comma=',',stop='.',question='?',exclaim='!',colon=':;',quote='"“”',apostrophe="'’",dash='—–',hyphen='-',bracket='()[]').items():
        f[k]=sum(s.count(ch) for ch in chars)/n
    return f
def matrix(texts):
    return np.array([list(features(t).values()) for t in texts])
class Reference:
    """Smoothed hashed unigram and bigram probabilities by class."""
    def fit(self,x,y):
        self.parts=[]
        for k in [1,2]:
            v=HashingVectorizer(ngram_range=(k,k),n_features=2**18,alternate_sign=False,norm=None)
            X=v.transform(x)
            probs=[]
            for label in (0,1):
                counts=np.asarray(X[y==label].sum(axis=0)).flatten()+.1
                probs.append(np.log(counts/counts.sum()))
            self.parts.append((v,np.array(probs).T))
        return self
    def transform(self,x):
        cols=[]
        for v,p in self.parts:
            X=v.transform(x)
            n=np.maximum(1,X.sum(axis=1).A)
            mean=X@p/n
            cols.extend([-mean,np.sqrt(np.maximum(0,X@(p*p)/n-mean**2)),(mean[:,1]-mean[:,0])[:,None]])
        return np.hstack(cols)
