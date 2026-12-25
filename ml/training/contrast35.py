import os,sys
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from ml.models import cross,evidence
from ml.features.signals import norm
import pyarrow.parquet as pq
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import HashingVectorizer
from scipy.sparse import hstack
import json,re,random
p=Path('work/check35')
def load(name):return json.loads((p/(name+'.json')).read_text(encoding='utf8'))
from ml.models.paired import design
def prepare():
    rng=random.Random(905)
    human=[json.loads(l)[0] for l in Path('work/cross/fit.jsonl').open(encoding='utf8') if json.loads(l)[1]==0]
    rng.shuffle(human)
    neg=human[:3200]
    for i in range(8):
        for _,t in json.loads(Path(f'work/check34/control{i}.json').read_text()):
            neg.append(norm(re.sub('<[^>]+>',' ',t)))
    samples=[]
    for f in ['synthetic_results','results35']:samples+=Path('ml/training',f+'.txt').read_text(encoding='utf8').strip().split('\n\n')
    pos=[[t for t in samples],[],[]]
    negatives=[[],[],[]]
    for t,y,g in load('fit'):
        if g=='academic':continue
        i=1 if g=='books' else 2
        if y:pos[i].append(t)
        else:negatives[i].append(t)
    for i,g in enumerate(['raid_books','raid_abstracts'],1):
        for row in pq.read_table('../v2_train_labeled.parquet',filters=[('register','=',g)],columns=['text','label','generator']).to_pylist():
            if row['label']==0:negatives[i].append(norm(row['text']))
            elif row['generator'] in ['gpt4','chatgpt','mistral-chat','llama-chat','cohere','gpt3']:pos[i].append(norm(row['text']))
    X=design(neg)
    from scipy.sparse import vstack
    weights=[];bias=[]
    for j in range(3):
        L=negatives[j]+pos[j]
        A=vstack((X,design(L)),format='csr')
        y=np.zeros(A.shape[0]);y[-len(pos[j]):]=1
        m=LinearSVC(C=4,class_weight='balanced',dual=True,random_state=225,max_iter=1500).fit(A,y)
        weights.append(m.coef_[0]);bias.append(m.intercept_[0])
        print(j,len(pos[j]),flush=True)
    w=np.array(weights,dtype='<f4')
    np.savez(p/'contrast.npz',w=w,b=bias)
if __name__=='__main__':prepare()
