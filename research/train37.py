import os,sys,random,re,json
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.insert(0,str(Path('../..').resolve()))
from ml.models.paired import design
from ml.features.signals import norm
from sklearn.svm import LinearSVC
import numpy as np
def read(f):return json.loads(Path(f+'.json').read_text(encoding='utf8'))
def features(rows):
    from scipy.sparse import vstack
    return vstack([design([norm(r[0]) for r in rows[i:i+300]]) for i in range(0,len(rows),300)])
if __name__=='__main__':
    rows=read('fit')
    neg=[t for t,y,g in map(json.loads,open('../cross/fit.jsonl',encoding='utf8')) if not y]
    rows.extend([t,0,'other'] for t in random.Random(37).sample(neg,3200))
    rows.extend([t,0,'other'] for t,y,g,s in read('../new36/support') if not y)
    for i in range(6):
        rows.extend([re.sub('<[^>]+>',' ',t),0,'other'] for _,t in read('../check34/control'+str(i)))
    print(len(rows))
    X=features(rows)
    weights=[];bias=[]
    for g in ['chapters','abstracts','biomedical','results','stories','all']:
        y=np.array([int(label and (cat==g or g=='all')) for _,label,cat in rows])
        mask=np.array([not label or cat==g or g=='all' for _,label,cat in rows])
        model=LinearSVC(C=6,dual=True,class_weight='balanced',random_state=37).fit(X[mask],y[mask])
        weights.append(model.coef_[0].astype('f'));bias.append(model.intercept_[0])
        print(g,sum(y))
    np.savez_compressed('boost',w=weights,b=bias)
