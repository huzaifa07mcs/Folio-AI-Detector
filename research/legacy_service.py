"""Loopback-only ASGI service. Never log requests, documents or validation bodies."""
import os
for var in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[var]='1'
import hashlib,json,re,sys,subprocess,threading,math,time
from pathlib import Path
from collections import deque,Counter
from urllib.parse import urlsplit
from fastapi import FastAPI,HTTPException,Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse,FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field,ConfigDict
from typing import Literal
from starlette.concurrency import run_in_threadpool
from ml.models.unified import estimate,load as load_weights
from ml.features.signals import norm
from ml.models import languages as multi
from ml.models import cross,evidence,paired
import langid
from threadpoolctl import threadpool_limits
app=FastAPI(title='Folio Ã‚Â· local detection',version='1.0',docs_url=None,redoc_url=None)
lock=threading.Lock()
hits=deque()
counts=Counter()
version='3.5.0'
try:
    _,report=load_weights()
    _,cross_report=cross.load()
    _,evidence_report=evidence.load()
    paired.load()
    score_metrics=json.loads((paired.ROOT/"evaluation.json").read_text()) if (paired.ROOT/"evaluation.json").exists() else {}
    if len(cross_report['combiner'])!=4:raise ValueError('Invalid calibration')
    profiles=multi.metadata()['languages']
    multi.weights('de_document')
    for code in multi.NAMES:
        multi.weights(code)
except (OSError,KeyError,ValueError):
    report=None

def ready():
    if report is None:raise HTTPException(503,'Folio could not verify the model files. Restart after restoring the installation.')
@app.exception_handler(RequestValidationError)
async def bad_input(request,exception):
    return JSONResponse({'detail':'Provide valid text between 1 and 50,000 characters or a supported file.'},422)
@app.middleware('http')
async def guard(request:Request,call_next):
    def reject(code,message):return JSONResponse({'detail':message},code)
    host=request.headers.get('host','')
    if not re.fullmatch(r'(127\.0\.0\.1|localhost)(:\d{1,5})?',host):return reject(403,'Local access only.')
    origin=request.headers.get('origin')
    if origin and origin!='http://'+host:return reject(403,'Only the local interface can submit requests.')
    if request.method=='POST':
        length=request.headers.get('content-length','')
        if 'transfer-encoding' in request.headers or not length.isdigit():return reject(411,'A content length is required.')
        if len(length)>9 or int(length)>2150000:return reject(413,'Uploads are limited to 2 MiB.')
        now=time.monotonic()
        while hits and hits[0]<now-60:hits.popleft()
        if len(hits)>=30:return reject(429,'Please wait a minute before submitting again.')
        hits.append(now)
    try:r=await call_next(request)
    except Exception:return reject(500,'Analysis failed. Check local model files and try again.')
    r.headers.update({'Cache-Control':'no-store','X-Content-Type-Options':'nosniff','Referrer-Policy':'no-referrer',
        'Content-Security-Policy':"default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"})
    return r
class Document(BaseModel):
    model_config=ConfigDict(extra='forbid')
    text:str=Field(min_length=1,max_length=50000)
class Feedback(BaseModel):
    consent:Literal[True]
    rating:Literal['helpful','unclear']
@app.get('/api/v1/health')
def health():
    return dict(status='ready' if report else 'model-not-ready',version=version,service='Folio')
@app.get('/api/v1/model-info')
def info():
    ready()
    return dict(version=version,languages=multi.NAMES,minimum=profiles['en']['minimum'],limits='Continuous prose only. No authorship or span attribution.')
@app.get('/api/v1/model-metrics')
def metrics():
    ready()
    return dict(cross_report,languages=profiles,names=multi.NAMES,update=score_metrics or evidence_report.get("evaluation",{}))
@app.post('/api/v1/feedback')
def feedback(body:Feedback):
    ready()
    with lock:counts['feedback_'+body.rating]+=1
    return {'status':'counted for this session only'}
def non_prose(text):
    lines=[line.strip() for line in text.splitlines() if line.strip()]
    code=sum(bool(re.search(r'^(?:def |class \w+[:(]|from \S+ import |import \w+|(?:const|let|var|return|function)\s+|#include|[{}])|(?:=>|==|:=|[;{}]$)', line)) for line in lines)
    refs=sum(bool(re.search(r'^(?:\[\d+\]|\d+[.)]\s+)|\bet al\..{0,20}\b(?:19|20)\d\d\b',line)) for line in lines)
    if len(lines)>=3 and (code>=.6*len(lines) or refs>=.7*len(lines)):
        return True
    return len(re.findall(r'\bdef \w+\([^)]*\):|\bet al\. \(\d{4}\)',text))>=3 and len(text.split())<25*len(re.findall(r'\bdef \w+\(|\bet al\.',text))

def analyze(text):
    ready()
    t=norm(text)
    if not t or '\x00' in t or not any(c.isalpha() for c in t):
        raise HTTPException(422,'Enter a passage of readable text.')
    words=t.split()
    result=dict(version=version,words=len(words),characters=len(text),language='Unchecked',
                ai_likelihood=None,status='abstained',warnings=[])
    def abstain(message):
        result['warnings'].append(message)
        return result
    if non_prose(text):
        return abstain('Use continuous prose. Code, lists and bibliographies cannot be assessed reliably.')
    with lock,threadpool_limits(1):
        lang=langid.classify(t[:4000])[0]
        result['language']=lang
        if lang not in profiles:
            return abstain('Language not recognized as supported. Try a longer passage in one language.')
        words=multi.tokens(t,lang)
        result['words']=len(words)
        minimum=profiles[lang]['minimum']
        unit='text units' if lang=='zh' else 'words'
        if len(words)<minimum:
            return abstain(f'Use at least {minimum} {unit} of continuous prose.')
        lower=[w.casefold() for w in words]
        triples=set(zip(lower,lower[1:],lower[2:]))
        if len(set(lower))<12 or len(triples)<0.15*(len(words)-2):
            return abstain('This passage is highly repetitive. Try a more varied sample.')
        # Fade in the 64-word classifier over 32 words, avoiding a hard switch.
        weight=min(1.0,max(0.0,(len(words)-64)/32)) if lang=='en' else 0.0
        score=0.0
        if weight>0:
            prediction=estimate(t)
            if prediction is None:
                return abstain('Try a longer sample of continuous prose.')
            score=weight*prediction['score']
        if weight<1:
            score+=(1-weight)*multi.predict(words,lang)
        if lang=='en':
            score=cross.combine(score,float(cross.predict([t])[0]))
            values=evidence.margins([t])[0]
            score=paired.refine(t,evidence.refine(score,values),values)
        if lang=='de':
            result['warnings'].append('Experimental German estimate. Results vary by source and length and cannot prove authorship.')
        elif lang!='en' or len(words)<100:
            result['warnings'].append('Experimental estimate. Short passages and specialized terms can mislead the detector.')
        else:
            result['warnings'].append('This score cannot prove authorship. Folio often misses AI writing in research papers.')
        result.update(status='analyzed',ai_likelihood=score)
    return result
@app.post('/api/v1/analyze')
def analyze_text(body:Document):
    return analyze(body.text)
def read_doc(data,ext):
    try:
        result=subprocess.run([sys.executable,'-I',str(Path(__file__).with_name('extract.py')),ext],input=data,
           stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=10,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    except subprocess.TimeoutExpired:raise HTTPException(422,'File processing timed out.')
    if result.returncode==2:raise HTTPException(422,'No readable text. For scanned PDFs, use OCR first.')
    if result.returncode==3:raise HTTPException(413,'Document exceeds 50,000 characters.')
    if result.returncode:raise HTTPException(422,'Unreadable or protected file. Try UTF-8 TXT, DOCX or a text PDF under 41 pages.')
    return result.stdout.decode()
@app.post('/api/v1/analyze-file',openapi_extra={'requestBody':{'required':True,'content':{'multipart/form-data':{'schema':{'type':'object','properties':{'file':{'type':'string','format':'binary'}}}}}}})
async def file(request:Request):
    ready()
    async with request.form(max_files=1,max_fields=0) as form:
        upload=form.get('file')
        ext=Path(getattr(upload,'filename','') or '').suffix.lower()
        if ext not in ['.pdf','.docx','.txt']:raise HTTPException(415,'Choose TXT, PDF or DOCX.')
        b=await upload.read(2097153)
        if len(b)>2097152:raise HTTPException(413,'Uploads are limited to 2 MiB.')
    t=await run_in_threadpool(read_doc,b,ext)
    return await run_in_threadpool(analyze,t)
app.mount('/',StaticFiles(directory='frontend',html=True),name='ui')
