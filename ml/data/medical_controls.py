import urllib.request,urllib.parse,json,time
from pathlib import Path
p=Path('work/check34');p.mkdir(exist_ok=True)
for i,term in enumerate(['clinical outcomes','epidemiology','immune response','metabolic','neurology','cardiology','physiology','imaging','psychology','genetics','rehabilitation','nutrition','ecology','quality of life','surgery','neuroscience']):
    path=p/f'control{i}.json'
    if path.exists():continue
    params=dict(query=f'ABSTRACT:"{term}" AND FIRST_PDATE:[2008-01-01 TO 2020-12-31] AND LANG:eng AND SRC:MED AND HAS_ABSTRACT:Y',resultType='core',pageSize=300,format='json')
    try:
        url='https://www.ebi.ac.uk/europepmc/webservices/rest/search?'+urllib.parse.urlencode(params)
        with urllib.request.urlopen(url,timeout=45) as stream:rows=json.load(stream)['resultList']['result']
        out=[(r['id'],r['abstractText']) for r in rows if 'abstractText' in r]
        path.write_text(json.dumps(out));print(i,len(out),flush=True)
    except Exception as e:
        print(str(e)[:180],flush=True)
        if i>1 and not list(p.glob('control*')):break
    time.sleep(1)

if not all((p/f'control{i}.json').exists() for i in range(16)):raise RuntimeError('Incomplete reference data')
