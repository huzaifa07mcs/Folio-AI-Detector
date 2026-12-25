"""Start on loopback only. Reuse an existing Folio instance on this port."""
import os,sys,threading,time,webbrowser,urllib.request,json,socket
import uvicorn
port=int(os.getenv('FOLIO_PORT','8765'))
url=f'http://127.0.0.1:{port}'
def running():
    try:
        with urllib.request.urlopen(url+'/api/v1/health',timeout=1) as r:
            return json.load(r).get('service')=='Folio'
    except (OSError,ValueError):return False
def show():
    for _ in range(100):
        if running():
            if '--no-browser' not in sys.argv:webbrowser.open(url)
            return
        time.sleep(.25)
if __name__=='__main__':
    if running():show()
    else:
        print('Folio ·',url,'· Keep this window open. Press Ctrl+C to stop.',flush=True)
        threading.Thread(target=show,daemon=True).start()
        uvicorn.run('backend.app:app',host='127.0.0.1',port=port,access_log=False,proxy_headers=False,log_level='warning')
