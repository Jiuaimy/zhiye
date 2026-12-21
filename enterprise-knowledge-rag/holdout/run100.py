"""Serial HTTP replay through an isolated loopback instance of the real gateway."""
from audit import HERE,ROOT,cases,sha,hit
import sys,os,json,time,tempfile,threading,socket,hashlib
import httpx,uvicorn
from pathlib import Path
src=ROOT.parent/'agent-service-toolkit/src'
sys.path.insert(0,str(src))
os.environ['LANGSMITH_TRACING']='false'
os.environ['SUPPORT_RETRIEVAL']='hybrid'
import support_api
import support_agent
out=ROOT.parent/'验收结果/obs100'
out.mkdir(parents=True,exist_ok=True)
path=out/'turns.jsonl'
frozen=json.loads((HERE/'frozen.json').read_text(encoding='utf8'))
def verify():
    for file,digest in frozen['hashes'].items():
        if sha(ROOT/file)!=digest:raise RuntimeError(file)
verify()
captured=[]
search=support_agent.search_manual
async def capture(client,query,method):
    rows=await search(client,query,method)
    captured.append((method,rows))
    return rows
support_agent.search_manual=capture
manifest={str(f.name):sha(f) for f in (src/'support_api.py',src/'agents/support_agent.py',src/'support_router.py',Path(__file__),HERE/'frozen.json')}
if (out/'manifest.json').exists():
    assert json.loads((out/'manifest.json').read_text())==manifest
else:(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
done=[json.loads(line)['id'] for line in path.read_text(encoding='utf8').splitlines()] if path.exists() else []
data=cases()
assert done==[c['id'] for c in data[:len(done)]]
def measure(client,row):
    auth=client.post('/sessions').raise_for_status().json()
    captured.clear()
    start=time.perf_counter()
    res=client.post('/sessions/'+auth['thread']+'/chat',json={'message':row['question']},headers={'Authorization':'Bearer '+auth['token']})
    ms=round(1000*(time.perf_counter()-start))
    result=res.raise_for_status().json()
    calls=[]
    for method,items in captured:
        calls.append(dict(method=method,sources=[dict(title=s['title'],page=s['section'],text=s['text']) for s in items]))
    sources=calls[0]['sources'] if calls else []
    rank=next((i for i,s in enumerate(sources,1) if hit(row,s['text'])),None)
    return dict(id=row['id'],rank=rank,ms=ms,trace=result['trace'],answer=result['content'],calls=calls)
with tempfile.TemporaryDirectory() as home,socket.socket() as sock:
    os.environ['SUPPORT_HOME']=home
    sock.bind(('127.0.0.1',0))
    base='http://127.0.0.1:'+str(sock.getsockname()[1])
    server=uvicorn.Server(uvicorn.Config(support_api.app,log_level='error'))
    worker=threading.Thread(target=server.run,kwargs={'sockets':[sock]},daemon=True)
    worker.start()
    try:
        while not server.started:
            if not worker.is_alive(): raise RuntimeError('gateway')
            time.sleep(.05)
        with httpx.Client(base_url=base,trust_env=False,timeout=260) as client,path.open('a',encoding='utf8') as stream:
            for row in data[len(done):]:
                record=measure(client,row)
                stream.write(json.dumps(record,ensure_ascii=False)+'\n')
                stream.flush()
                print(row['id'],record['rank'],record['ms'],flush=True)
    finally:
        server.should_exit=True
        worker.join(10)
verify()
