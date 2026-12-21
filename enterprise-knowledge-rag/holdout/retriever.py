"""Measure first-hop retrieval on every case, supplementing only missing gateway searches."""
from score import read,out, json,hit,sha
from urllib.request import Request,urlopen,build_opener,ProxyHandler
from time import perf_counter
from audit import HERE
rows=list(read())
assert len(rows)==100
client=build_opener(ProxyHandler({}))
extra=out/'supplement.jsonl'
saved={r['id']:r for r in map(json.loads,extra.read_text(encoding='utf8').splitlines())} if extra.exists() else {}
ranks=[]
for r in rows:
    if r['calls']:
        ranks.append(r['rank'])
        continue
    if r['id'] not in saved:
        req=Request('http://127.0.0.1:8782/api/ask',
            data=json.dumps(dict(scope='obs',question=r['question'],top_k=5,generate=False,retrieval='hybrid')).encode(),
            headers={'Content-Type':'application/json'})
        start=perf_counter()
        with client.open(req,timeout=120) as res:
            sources=json.load(res)['sources']
        rank=next((i for i,s in enumerate(sources,1) if hit(r,s['text'])),None)
        result=dict(id=r['id'],rank=rank,ms=round(1000*(perf_counter()-start)),sources=sources)
        with extra.open('a',encoding='utf8') as file:
            file.write(json.dumps(result,ensure_ascii=False)+'\n')
        saved[r['id']]=result
    ranks.append(saved[r['id']]['rank'])
    print(r['id'],r['route'],ranks[-1],flush=True)
data=dict(n=len(rows),supplemented=len(saved),recall5=sum(bool(i) for i in ranks)/len(rows),
    mrr5=round(sum(1/i if i else 0 for i in ranks)/len(rows),6),
    ranks=dict(zip([r['id'] for r in rows],ranks)))
print(data['recall5'],data['mrr5'])
(out/'retriever.json').write_text(json.dumps(data,indent=2),encoding='utf8')
