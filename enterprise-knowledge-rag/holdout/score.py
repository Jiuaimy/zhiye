"""Score frozen cases. Never run the model, change the labels or import the serving app."""
import csv
import json
import re
import statistics
import sys
from collections import Counter
from audit import HERE, ROOT, cases, sha, hit, normalize

out=ROOT.parent/'验收结果/obs100'
src=ROOT.parent/'agent-service-toolkit/src'
sys.path.insert(0,str(src))
from support_excerpt import excerpt

def read():
    f=json.loads((HERE/'frozen.json').read_text(encoding='utf8'))
    for path,digest in f['hashes'].items():
        if sha(ROOT/path)!=digest: raise ValueError(path)
    if sha(src/'support_excerpt.py')!=(out/'excerpt.sha256').read_text(encoding='utf-8-sig').strip().lower():
        raise ValueError('excerpt code changed')
    rows=cases()
    turns=[json.loads(line) for line in (out/'turns.jsonl').read_text(encoding='utf8').splitlines()]
    assert len(turns)<=len(rows)
    for row,t in zip(rows,turns):
        assert row['id']==t['id']
        sources=t['calls'][0]['sources'] if t['calls'] else []
        rank=next((i for i,s in enumerate(sources,1) if hit(row,s['text'])),None)
        assert rank==t['rank']
        citations=re.findall(r'^\[(.+?) · (.+?)\]\([^\n]+\)\n\n> (.+)$',t['answer'],re.M)
        quotes=re.findall(r'^> (.+)$',t['answer'],re.M)
        verified=[]
        replay=[]
        for title,page,text in citations:
            s=next((s for call in t['calls'] for s in call['sources'] if s['title']==title and s['page']==page and normalize(text.strip("…")) in normalize(s['text'])),None)
            if s:
                verified.append(s)
                proposal=excerpt(row['question'],s['text'])
                assert proposal.strip('…') in ' '.join(s['text'].split())
                replay.append(proposal)
        yield dict(**row,rank=rank,ms=t['ms'],route=t['trace']['tool'],calls=len(t['calls']),
                   retrieved=any(hit(row,s['text']) for s in verified),
                   visible=any(hit(row,q) for q in quotes),
                   replay_visible=any(hit(row,q) for q in replay),
                   quotes=len(quotes),verified=len(verified),
                   first=sources[0]['title'].removeprefix('对象存储服务 OBS ') if sources else '-',
                   answer=t['answer'],replay=replay,trace=t['trace'])

def aggregate(rows):
    n=len(rows)
    q=sum(r['quotes'] for r in rows)
    v=sum(r['verified'] for r in rows)
    times=sorted(r['ms'] for r in rows)
    return dict(n=n,recall1=sum(r['rank']==1 for r in rows)/n,
        recall5=sum(bool(r['rank']) for r in rows)/n,
        mrr5=round(sum(1/r['rank'] if r['rank'] else 0 for r in rows)/n,5),
        cited_gold=sum(r['retrieved'] for r in rows),
        visible_gold=sum(r['visible'] for r in rows), replay_gold=sum(r['replay_visible'] for r in rows),
        quote_count=q,verified=v,requests=sum(r['calls'] for r in rows),
        p50_ms=statistics.median(times),p95_ms=times[(95*n+99)//100-1],
        mean_ms=round(statistics.mean(times),1),max_ms=max(times))

def review(rows):
    for r in rows:
        print(r['id'],r['rank'],r['question'],r['first'],int(r['visible']),int(r['replay_visible']))
        for line in re.findall(r'^> (.+)$',r['answer'],re.M):
            print(' ',re.sub(r'\s+','',line))

if __name__=='__main__':
    rows=list(read())
    if len(sys.argv)>1:
        review(rows[int(sys.argv[1])-1:int(sys.argv[2])])
        sys.exit()
    assert len(rows)==100
    scores=aggregate(rows)
    scores['groups']={group:aggregate([r for r in rows if r['group']==group]) for group in dict.fromkeys(r['group'] for r in rows)}
    scores['routes']=dict(Counter(r['route'] for r in rows))
    scores['miss']=[r['id'] for r in rows if not r['rank']]
    scores['gains']=[r['id'] for r in rows if r['replay_visible'] and not r['visible']]
    scores['losses']=[r['id'] for r in rows if not r['replay_visible'] and r['visible']]
    scores['raw_hash']=sha(out/'turns.jsonl')
    fields=[k for k in rows[0] if k not in ('answer','replay','trace','anchors')]
    with (out/'scored.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    (out/'results.json').write_text(json.dumps(scores,ensure_ascii=False,indent=2),encoding='utf8')
    print({k:v for k,v in scores.items() if k!='groups'})
