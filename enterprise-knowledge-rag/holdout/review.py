"""Join a fixed, per-response semantic review to observed traces. No label edits."""
from score import read, out, json, sha, statistics, Counter
from audit import ROOT, HERE, hit, normalize
import re, csv, math

def pct(times,p):
    return sorted(times)[math.ceil(len(times)*p)-1]

def main():
    rows=list(read())
    raw=[json.loads(x) for x in (out/'turns.jsonl').read_text(encoding='utf8').splitlines()]
    notes=(out/'review.txt').read_text(encoding='utf-8-sig').splitlines()
    assert len(rows)==len(raw)==len(notes)==100
    files={}
    checks=[]
    for r,record,note in zip(rows,raw,notes,strict=True):
        key,code,reason=note.split(' ',2)
        assert key==r['id'] and code in ('S','U','N')
        quotes=re.findall(r'^\[(.+?) · (.+?)\]\([^\n]+\)\n\n> (.+)$',r['answer'],re.M)
        direct=0
        for title,page,quote in quotes:
            f=ROOT/'data/knowledge/obs'/(title+'.pages.json')
            if f.is_file():
                if title not in files:
                    files[title]=dict(json.loads(f.read_text(encoding='utf8'))['pages'])
                direct+=int(normalize(quote.strip('…')) in normalize(files[title].get(page,'')))
        sources=record['calls'][0]['sources'] if record['calls'] else []
        strict=next((i for i,s in enumerate(sources,1) if s['title'].endswith(' '+r['doc'])
            and s['page']==f"第 {r['page']} 页" and hit(r,s['text'])),0)
        if not r['rank']:stage='召回未中'
        elif not r['retrieved']:stage='摘录未选中证据片段'
        elif not r['visible']:stage='可见窗口缺锚点'
        else:stage='摘录锚点命中'
        checks.append(dict(id=key,code=code,reason=reason,stage=stage,source_page_rank=strict,
                           checked_pages=direct,question=r['question']))
    with (out/'review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(checks[0]))
        writer.writeheader()
        writer.writerows(checks)
    counts=Counter(c['code'] for c in checks)
    claims=counts['S']+counts['U']
    report=dict(review_counts=counts,answered_faithfulness=counts['S']/claims if claims else None,
       supported_over_all=counts['S']/len(rows),
       strict_page_hits=sum(bool(c['source_page_rank']) for c in checks),
       strict_page_mrr=sum(1/c['source_page_rank'] for c in checks if c['source_page_rank'])/len(rows),
       matched_pdf_quotes=sum(c['checked_pages'] for c in checks),
       stages=Counter(c['stage'] for c in checks),
       anchor_hit_but_not_answered=[c['id'] for c,r in zip(checks,rows) if r['visible'] and c['code']!='S'],
       answered_despite_miss=[c['id'] for c,r in zip(checks,rows) if not r['rank'] and c['code']=='S'],
       route_source=Counter(r['trace']['source'] for r in rows),
       calls=Counter(r['calls'] for r in rows),
       calls_by_type=Counter(call['method'] for item in raw for call in item['calls']),
       traces_hash=sha(out/'turns.jsonl'),review_hash=sha(out/'review.txt'))
    for name,times in [('route',[r['trace']['ms'] for r in rows if 'ms' in r['trace']]),
                       ('search',[sum(t['ms'] for t in r['trace'].get('retrieval',[])) for r in rows if r['calls']])]:
        report[name]=dict(n=len(times),p50_ms=statistics.median(times),p95_ms=pct(times,.95))
    text=json.dumps(report,ensure_ascii=False,indent=2)
    (out/'review.json').write_text(text,encoding='utf8')
    print(text)
if __name__=='__main__':main()
