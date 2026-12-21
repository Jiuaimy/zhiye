from pathlib import Path
import sys, json, hashlib,re
from difflib import SequenceMatcher
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from evaluation.run import normalize,load_obs_cases
def cases():
    rows=[]
    for line in (HERE/'questions.txt').read_text(encoding='utf-8-sig').splitlines():
        if line.startswith('#'):
            group=line[1:]
            continue
        page,rest=line.split(' ',1)
        q,anchors=rest.rsplit(' ',1)
        doc={'o':'obsutil','p':'Python'}.get(page[0],'常见问题')
        rows.append(dict(id=f'H{len(rows)+1:03}',group=group,question=q,doc=doc,page=int(page.lstrip('op')),anchors=anchors.split('|')))
    return rows

def hit(row,body):
    content=normalize(body)
    return all(normalize(a) in content for a in row['anchors'])

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def check():
    from app import local_chunks
    from collections import Counter
    data=cases()
    assert len(set(r['question'] for r in data))==len(data)==100
    assert set(Counter(r['group'] for r in data).values())=={10}
    old=[c['question'] for c in load_obs_cases()]
    overlaps=[]
    problems=[]
    for r in data:
        if not any(c.title=='对象存储服务 OBS '+r['doc'] and c.section==f"第 {r['page']} 页" and hit(r,c.text) for c in local_chunks):
            problems.append(r['id'])
            print('missing',r['id'],r['anchors'])
        overlaps.append(max((SequenceMatcher(None,normalize(r['question']),normalize(x)).ratio(),r['id'],x) for x in old))
    print(max(overlaps))
    assert not problems
    assert max(overlaps)[0]<0.7
    files=[HERE/'questions.txt',HERE/'audit.py',ROOT/'vector_search.py',ROOT/'evaluation/run.py',*sorted((ROOT/'evaluation').glob('*.tsv'))]
    record=dict(hashes={str(p.relative_to(ROOT).as_posix()):sha(p) for p in files},max_old_similarity=max(overlaps),count=len(data))
    with (HERE/'frozen.json').open('x',encoding='utf8') as f:json.dump(record,f,ensure_ascii=False,indent=2)
if __name__=='__main__':check()
