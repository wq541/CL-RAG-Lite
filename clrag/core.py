import hashlib
import json
import os
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'sw'
CFG = json.loads((ROOT/'design/cl_rag.json').read_text(encoding='utf8'))
TRIAL = os.getenv('CLRAG_TRIAL') == '1'
if TRIAL:
    CFG['trial_questions'] = {'train':48, 'dev':12}
    CFG['splits'] = {k:CFG['splits'][k] for k in CFG['trial_questions']}
    for role in ('encoder','reranker','verifier'):
        CFG['train'][role]['epochs'] = 1
OUT = Path(os.getenv('CLRAG_RUN', ROOT/'runs'/'main')).resolve()
ABSTAIN = CFG['verify']['abstain']
RET = CFG['retrieval']


def rows(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return [json.loads(s) for s in f if s.strip()]


def write(path, data, single=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.partial')
    with tmp.open('w', encoding='utf8') as f:
        for x in [data] if single else data:
            print(json.dumps(x, ensure_ascii=False, allow_nan=False, indent=2 if single else None), file=f)
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def cached(path, inputs, func, version):
    """Resume expensive generation by content hash, including model and prompt settings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    if path.exists():
        with path.open('rb+') as f:
            for line in iter(f.readline, b''):
                if not line.endswith(b'\n'):
                    f.truncate(f.tell()-len(line))
                    break
                r = json.loads(line)
                cache[r['key']] = r['result']
    with path.open('a',encoding='utf8') as f:
        for i,x in enumerate(inputs):
            key = digest([version,x])
            if key not in cache:
                cache[key] = func(x)
                print(json.dumps(dict(key=key, result=cache[key]),ensure_ascii=False),file=f,flush=True)
            if i%100==0:
                print(path.name,i,flush=True)
            yield cache[key]


def documents(split):
    docs = rows(DATA/f'{split}_docs.jsonl')
    if TRIAL:
        keep = {r['doc_id'] for q in questions(split) for r in q['references']}
        return [d for d in docs if d['doc_id'] in keep]
    return docs


def questions(split):
    items = rows(DATA/f'{split}_qa.jsonl')
    if TRIAL:
        return items[:CFG['trial_questions'][split]]
    return items


def queries(split):
    return [{'qid':q['qid'],'q':q['question_sw']} for q in questions(split)]


def norm(s):
    return ' '.join(''.join(' ' if unicodedata.category(c).startswith('P') else c
                            for c in unicodedata.normalize('NFC',s).casefold()).split())


def abstains(a):
    return not norm(a) or norm(a)==norm(ABSTAIN)


def unique(hits,k):
    found = {}
    for h in sorted(hits,key=lambda d:(-d['score'],d['id'])):
        found.setdefault(h['parent'],h)
        if len(found)==k:
            break
    return list(found.values())


def filtered(hits,t):
    return [h for h in hits if t is None or h['relevance']>=t]


def decide(probs,ts,tc,revised=False,extra=True,prior=0.):
    ent = max((p[0] for p in probs),default=0.)
    con = max((p[2] for p in probs),default=0.)
    if prior>=tc or (ent>=ts and con>=tc):
        return 'abstain'
    if ent>=ts:
        return 'accept'
    if revised:
        return 'abstain'
    if con>=tc:
        return 'rewrite'
    return 'expand' if extra else 'abstain'


def action(first,ts,tc):
    return decide(first['probs'],ts,tc,extra=bool(first['extra']))


def finalize(first,retries,ts,tc):
    act = action(first,ts,tc)
    final = first
    if act in ('expand','rewrite'):
        final = retries[act]
        ok = decide(final['probs'],ts,tc,True,False,final.get('prior',0))=='accept'
    else:
        ok = act=='accept'
    cited = None
    if ok:
        j = max(range(len(final['probs'])),key=lambda i:final['probs'][i][0])
        cited = final['docs'][j]['parent']
    return dict(qid=first['qid'], q=first['q'], initial=first['answer'], action=act,
                answer=final['answer'] if ok else ABSTAIN, cited_parent=cited,
                docs=final['docs'], initial_docs=first['docs'], probs=final['probs'],
                initial_probs=first['probs'], prior=final.get('prior',0),
                candidate_answer=final['answer'], calls=first['calls']+(final['calls'] if final is not first else 0),
                generation_ms=first['generation_ms']+(final['generation_ms'] if final is not first else 0))


def model_path(role):
    name = CFG['models'][role]
    if os.getenv('CLRAG_'+role.upper()):
        return os.environ['CLRAG_'+role.upper()]
    for base in ('/models/HuggingFace','/model/HuggingFace','/models','/model'):
        p = Path(base)/name
        if (p/'config.json').exists() and any(p.glob('*.safetensors')):
            return str(p)
    return name

