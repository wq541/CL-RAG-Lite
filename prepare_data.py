"""Rebuild the six Swahili TyDi QA GoldP files in work/ for comparison."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json
import unicodedata
import pyarrow.parquet as pq
import pyarrow.compute as pc

BASE = Path(__file__).resolve().parent / 'data'
RAW = BASE / 'raw'
OUT = BASE.parent / 'work' / 'rebuilt'
OUT.mkdir(parents=True, exist_ok=True)
HASHES = {
    'goldp-train.parquet': '8139944554bcd89f6c4b167b93c9a63ec44a6d97b8caebe049061f78fcc0e786',
    'goldp-validation.parquet': '38760fbfc8fa4d0765026d56cfbb65a39231ad8cf5afef40f9c962a26bd3f94d',
}
for filename, digest in HASHES.items():
    if sha256((RAW / filename).read_bytes()).hexdigest() != digest:
        raise ValueError(filename)

def norm(s):
    return ' '.join(unicodedata.normalize('NFC', s).casefold().split())

def key(s):
    return sha256(norm(s).encode()).hexdigest()[:20]

def save(name, rows):
    with (OUT / (name + '.jsonl')).open('w', encoding='utf8', newline='\n') as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)

def load(part):
    t = pq.read_table(RAW / f'goldp-{part}.parquet')
    return t.filter(pc.starts_with(t['id'], 'swahili-')).to_pylist()

def inventory(rows):
    return {k: {norm(r[k]) for r in rows} for k in ('id','title','question','context')}

def overlaps(x, y):
    a, b = inventory(x), inventory(y)
    return {k: len(a[k] & b[k]) for k in a}

removed = []
def exclude(rows, holdout, reason):
    reserved = inventory(holdout)
    result = []
    for r in rows:
        hits = [k for k in reserved if norm(r[k]) in reserved[k]]
        if hits:
            removed.append(dict(id=r['id'], split=reason, shared=hits))
        else:
            result.append(r)
    return result

def export(name, rows, lang):
    docs, questions = {}, {}
    for r in rows:
        assert all(norm(r[k]) for k in ('context','question'))
        did = lang + '-' + key(r['context'])
        docs.setdefault(did, dict(doc_id=did, title=r['title'] or '', text=r['context'], lang=lang))
        qid = name + '-' + key(r['question'])
        q = questions.setdefault(qid, dict(qid=qid, question_sw=r['question'], references=[], source_ids=[]))
        q['source_ids'].append(r['id'])
        for ans in r['answers']['text']:
            assert norm(ans)
            if lang == 'sw':
                assert norm(ans) in norm(docs[did]['text'])
            ref = dict(doc_id=did, answer_sw=ans)
            if ref not in q['references']:
                q['references'].append(ref)
    save(name + '_docs', docs.values())
    save(name + '_qa', questions.values())
    return dict(rows=len(rows), questions=len(questions), passages=len(docs))

raw, test = load('train'), load('validation')
report = dict(raw_train=len(raw), raw_validation=len(test), raw_overlap=overlaps(raw,test))
for name, rows in [('train',raw), ('validation',test)]:
    spans = [(r['context'],p,a) for r in rows for p,a in zip(r['answers']['answer_start'],r['answers']['text'])]
    report[name+'_spans'] = dict(total=len(spans), offset_mismatch=sum(s[p:p+len(a)]!=a for s,p,a in spans),
                                  missing_text=sum(a not in s for s,p,a in spans))
eligible = exclude(raw,test,'test')
# Assign entire articles by a fixed hash. Drop residual overlaps only from training.
def is_dev(r):
    return int(key(r['title']),16) % 10 == 0
dev = [r for r in eligible if is_dev(r)]
train = exclude([r for r in eligible if not is_dev(r)],dev,'dev')
report['excluded'] = Counter(r['split'] for r in removed)
save('tydi_excluded',removed)
parts = {'train':train,'dev':dev,'test':test}
for name, rows in parts.items():
    report[name] = export(name,rows,'sw')
for x,y in [('train','dev'),('train','test'),('dev','test')]:
    shared = overlaps(parts[x],parts[y])
    assert not any(shared.values())
    report[x+'_'+y+'_overlap'] = shared

for part in parts:
    for kind in ('docs','qa'):
        filename = f"{part}_{kind}.jsonl"
        expected = (BASE / 'sw' / filename).read_bytes()
        if (OUT / filename).read_bytes() != expected:
            raise ValueError(f"{filename} differs from the archived split")
        print(filename, 'OK')
(OUT / 'audit.json').write_text(json.dumps(report, indent=2), encoding='utf8')
