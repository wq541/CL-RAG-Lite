from collections import Counter
import random
import statistics as stats
import numpy as np
from .core import CFG, OUT, questions, norm, abstains, rows, write, digest, filtered


def retrieval(ranked,split,t=None):
    gold = {q['qid']:{r['doc_id'] for r in q['references']} for q in questions(split)}
    totals = []
    for row in ranked:
        ids = [d['parent'] for d in filtered(row['hits'],t)][:10]
        g = gold[row['qid']]
        rr = next((1/i for i,p in enumerate(ids,1) if p in g),0.)
        totals.append([len(set(ids[:k])&g)/len(g) for k in (3,10)]+[rr,len(set(ids[:3])-g)])
    return dict(zip(['R@3','R@10','MRR@10','noise@3'],map(float,np.mean(totals,axis=0))))


def fit_rank_gate():
    rank = rows(OUT/'dev/E.rank.jsonl')
    base = retrieval(rank,'dev')['R@3']
    choices = [(t,retrieval(rank,'dev',t)) for t in CFG['rerank']['threshold_grid']]
    feasible = [(t,m) for t,m in choices if m['R@3']>=base-.01]
    t,m = min(feasible,key=lambda x:(x[1]['noise@3'],-x[1]['R@3'],x[0] or 0))
    write(OUT/'rank_gate.json',dict(threshold=t,grid=choices),True)


def match(a,b):
    def words(s):
        return norm(s).split()
    x,y = words(a),words(b)
    overlap = sum((Counter(x)&Counter(y)).values())
    return float(x==y and bool(x)),2*overlap/max(len(x)+len(y),1)


def score(predictions,gold):
    if len(predictions)!=len(gold) or {p['qid'] for p in predictions}!=set(gold):
        raise ValueError('Missing or duplicated predictions')
    detail = {}
    for r in predictions:
        done = not abstains(r['answer'])
        pairs = [match(r['answer'],a) for a in gold[r['qid']]] if done else [(0.,0.)]
        detail[r['qid']] = dict(EM=max(p[0] for p in pairs),F1=max(p[1] for p in pairs),
                               coverage=float(done),calls=r['calls'],generation_ms=r['generation_ms'])
    return {k:stats.mean(d[k] for d in detail.values()) for k in next(iter(detail.values()))},detail


def refs(split):
    return {q['qid']:[r['answer_sw'] for r in q['references']] for q in questions(split)}


def paired(a,b):
    diff = np.array([a[k]['EM']-b[k]['EM'] for k in sorted(a)])
    rng = np.random.default_rng(CFG['seed'])
    samples = rng.choice(diff,(CFG['evaluation']['bootstrap'],len(diff))).mean(axis=1)
    return dict(delta_EM=float(diff.mean()),ci95=np.quantile(samples,[.025,.975]).tolist(),
                wrong_to_match=int((diff>0).sum()),match_to_wrong=int((diff<0).sum()))


def plot(report,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = list(report)
    fig,axs=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    for ax,keys in zip(axs,[('EM','F1','coverage'),('R@3','R@10','MRR@10')]):
        groups = [n for n in names if keys[0] in report[n]]
        for j,(k,color) in enumerate(zip(keys,['#193d59','#098679','#c47b2f'])):
            ax.bar(np.arange(len(groups))+(j-1)*.25,[report[n][k] for n in groups],
                   width=.24,label=k,color=color)
        ax.set_xticks(range(len(groups)),groups)
        ax.set_ylim(0,1.2)
        ax.legend(ncol=3,fontsize=8,loc='upper center')
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(path,dpi=160)
    plt.close(fig)


def evaluate(split,groups):
    folder = OUT/split
    report,details,blind,key = {},{},{},{}
    gold = refs(split)
    for g in groups:
        preds = rows(folder/(g+'.answers.jsonl'))
        report[g],details[g]=score(preds,gold)
        if g not in ('A','F'):
            from .core import read
            t=read(OUT/'rank_gate.json')['threshold'] if g=='E' else None
            report[g].update(retrieval(rows(folder/(g+'.rank.jsonl')),split,t))
        for x in preds:
            if abstains(x['answer']):
                continue
            uid=digest([split,g,x['qid'],x['answer']])[:24]
            blind[uid]=dict(id=uid,question=x['q'],answer=x['answer'],evidence=[d['text'] for d in x['docs']],
                            fact=None,support=None)
            key[uid]=dict(group=g,qid=x['qid'])
    pairs={a+'-'+b:paired(details[a],details[b]) for b,a in zip(groups,groups[1:])}
    if 'F' in groups:
        report['F']['retrieval_note']='Initial ranking shared with E; final evidence can change.'
        from .core import read
        report['F']['gate_status']=read(OUT/'gate.json')['status']
    audit = folder/'adjudicated.jsonl'
    if audit.exists():
        votes = rows(audit)
        if len({v['id'] for v in votes})!=len(votes):
            raise ValueError('duplicate review ID')
        for r in votes:
            if r['id'] not in key or r['fact'] not in ('correct','wrong','uncertain'):
                raise ValueError('Unexpected review ID or fact label')
        for g in groups:
            subset=[v for v in votes if key[v['id']]['group']==g]
            if subset:
                report[g].update(reviewed=len(subset),hallucination=stats.mean(v['fact']=='wrong' for v in subset),
                                 correct_among_reviewed=stats.mean(v['fact']=='correct' for v in subset),
                                 uncertain=stats.mean(v['fact']=='uncertain' for v in subset))
                if len(subset)==sum(k['group']==g for k in key.values()):
                    report[g]['accuracy_all_questions']=sum(v['fact']=='correct' for v in subset)/len(gold)
                if g!='A':
                    if not all(v['support'] in ('supported','contradiction','insufficient') for v in subset):
                        raise ValueError('missing support label')
                    report[g]['unsupported']=stats.mean(v['support']!='supported' for v in subset)
    ballots=list(blind.values())
    random.Random(CFG['seed']).shuffle(ballots)
    write(folder/'blind.jsonl',ballots)
    write(folder/'review_key.json',key,True)
    write(folder/'metrics.json',dict(split=split,questions=len(gold),trial='trial_questions' in CFG,
                                    groups=report,paired=pairs),True)
    plot(report,folder/'metrics.png')
    print(report)

