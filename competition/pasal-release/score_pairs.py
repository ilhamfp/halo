"""Strictly score every registered packet, seed and complete claim pair."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse,hashlib,json,sys

def rows(path):
    return [json.loads(s) for s in path.read_bytes().splitlines()]
def key(seq):
    result={r['id']:r for r in seq}
    assert len(seq)==len(result)
    return result
def grade_row(row,gold,ids):
    if row is None or row['finish_reason']!='stop':return ('missing_or_truncated',False,False)
    try:
        def unique(kvs):
            d=dict(kvs)
            if len(d)!=len(kvs):raise ValueError('duplicate key')
            return d
        p=json.loads(row['raw_text'],object_pairs_hook=unique)
        if not isinstance(p,dict) or set(p)!={'label','evidence'}:raise ValueError('schema')
        label=p['label'];ev=p['evidence']
        if label not in ('didukung','dibantah','tidak_cukup') or not isinstance(ev,list) or any(type(s)!=str or s not in ids for s in ev) or len(set(ev))!=len(ev):raise ValueError('schema')
        if (label=='tidak_cukup')!= (len(ev)==0):raise ValueError('schema')
    except (TypeError,ValueError):
        return ('invalid',False,False)
    correct=label==gold['label']
    grounded=correct and any(set(ev)==set(s) for s in [gold['evidence'],*gold.get('alternatives',[])])
    return ('valid',correct,grounded)
def score(predictions,pack,groups,seeds):
    prompts=key(rows(pack)); rr=rows(predictions);lookup={(r['id'],r['seed']):r for r in rr}
    assert len(lookup)==len(rr)
    references={};details=[]
    for name,root in groups:
        ins=key(rows(root/'inputs.jsonl'));g=key(rows(root/'gold.jsonl'));assert ins.keys()==g.keys()
        for uid,x in ins.items():
            assert uid not in references
            references[uid]=(name,g[uid],{p['id'] for p in x['passages']})
    assert references.keys()<=prompts.keys()
    assert set(lookup)<={(uid,s) for uid in prompts for s in seeds}
    grouped=defaultdict(list)
    for uid,(name,g,ids) in references.items():
        for seed in seeds:
            r=lookup.get((uid,seed))
            if r:assert r['prompt_sha256']==prompts[uid]['input_ids_sha256']
            status,label,ok=grade_row(r,g,ids)
            grouped[(name,seed)].append((g['pair'],status,label,ok))
            details.append(dict(id=uid,cohort=name,seed=seed,pair=g['pair'],status=status,label=label,grounded=ok))
    stats=[]
    for (n,s),group in sorted(grouped.items()):
        pairs=defaultdict(list)
        for fam,_,_,ok in group:pairs[fam].append(ok)
        assert all(len(k)==2 for k in pairs.values())
        stats.append(dict(cohort=n,seed=s,packets=len(group),label=sum(x[2] for x in group),grounded=sum(x[3] for x in group),pairs=len(pairs),complete=sum(all(k) for k in pairs.values()),status=dict(Counter(x[1] for x in group))))
    return dict(metrics=stats,details=details)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('predictions',type=Path);p.add_argument('pack',type=Path);p.add_argument('output',type=Path);p.add_argument('--group',nargs=2,action='append',required=True);p.add_argument('--seeds',nargs='+',type=int,required=True)
    a=p.parse_args();result=score(a.predictions,a.pack,[(n,Path(q)) for n,q in a.group],a.seeds)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['metrics']))
