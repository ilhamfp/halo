"""Describe pair outcomes conditional on both checkpoints producing a final answer."""
from collections import Counter,defaultdict
import json
from pathlib import Path


def rows(path):
    return [json.loads(l) for l in path.read_bytes().splitlines()]


def compare(data,scores):
    legal=rows(data/'evaluation/legal.jsonl')
    pairs=defaultdict(dict)
    for r in legal:
        if r['variant'] in ('full','missing'):
            pairs[r['court']+'/'+r['family']][r['variant']]=r['id']
    modes=['base','tuned']
    pred={m:{(r['id'],r['seed']):r['finish_reason'] for r in rows(data/'outputs'/(m+'.jsonl'))} for m in modes}
    result=Counter()
    for family,cells in pairs.items():
        if cells.keys()!={'full','missing'}:raise ValueError('Missing view')
        for i,seed in enumerate([42,43,44]):
            reasons={m:[pred[m][uid,seed] for uid in cells.values()] for m in modes}
            passed={m:scores[m]['strict']['pair_by_judgment'][family][i] for m in modes}
            joint=all(s=='stop' for end in reasons.values() for s in end)
            result['total_pairs']+=1
            if joint:
                result['both_finished']+=1
                for m in modes:result[m+'_successful_when_both_finished']+=passed[m]
            if passed['tuned'] and not passed['base']:
                result['gained_pairs']+=1
                if 'length' in reasons['base']:result['gains_with_base_truncation']+=1
            if passed['base'] and not passed['tuned']:result['lost_pairs']+=1
    return dict(result)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path);p.add_argument('scores',type=Path)
    a=p.parse_args()
    print(json.dumps(compare(a.data,json.loads(a.scores.read_bytes())),indent=2))
