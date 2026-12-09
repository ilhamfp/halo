"""Replay the registered exact verdict and minimal-citation rule, one judgment per pair."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
import re
import statistics

from grade_general import correct
from score_pairs import grade_row

FENCE = re.compile(r'\x60{3}(?:json)?[ \t]*\r?\n([^\x60]+?)\r?\n\x60{3}', re.DOTALL)


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def index(records, key):
    result = {key(row): row for row in records}
    if len(result) != len(records):
        raise ValueError("Duplicate record")
    return result


def alias_diagnostic(row):
    def unique(pairs):
        obj=dict(pairs)
        if len(obj)!=len(pairs):
            raise ValueError('duplicate key')
        return obj
    if row['finish_reason']=='stop':
        try:
            obj=json.loads(row['raw_text'],object_pairs_hook=unique)
        except ValueError:
            return row
        if isinstance(obj,dict) and obj.get('label')=='bantah':
            return dict(row,raw_text=json.dumps(dict(obj,label='dibantah')))
    return row


def score(data, records, seeds, unwrap=False, alias=False):
    legal = index(rows(data/'legal.jsonl'), lambda r: r['id'])
    controls = index(rows(data/'controls.jsonl'), lambda r: r['id'])
    prompts = index(rows(data/'pack.jsonl'), lambda r: r['id'])
    pred = index(records, lambda r: (r['id'], r['seed']))
    if (legal.keys() & controls.keys() or legal.keys() | controls.keys() != prompts.keys()
            or pred.keys() != {(key, seed) for key in prompts for seed in seeds}):
        raise ValueError("Incomplete prompt or prediction inventory")
    by_seed = {}
    cases = {}
    for seed in seeds:
        metrics = defaultdict(Counter)
        views = defaultdict(dict)
        tokens = []
        def mark(measure, passed):
            metrics[measure]['hits'] += int(passed)
            metrics[measure]['total'] += 1
        for uid, prompt in prompts.items():
            row = pred[uid, seed]
            if row['prompt_sha256'] != prompt['input_ids_sha256']:
                raise ValueError('Wrong tokenized prompt: '+uid)
            tokens.append(len(row['output_ids']) if 'output_ids' in row else row['output_tokens'])
            mark('length_limit', row['finish_reason'] == 'length')
            if uid in controls:
                mark(controls[uid]['cohort'], correct(controls[uid], row))
                continue
            gold = legal[uid]
            matched = FENCE.fullmatch(row['raw_text'].strip()) if unwrap and row['finish_reason']=='stop' else None
            if matched:
                row = dict(row, raw_text=matched[1])
            if alias:
                row=alias_diagnostic(row)
            status, verdict, grounded = grade_row(row, gold, {p['id'] for p in gold['passages']})
            variant = gold['variant']
            cells = views[gold['court'],gold['family']]
            if variant in cells:
                raise ValueError('Duplicate judgment view')
            cells[variant] = grounded
            mark(variant, grounded)
            mark('grounded', grounded)
            mark('verdict', verdict)
            mark('valid', status=='valid')
            if gold['label'] != 'tidak_cukup':
                mark('false_abstention', status=='valid' and json.loads(row['raw_text'])['label']=='tidak_cukup')
        for (court,family), cells in views.items():
            if set(cells) != {'full','support','irrelevant','missing'}:
                raise ValueError('Incomplete matched judgment '+family)
            passed = cells['full'] and cells['missing']
            mark('pair', passed)
            mark('pair_'+court, passed)
            mark('all_four', all(cells.values()))
            cases.setdefault(court+'/'+family, []).append(int(passed))
        by_seed[str(seed)] = {'measures':dict(metrics), 'median_output_tokens':statistics.median(tokens)}
    total = defaultdict(Counter)
    for entry in by_seed.values():
        for name, counts in entry['measures'].items():
            total[name].update(counts)
    return {'by_seed':by_seed, 'pooled':dict(total), 'pair_by_judgment':cases}


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    parser.add_argument('predictions',type=Path)
    parser.add_argument('--seeds',nargs='+',type=int,default=[42,43,44])
    args=parser.parse_args()
    if len(set(args.seeds))!=len(args.seeds):
        parser.error('duplicate seeds')
    outputs=rows(args.predictions)
    print(json.dumps({k:score(args.data,outputs,args.seeds,k=='single_fence')
                      for k in ('strict','single_fence')},indent=2))
