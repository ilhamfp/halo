"""Build a fixed bounded contrast pilot from the released v2.0 Pasal conversations."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from data_common import encoded, freeze

REVISION = 'dbee5d1ee862e4b6e7e35612664a9a457034739a'
HASHES = {
    'legal-train':'67cfba200b70ba71317f35ae60eff55471bd2a44faf5039d3e24df213ab5221c',
    'legal-provenance':'7d1c8f38677761a53b2ff35d2f392dc39fbbc6d8a100cff24379e4d39687b7d0',
    'tool-train':'65c7558eed400a2cf5426e36437252851e4e9cb54d481ee0891c732dc3dc814c',
}
def sha(data):
    return hashlib.sha256(data).hexdigest()

def build(source, dest):
    data = {}
    for name, expected in HASHES.items():
        raw = (source/(name+'.jsonl')).read_bytes()
        if sha(raw) != expected:
            raise ValueError(f'{name} differs from public v2.0')
        data[name] = [json.loads(l) for l in raw.splitlines()]
    groups = defaultdict(lambda: defaultdict(list))
    parents = []
    for row, prov in zip(data['legal-train'],data['legal-provenance'],strict=True):
        sysmsg, user, assistant = row['messages']
        q, a = json.loads(user['content']), json.loads(assistant['content'])
        if q['document'] != prov['document']:
            raise ValueError('Training provenance mismatch')
        texts = {p['id']:p['text'] for p in q['passages']}
        # Provenance hashes refer to original PDF text; released passages carry docket-local redactions.
        if list(texts) != [p['id'] for p in prov['passages']]:
            raise ValueError('Released citation identifiers differ from original provenance')
        item = (prov,sysmsg,q,a,texts)
        groups[(prov['case_family'],q['claim'])][a['label']].append(item)
        parents.append((row,prov,a['label']))
    candidates = defaultdict(list)
    for (family,claim), variants in groups.items():
        for p,system,q,a,texts in variants['dibantah']:
            if len(a['evidence'])!=1:
                continue
            proof=texts[a['evidence'][0]]
            for rem,_,_,_,missing in variants['tidak_cukup']:
                if rem['pdf_sha256']!=p['pdf_sha256'] or proof in missing.values():
                    continue
                common=set(texts.values()) & set(missing.values())
                remaining=set(missing.values())
                for spare in remaining:
                    distance=abs(len(spare.split())-len(proof.split()))/len(proof.split())
                    if distance>0.05 or len(remaining-{spare})<2:
                        continue
                    # Both fillers already occur in the insufficient parent for this same claim.
                    # Prefer fillers also present in the original refutation.
                    fillers=sorted(remaining-{spare},key=lambda t:(t not in common,sha(t.encode())))[:2]
                    candidates[family].append((distance,p['id'],rem['id'],spare,proof,fillers,q,system,p))
    enhanced=[];ledger=[]
    for family,opts in sorted(candidates.items()):
        distance,full_id,empty_id,spare,proof,shared,q,system,p=min(opts,key=lambda x:(x[0],x[1],x[2],x[3]))
        rng=random.Random('pasal-repair-1|'+family)
        placement=[proof,*rng.sample(shared,2)]; rng.shuffle(placement)
        for tag,source_id in [('dibantah',full_id),('tidak_cukup',empty_id)]:
            passages=[{'id':str(i),'text':(spare if t==proof and tag=='tidak_cukup' else t)} for i,t in enumerate(placement,1)]
            answer={'label':tag,'evidence':([str(placement.index(proof)+1)] if tag=='dibantah' else [])}
            payload={**q,'passages':passages}
            row={'messages':[system,{'role':'user','content':json.dumps(payload,ensure_ascii=False)},
                            {'role':'assistant','content':json.dumps(answer,ensure_ascii=False,separators=(',',':'))}]}
            enhanced.append(row);ledger.append({'family':family,'court':p['document'].split(':',1)[0],'parent_id':source_id,
                'sha':p['pdf_sha256'],'label':tag,'relative_length_delta':round(distance,4),'row_sha256':sha(encoded([row]))})
    if len(enhanced)<32:
        raise ValueError(f'Only {len(enhanced)} repair rows')
    # Keep whole pairs. Fill the fixed pilot exposure with original legal and tool controls.
    rng=random.Random(42); pairs=list(range(0,len(enhanced),2));rng.shuffle(pairs)
    selected=[j for i in pairs[:64] for j in (i,i+1)]
    train=[enhanced[j] for j in selected]
    selected_ledger=[ledger[j] for j in selected]
    remaining_legal=256-len(train)-32
    already={sha(encoded([r])) for r in train}
    for i,label in enumerate(['didukung','dibantah','tidak_cukup']):
        examples=[r for r,_,a in parents if a==label and sha(encoded([r])) not in already]
        train.extend(rng.sample(examples,remaining_legal//3+int(i<remaining_legal%3)))
    train.extend(rng.sample(data['tool-train'],32));rng.shuffle(train)
    assert len(set(sha(encoded([r])) for r in train))==len(train), 'Duplicate pilot row'
    full=data['legal-train']+data['tool-train']+enhanced
    for name,rows in [('train',train),('full-curriculum',full),('repair-lineage',ledger),('pilot-repair-lineage',selected_ledger)]:
        freeze(dest/(name+'.jsonl'),encoded(rows))
    return {'training_revision':REVISION,'usable_repair_pairs':len(enhanced)//2,'public_curriculum_rows':len(full)-len(enhanced),
            'pilot_rows':len(train),'pilot_repair_pairs':len(selected)//2,'pilot_court_counts':dict(Counter(r['court'] for r in selected_ledger[::2])),
            'train_sha256':sha(encoded(train)),'full_curriculum_sha256':sha(encoded(full)), 'full_curriculum_rows':len(full),
            'all_repair_sha256':sha(encoded(ledger))}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path);parser.add_argument('dest',type=Path)
    args=parser.parse_args(); print(json.dumps(build(args.source,args.dest),indent=2))
