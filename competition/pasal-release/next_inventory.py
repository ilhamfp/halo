"""Freeze a train-only source queue and a disjoint formatting-control rehearsal."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
from curriculum import HASHES
from data_common import encoded,freeze
from data_common import rows,h


def make(source,data):
    for name in ('legal-train','legal-provenance'):
        if hashlib.sha256((source/(name+'.jsonl')).read_bytes()).hexdigest()!=HASHES[name]:
            raise ValueError('Unexpected training archive')
    refs=rows(source/'legal-provenance.jsonl');samples=rows(source/'legal-train.jsonl')
    documents={r['document']:r['case_family'] for r in refs}
    used=set()
    for row in rows(data/'train/train.jsonl'):
        try:q=json.loads(row['messages'][1]['content'])
        except ValueError:continue
        if isinstance(q,dict) and 'document' in q:used.add(documents[q['document']])
    by_family=defaultdict(lambda:defaultdict(list));surviving=Counter();all_labels=Counter()
    for ref,sample in zip(refs,samples,strict=True):
        q=json.loads(sample['messages'][1]['content']);assert q['document']==ref['document']
        court,docket=q['document'].split(':',1);target=json.loads(sample['messages'][-1]['content'])
        label=target['label'];arity=len(target['evidence']);family=ref['case_family']
        all_labels[label+'/'+str(arity)]+=1
        if family in used or (court=='MK' and '/PUU-' not in docket.upper()) or any(k in docket.upper() for k in ('PID','MIL','/JN')):continue
        by_family[court,family][label].append((ref,sample,arity))
        surviving[court+'/'+label+'/'+str(arity)]+=1
    groups=defaultdict(list)
    for (court,family),labels in by_family.items():
        if set(labels)=={'dibantah','didukung','tidak_cukup'}:groups[court].append(family)
    sources=[];arms=defaultdict(list);occupied=set();pdfs=set()
    for court in ('MA','MK'):
        def order(family):
            multi=any(r[2]>=2 for r in by_family[court,family]['didukung'])
            return (not multi,h('train-next-1|'+family))
        pool=sorted(groups[court],key=order)
        if len(pool)<32:raise ValueError('Too few disjoint donors')
        for offset,arm in [(0,'reasoning'),(16,'format')]:
            for i,family in enumerate(pool[offset:offset+16]):
                if family in occupied:raise ValueError('Duplicate source family')
                occupied.add(family)
                family_pdfs=set()
                for label in ['didukung','dibantah']+(['tidak_cukup'] if i%4==0 else []):
                    ref,sample,arity=min(by_family[court,family][label],key=lambda r:(-r[2],h('next-row|'+r[0]['id'])))
                    family_pdfs.add(ref['pdf_sha256'])
                    sources.append(dict(arm=arm,family=family,court=court,document=ref['document'],id=ref['id'],
                                        source_url=ref['source_url'],pdf_sha256=ref['pdf_sha256'],passages=ref['passages'],label=label,arity=arity))
                    new=[dict(x) for x in sample['messages']]
                    target=json.loads(new[-1]['content'])
                    if arm=='format':
                        # Supply the answer to make this a serialization exercise; retain the donor as context.
                        supplied={'putusan_label':target['label'],'nomor_petikan':target['evidence']}
                        new[1]['content']+='\nJawaban substantif sudah diberikan. Salin hasil berikut ke skema JSON yang diminta tanpa pagar kode. '+json.dumps(supplied,ensure_ascii=False)
                    new[-1]['content']=json.dumps(target,ensure_ascii=False,separators=(',',':'))
                    arms[arm].append({'messages':new})
                if family_pdfs & pdfs:raise ValueError('A document is shared between families')
                pdfs.update(family_pdfs)
    if occupied&used:raise ValueError('Pilot overlap')
    dest=data/'next-train'
    files={}
    for k,v in [('provenance',sources),*arms.items()]:
        path=dest/(k+'.jsonl');freeze(path,encoded(v));files[k]=hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(source_file_sha256={k:HASHES[k] for k in ('legal-train','legal-provenance')},source_rows=len(refs),source_families=len(set(documents.values())),
                original_label_arity=dict(all_labels),prior_pilot_families_excluded=len(used),scoped_remaining_label_arity=dict(surviving),
                all_three_labels_by_court={k:len(v) for k,v in groups.items()},reserved_families_per_arm=32,
                distinct_pdfs=len(pdfs),rows_per_arm={k:len(v) for k,v in arms.items()},file_sha256=files)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('data',type=Path);a=p.parse_args()
    print(json.dumps(make(a.source,a.data),indent=2))
