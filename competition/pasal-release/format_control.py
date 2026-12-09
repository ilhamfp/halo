"""Match a supplied-answer serialization control to a disjoint legal practice arm."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from data_common import encoded,freeze
from data_common import h,rows
from native_eval import render,tokenizer,sha


def build(source,data,entry):
    root=data/'next-train';manifest=rows(root/'provenance.jsonl');reason=rows(root/'reasoning.jsonl')
    donors=[r for r in manifest if r['arm']=='format']
    reference=[r for r in manifest if r['arm']=='reasoning']
    allowed={r['id'] for r in donors};text=defaultdict(set)
    courts={r['family']:r['court'] for r in donors}
    provenance=[]
    for p,s in zip(rows(source/'legal-provenance.jsonl'),rows(source/'legal-train.jsonl'),strict=True):
        if p['id'] in allowed:
            q=json.loads(s['messages'][1]['content'])
            text[p['case_family']].update(x['text'] for x in q['passages'])
    names=['gemma','mistral','gpt-oss','meta']
    toks=[tokenizer(k,data/'assets'/k,entry) for k in names]
    output=[];counts=[];gaps=np.zeros(4,dtype=int);ref_tot=np.zeros(4,dtype=int)
    for donor,ref,sample in zip(donors,reference,reason,strict=True):
        if (ref['court'],ref['label'])!=(donor['court'],donor['label']) or donor['family']==ref['family']:
            raise ValueError('Mismatched design cell')
        target=sample['messages'][-1];gold=json.loads(target['content'])
        donor_ids=[donor['family']]+sorted((k for k,c in courts.items() if c==donor['court'] and k!=donor['family']),key=lambda k:h(donor['id']+k))
        words=[];boundaries=[]
        for k in donor_ids:
            if len(words)>1500:break
            start=len(words)
            for span in sorted(text[k],key=h):words.extend(span.split())
            boundaries.append((start,k))

        wanted=np.array([len(render(t,sample['messages'][:-1])) for t in toks])
        system={'role':'system','content':'Ubah nilai yang sudah diberikan ke objek JSON dengan dua kunci, label dan evidence. Keluarkan objek JSON saja.'}
        def assemble(n):
            # The explicit target contains no factual claim about this independent donor's buffer text.
            obj={'label_yang_disalin':gold['label'],'nomor_yang_disalin':gold['evidence'],'teks_contoh_untuk_format_saja':' '.join(words[:n])}
            msgs=[system,{'role':'user','content':json.dumps(obj,ensure_ascii=False)},target]
            return msgs,np.array([len(render(t,msgs[:-1])) for t in toks])
        lo,hi=0,len(words)
        while lo<hi:
            mid=(lo+hi)//2;_,n=assemble(mid)
            if np.mean((n-wanted)/wanted)<0:lo=mid+1
            else:hi=mid
        opts=[]
        for size in range(max(0,lo-5),min(len(words),lo+5)+1):
            msgs,n=assemble(size)
            # Match each pair while avoiding a cumulative length imbalance across donor courts.
            cost=np.mean(((n-wanted)/wanted)**2)+np.mean(((gaps+n-wanted)/(ref_tot+wanted))**2)
            opts.append((cost,size,msgs,n))
        _,size,msgs,n=min(opts,key=lambda x:(x[0],x[1]))
        provenance.append(dict(donor_id=donor['id'],families=[k for start,k in boundaries if start<size],words=size))
        output.append({'messages':msgs});gaps+=n-wanted;ref_tot+=wanted
        counts.append((n-wanted).tolist())
    dest=root/'format-matched-v2.jsonl';freeze(dest,encoded(output))
    freeze(root/'format-buffer-sources.jsonl',encoded(provenance))
    report=dict(rows=len(output),candidate_stage='training-only serialization control candidate',file_sha256=sha(dest),
                fixed_legal_arm_sha256=sha(root/'reasoning.jsonl'),identical_target_bytes=all(a['messages'][-1]==b['messages'][-1] for a,b in zip(output,reason)),
                token_counts={key:dict(legal_prompt_tokens=int(ref_tot[i]),format_prompt_tokens=int(ref_tot[i]+gaps[i]),relative_difference=float(gaps[i]/ref_tot[i])) for i,key in enumerate(names)})
    freeze(root/'format-matching-v2.json',encoded([report]));print(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','data','entry'):p.add_argument(k,type=Path)
    a=p.parse_args();build(a.source,a.data,a.entry)
