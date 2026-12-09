"""Verify each native assistant span with the competition checkout's own text renderer and collator."""
import argparse
import hashlib
import json
from pathlib import Path
from halo.data.chat_render import tokenize_training_conversation
from halo.data.collators.factory import select_data_collator
from halo.data.turn_markers import resolve_eos_token_ids
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

MARKERS = {'gemma':'<|turn>model\n','mistral':'[/INST]','gpt-oss':'<|start|>assistant<|channel|>final<|message|>','meta':'<|start|>assistant'}
TEMPLATES = {'gpt-oss':'jinja-templates/gpt-oss/gpt-oss-multiturn.jinja','meta':'jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja'}
CLOSERS = {'gemma':'<turn|>','mistral':'</s>','gpt-oss':'<|return|>','meta':'<|eot|>'}

def measure(family,assets,checkout,train):
    tok=AutoTokenizer.from_pretrained(assets,local_files_only=True)
    if family in TEMPLATES:
        tok.chat_template=(checkout/TEMPLATES[family]).read_text()
    if tok.pad_token_id is None:
        tok.pad_token=tok.unk_token or tok.eos_token
    cfg=AutoConfig.from_pretrained(assets,local_files_only=True)
    gen=GenerationConfig.from_pretrained(assets,local_files_only=True)
    eos=resolve_eos_token_ids(tok,cfg,gen)
    marker=MARKERS[family]
    collate=select_data_collator(tok,train_on_completions_only=True,assistant_message_template=marker,packing=False,
        per_device_train_batch_size=1,per_device_eval_batch_size=1,model_config=cfg,generation_config=gen)
    lengths=[];supervised=[];content_ids=hashlib.sha256()
    for n,line in enumerate(train.read_bytes().splitlines()):
        row=json.loads(line); msgs=row['messages']
        enc=tokenize_training_conversation(tok,msgs,row,eos,conversation_field='messages')
        out=collate([dict(enc)]); ids=out['input_ids'][0].tolist(); labels=out['labels'][0].tolist()
        positions=[i for i,y in enumerate(labels) if y!=-100]
        if not positions or positions!=list(range(positions[0],positions[-1]+1)) or not all(labels[i]==ids[i] for i in positions):
            raise ValueError(f'{family} row {n} invalid completion mask')
        decoded=tok.decode([ids[i] for i in positions],skip_special_tokens=False)
        expected=marker+(' to=user<|message|>' if family=='meta' else '')+msgs[-1]['content']+CLOSERS[family]
        if decoded!=expected:
            raise ValueError(f'{family} row {n}: expected {expected!r}, got {decoded!r}')
        content_ids.update(json.dumps(ids,separators=(',',':')).encode()+b'\n')
        lengths.append(len(ids));supervised.append(len(positions))
    return dict(family=family,rows=len(lengths),training_sha256=hashlib.sha256(train.read_bytes()).hexdigest(),
        input_tokens=sum(lengths),supervised_tokens=sum(supervised),longest=max(lengths),rendered_sha256=content_ids.hexdigest(),
        template_sha256=hashlib.sha256(tok.chat_template.encode()).hexdigest(),marker=marker)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('family',choices=MARKERS)
    for k in ('assets','checkout','train','out'):
        p.add_argument(k,type=Path)
    a=p.parse_args();result=measure(a.family,a.assets,a.checkout,a.train)
    a.out.write_text(json.dumps(result,indent=2)+'\n');print(result)
