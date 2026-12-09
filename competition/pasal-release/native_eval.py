"""Freeze family-native prompt IDs and generate answer-blind predictions from an explicit manifest."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import time

HERE=Path(__file__).resolve().parent
TEMPLATES={'gpt-oss':'jinja-templates/gpt-oss/gpt-oss-multiturn.jinja',
           'meta':'jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja'}

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]
def token_sha(ids):
    return hashlib.sha256((json.dumps(ids,separators=(',',':'))+'\n').encode()).hexdigest()
def tokenizer(family,root,entry):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True)
    if family in TEMPLATES:tok.chat_template=(entry/TEMPLATES[family]).read_text()
    return tok
def render(tok,messages):
    if not messages or any(set(m)!={'role','content'} or m['role'] not in ('user','system') or not isinstance(m['content'],str) for m in messages) or messages[-1]['role']!='user':
        raise ValueError('Expected answer-blind text messages')
    return tok.apply_chat_template(messages,add_generation_prompt=True,tokenize=True,return_dict=False,enable_thinking=False)
def check_adapter(path,expected):
    if (path is None)!=(expected is None):raise ValueError('Adapter mode mismatch')
    if path is None:return
    for name in ('adapter_config.json','adapter_model.safetensors'):
        if not expected.get(name) or sha(path/name)!=expected[name]:raise ValueError('Wrong adapter digest: '+name)
def user_answer(family,body,stop):
    # GPT's registered no-reasoning template prefills its final channel. Gemma and Mistral likewise begin in the answer.
    if family=='gpt-oss' and stop!='<|return|>':return None
    if family=='meta':
        if stop!='<|eot|>':return None
        match=re.fullmatch(r'(?: to=self<\|message\|>(?:(?!<\|).)*<\|eom\|><\|start\|>assistant)? to=user<\|message\|>((?:(?!<\|).)*)',body,flags=re.S)
        return match[1] if match else None
    if family not in ('gemma','mistral','gpt-oss'):raise ValueError('Unknown model')
    # A second turn or any control sequence in the visible response is a malformed generation.
    if any(tag in body for tag in ('<|','<turn|>','[INST]','[/INST]','</s>')):return None
    return body

def decoding_for(family):
    stops,pad={'gemma':([1,106,50],0),'mistral':([2],11),'gpt-oss':([200002,199999,200012],199999),'meta':([200001,200008],200018)}[family]
    return dict(do_sample=True,temperature=.2,top_p=.95,top_k=64,max_new_tokens=512,eos_token_id=stops,pad_token_id=pad)

def extract(family,tok,gen):
    stops=decoding_for(family)['eos_token_id']
    done=bool(gen and gen[-1] in stops)
    decode=lambda ii:tok.decode(ii,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    raw=decode(gen)
    visible=user_answer(family,decode(gen[:-1]),decode(gen[-1:])) if done else None
    reason='length' if not done else ('invalid_channel' if visible is None else 'stop')
    return raw,raw if visible is None else visible,reason

def authorized(m):
    if m['family'] not in ('gemma','mistral','gpt-oss','meta'):raise ValueError('Unknown family')
    pins=json.loads((HERE/'model-pins.json').read_bytes());candidates=json.loads((HERE/'checkpoints.json').read_bytes())
    family=m['family'];mode=m['mode'];expected=None
    if mode=='pilot':expected=candidates[family]['adapter']
    elif mode=='v2' and family=='gemma':expected=candidates['v2']['adapter']
    elif mode!='base':raise ValueError('Unauthorized mode')
    if m['base_revision']!=pins[family]['revision'] or expected!=m['adapter'] or m['decoding']!=decoding_for(family):
        raise ValueError('Unregistered base, adapter or sampling settings')

def freeze_pack(family,inputs,assets,entry,out):
    tok=tokenizer(family,assets,entry)
    records=read_rows(inputs)
    if not records or len(records)!=len({r['id'] for r in records}) or any(set(r)!={'id','messages'} for r in records):
        raise ValueError('Unexpected message pack')
    with out.open('x') as f:
        for r in records:
            f.write(json.dumps({**r,'input_ids_sha256':token_sha(render(tok,r['messages']))},ensure_ascii=False)+'\n')
    print(json.dumps(dict(family=family,prompts=len(records),sha256=sha(out),template_sha256=hashlib.sha256(tok.chat_template.encode()).hexdigest())))

def generate(a):
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel,get_peft_model_state_dict
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM,AutoModelForImageTextToText,Mxfp4Config,set_seed
    if torch.cuda.device_count()!=1:raise ValueError('One visible GPU required')
    m=json.loads(a.manifest.read_bytes())
    family=m['family'];pin=json.loads((HERE/'model-pins.json').read_bytes())[family]
    if sha(a.manifest)!=a.manifest_sha256 or m['base_revision']!=pin['revision'] or sha(a.inputs)!=m['prompt_pack_sha256']:raise ValueError('Manifest, base or prompt digest mismatch')
    authorized(m)
    seeds=m['seeds']
    if not seeds or not all(type(x)==int for x in seeds) or len(set(seeds))!=len(seeds):raise ValueError('Invalid seed set')
    check_adapter(a.adapter,m['adapter'])
    root=Path(snapshot_download(pin['repo'],revision=pin['revision'],token=False,allow_patterns=[*pin['weights'],'*.json','*.model','*.jinja','*.txt','*.tiktoken'],ignore_patterns=['original/*','onnx/*','metal/*']))
    if root.name!=pin['revision'] or any(sha(root/n)!=v for n,v in pin['weights'].items()):raise ValueError('Wrong base weights')
    tok=tokenizer(family,root,a.entry)
    if hashlib.sha256(tok.chat_template.encode()).hexdigest()!=m['template_sha256']:raise ValueError('Wrong native template')
    cls=AutoModelForCausalLM if family=='gpt-oss' else AutoModelForImageTextToText
    opts={'quantization_config':Mxfp4Config(dequantize=True)} if family=='gpt-oss' else {}
    base=cls.from_pretrained(root,device_map={'':0},dtype=torch.bfloat16,attn_implementation='eager',**opts)
    model=PeftModel.from_pretrained(base,a.adapter,autocast_adapter_dtype=False) if a.adapter else base
    if a.adapter:
        with safe_open(str(a.adapter/'adapter_model.safetensors'),framework='pt') as weights:
            tensors=get_peft_model_state_dict(model,save_embedding_layers=False)
            if set(tensors)!=set(weights.keys()) or any(not torch.equal(t.detach().cpu(),weights.get_tensor(k)) for k,t in tensors.items()):raise ValueError('Loaded adapter tensors differ from checkpoint')
    model.eval()
    stops=base.generation_config.eos_token_id
    stops=[stops] if isinstance(stops,int) else list(stops)
    decoding=dict(do_sample=True,temperature=.2,top_p=.95,top_k=64,max_new_tokens=512,eos_token_id=stops,pad_token_id=base.generation_config.pad_token_id)
    if decoding!=m['decoding']:raise ValueError('Runtime decoding differs from registration')
    records=read_rows(a.inputs)
    if not records or len({r['id'] for r in records})!=len(records):raise ValueError('Empty or duplicate prompt')
    selection=getattr(a,'selection',None)
    if selection:
        if sha(selection)!=a.selection_sha256:raise ValueError('Wrong selection digest')
        spec=json.loads(selection.read_bytes())
        if spec['manifest_sha256']!=sha(a.manifest):raise ValueError('Selection not bound to mode')
        selected=set(spec['ids'])
        if not selected or len(selected)!=len(spec['ids']):raise ValueError('Empty or duplicate selection')
        records=[r for r in records if r['id'] in selected]
        if [r['id'] for r in records]!=spec['ids']:raise ValueError('Unknown or reordered selection')
    a.output.mkdir(parents=True,exist_ok=False)
    runtime=dict(manifest_sha256=sha(a.manifest),family=family,mode=m['mode'],base_revision=pin['revision'],adapter=m['adapter'],gpu=torch.cuda.get_device_name(),decoding=decoding,
                 versions={k:importlib.metadata.version(k) for k in ('torch','peft','transformers')})
    if selection:runtime['selection_sha256']=sha(selection)
    (a.output/'runtime.json').write_text(json.dumps(runtime,indent=2)+'\n')
    with torch.inference_mode(),(a.output/'predictions.jsonl').open('x',buffering=1) as f:
        for r in records:
            if set(r)!={'id','input_ids_sha256','messages'}:raise ValueError('Invalid worker fields')
            ids=render(tok,r['messages'])
            if token_sha(ids)!=r['input_ids_sha256']:raise ValueError('Native input mismatch')
            t=torch.tensor([ids],device='cuda')
            for seed in seeds:
                set_seed(seed);start=time.monotonic()
                gen=model.generate(input_ids=t,attention_mask=torch.ones_like(t),**decoding)[0,len(ids):].cpu().tolist()
                raw,visible,reason=extract(family,tok,gen)
                row=dict(id=r['id'],seed=seed,prompt_sha256=token_sha(ids),prompt_tokens=len(ids),output_ids=gen,raw_native=raw,
                         raw_text=visible,finish_reason=reason,elapsed_seconds=time.monotonic()-start)
                f.write(json.dumps(row,ensure_ascii=False)+'\n')
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);sub=cli.add_subparsers(dest='action',required=True)
    p=sub.add_parser('pack');p.add_argument('family',choices=['gemma','gpt-oss','mistral','meta'])
    for k in ('inputs','assets','entry','out'):p.add_argument(k,type=Path)
    p=sub.add_parser('generate')
    for k in ('manifest','inputs','entry','output'):p.add_argument(k,type=Path)
    p.add_argument('--manifest-sha256',required=True);p.add_argument('--adapter',type=Path)
    p.add_argument('--selection',type=Path);p.add_argument('--selection-sha256')
    args=cli.parse_args()
    if args.action=='pack':freeze_pack(args.family,args.inputs,args.assets,args.entry,args.out)
    else:generate(args)
