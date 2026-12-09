"""Run one single-GPU Halo SFT pilot from the competition checkout and witness changed adapter tensors."""
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import sys

import torch
from huggingface_hub import snapshot_download
from peft import get_peft_model_state_dict
from safetensors import safe_open
from transformers import TrainerCallback, trainer
import yaml

from masks import MARKERS, TEMPLATES, measure


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def signatures(model):
    adapter=get_peft_model_state_dict(model,save_embedding_layers=False)
    return {n:hashlib.sha256(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest() for n,t in adapter.items()}


def main(family,stage,checkout,out):
    pins=json.loads((stage/'model-pins.json').read_text())[family]
    mask=json.loads((stage/'mask.json').read_text())
    if digest(stage/'train.jsonl')!=mask['training_sha256']:
        raise ValueError('Training input differs from registered pilot')
    base=Path(snapshot_download(pins['repo'],revision=pins['revision'],token=False,
        allow_patterns=[*pins['weights'],'*.json','*.model','*.jinja','*.txt','*.tiktoken'],ignore_patterns=['original/*','onnx/*','metal/*'],max_workers=5))
    for n,expected in pins['weights'].items():
        if digest(base/n)!=expected:
            raise ValueError(f'Base weight fingerprint differs: {n}')
    runtime=measure(family,base,checkout,stage/'train.jsonl')
    if runtime!=mask:
        raise ValueError(f'Runtime native mask differs: {runtime}')
    gpu=torch.cuda.get_device_name()
    out.mkdir(exist_ok=True,parents=True)
    (out/'mask.json').write_text(json.dumps(runtime,indent=2)+'\n')
    targets={
        'gemma':r'model\.language_model\.layers\.\d+\.self_attn\.(?:q_proj|k_proj|v_proj|o_proj)',
        'gpt-oss':r'.*layers\.\d+\.self_attn\.(?:q_proj|k_proj|v_proj|o_proj)',
        'mistral':r'.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))',
        'meta':r'.*language_model\.layers\.\d+\.(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'}
    config=dict(model_name_or_path=pins['repo'],model_revision=pins['revision'],dataset=[str(stage/'train.jsonl')],
        conversation_field='messages',assistant_message_template=MARKERS[family],train_on_completions_only=True,
        attn_implementation='eager',use_liger_kernel=False,use_peft=True,lora_target_modules=targets[family],
        lora_r=16,lora_alpha=32,lora_dropout=0.0,num_train_epochs=1,per_device_train_batch_size=1,
        per_device_eval_batch_size=1,gradient_accumulation_steps=8,gradient_checkpointing=False,max_length=1024,packing=False,
        bf16=True,optim='adamw_torch',learning_rate=0.00002,lr_scheduler_type='constant',warmup_steps=0,
        seed=42,data_seed=42,eval_strategy='no',save_strategy='epoch',save_only_model=True,save_total_limit=1,
        logging_steps=1,dataloader_num_workers=0,output_dir=str(out/'checkpoints'),report_to='none')
    if family in TEMPLATES:
        config.update(chat_template=str(checkout/TEMPLATES[family]),force_chat_template=True)
    if family=='gemma':
        config['pad_token']='<pad>'
    if family=='gpt-oss':
        config.update(reset_sinks=False,train_sinks=False)
    (out/'recipe.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    class Witness(TrainerCallback):
        def on_train_begin(self,args,state,control,model,**kwargs):
            self.model=model
            self.initial=signatures(model)
            trainable=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
            if not trainable or any('lora_' not in n or 'vision' in n or 'visual' in n for n,p in trainable):
                raise ValueError('Unexpected trainable parameters')
            self.params=sum(p.numel() for n,p in trainable)
            self.losses=[];self.grads=[]
        def on_log(self,args,state,control,logs,**kwargs):
            if 'loss' in logs:
                if not math.isfinite(logs['loss']):
                    raise ValueError('Non-finite training loss')
                self.losses.append(dict(step=state.global_step,loss=logs['loss']))
        def on_pre_optimizer_step(self,args,state,control,model,**kwargs):
            gs=[p.grad.detach().float().norm() for p in model.parameters() if p.requires_grad and p.grad is not None]
            val=torch.linalg.vector_norm(torch.stack(gs)).item()
            if not math.isfinite(val) or val<=0:
                raise ValueError('Invalid adapter gradient')
            self.grads.append(val)
        def on_train_end(self,args,state,control,**kwargs):
            end=signatures(self.model);changed=sum(self.initial[n]!=v for n,v in end.items())
            if not changed or len(self.grads)!=state.global_step or state.global_step!=32 or len(self.losses)!=32:
                raise ValueError('Incomplete bounded fit')
            w=dict(family=family,base=pins,gpu=gpu,trainable_parameters=self.params,changed_tensors=changed,
                optimizer_steps=state.global_step,gradients=self.grads,losses=self.losses,final=end,train=runtime)
            (out/'witness.json').write_text(json.dumps(w,indent=2)+'\n')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    trainer.DEFAULT_CALLBACKS.append(Witness)
    script=checkout/'scripts/training/sft.py'
    sys.argv=[str(script),str(out/'recipe.yaml')];os.chdir(checkout)
    runpy.run_path(str(script),run_name='__main__')
    ckpt=out/'checkpoints/checkpoint-32/adapter_model.safetensors'
    w=json.loads((out/'witness.json').read_text())
    with safe_open(str(ckpt),framework='pt') as f:
        saved={n: hashlib.sha256(f.get_tensor(n).contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() for n in f.keys()}
    if saved!=w['final']:
        raise ValueError('Saved and in-memory adapter tensors differ')
    result={'family':family,'adapter_sha256':digest(ckpt),'optimizer_steps':32,'changed_tensors':w['changed_tensors'],
        'train_sha256':runtime['training_sha256'],'saved_tensors':len(saved),'base_revision':pins['revision'],
        'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'gpu':gpu}
    (out/'fit.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    main(sys.argv[1],*(Path(v).resolve() for v in sys.argv[2:]))
