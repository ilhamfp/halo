"""Run the competition's tagged Halo SFT entry point and capture a one-GPU optimizer witness."""
import hashlib,json,math,os,re,runpy,sys,time
from pathlib import Path
import torch
from peft import get_peft_model_state_dict
from transformers import AutoTokenizer,TrainerCallback,trainer
stage=Path('/tmp/pasal-legal')
def save(name,data):
    (stage/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def tensors(model):
    return {n:hashlib.sha256(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() for n,p in get_peft_model_state_dict(model,save_embedding_layers=False).items()}
class Witness(TrainerCallback):
    def on_train_begin(self,args,state,control,model,**kwargs):
        self.model=model
        ps={n:p for n,p in model.named_parameters() if p.requires_grad}
        assert len(ps)==264 and sum(p.numel() for p in ps.values())==9076736
        assert all(re.fullmatch(r'(?:.*\.)?model\.language_model\.layers\.\d+\.self_attn\.(?:q|k|v|o)_proj\.lora_[AB]\.default\.weight',n) for n in ps)
        self.initial=tensors(model);self.logs=[];self.grads=[]
        raw=(stage/'train.jsonl').read_bytes();mask=json.loads((stage/'mask.json').read_bytes());assert mask['training_sha256']==hashlib.sha256(raw).hexdigest()
        sample=json.loads(raw.splitlines()[mask['longest_index']])['messages']
        tok=AutoTokenizer.from_pretrained('google/gemma-4-E4B-it',revision='292a7e278a400932df35f9fd4b1501edd04133a5')
        ids=tok.apply_chat_template(sample,tokenize=True,enable_thinking=False,return_dict=False)
        # The in-image Halo dataloader performs the training pass. This separate probe only measures the longest row.
        prefix=tok.apply_chat_template(sample[:-1],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=False)
        assert ids[:len(prefix)]==prefix
        device=model.get_input_embeddings().weight.device
        x=torch.tensor([ids],device=device);y=x.clone();y[:,:len(prefix)]=-100
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
            with torch.autocast('cuda',dtype=torch.bfloat16):loss=model(input_ids=x,labels=y,use_cache=False).loss
            assert torch.isfinite(loss);loss.backward()
            torch.cuda.synchronize();seconds=time.monotonic()-t
            probe=dict(tokens=x.numel(),seconds=seconds,tokens_per_second=x.numel()/seconds,peak_allocated_bytes=torch.cuda.max_memory_allocated(),loss=loss.item(),optimizer_updates=0)
            save('longest-probe.json',probe)
            assert probe['peak_allocated_bytes']<torch.cuda.get_device_properties(device).total_memory
        model.zero_grad(set_to_none=True)
        self.started=time.monotonic();torch.cuda.reset_peak_memory_stats()
    def on_pre_optimizer_step(self,args,state,control,model,**kwargs):
        gradients=[p.grad.detach().float().norm() for p in model.parameters() if p.requires_grad and p.grad is not None]
        n=torch.linalg.vector_norm(torch.stack(gradients)).item();assert math.isfinite(n) and n>0;self.grads.append(n)
    def on_log(self,args,state,control,logs,**kwargs):
        if 'loss' in logs:
            assert math.isfinite(logs['loss']);self.logs.append(dict(step=state.global_step,loss=logs['loss']))
    def on_train_end(self,args,state,control,**kwargs):
        final=tensors(self.model);diff=sum(self.initial[k]!=v for k,v in final.items())
        assert diff>0 and state.global_step==len(self.grads) and self.logs
        save('training-witness.json',dict(optimizer_steps=state.global_step,epoch=state.epoch,elapsed_seconds=time.monotonic()-self.started,peak_allocated_bytes=torch.cuda.max_memory_allocated(),grad_norm=self.grads,loss=self.logs,changed_tensors=diff,
             initial=self.initial,final=final,trainable_parameters=9076736))
if __name__=='__main__':
    assert os.environ.get('WORLD_SIZE')=='1'
    trainer.DEFAULT_CALLBACKS.append(Witness)
    script=Path('/workspace/scripts/training/sft.py');sys.argv=[str(script),str(stage/'recipe.yaml')];runpy.run_path(str(script),run_name='__main__')
