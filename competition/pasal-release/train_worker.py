"""Run the registered Halo SFT recipe and reload its adapter in a second GPU process."""
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import runpy
import sys

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForImageTextToText, TrainerCallback, trainer

from masks import measure
from previous_fit import digest, signatures


STAGE = Path('/tmp/stage')
ENTRY = Path('/tmp/competition')
OUTPUT = Path('/output')
CHECKPOINT = OUTPUT/'checkpoints/checkpoint-9'


def save(name, result):
    path = OUTPUT/name
    path.write_text(json.dumps(result, sort_keys=True, indent=2)+'\n')


def fingerprint(values):
    payload = json.dumps(values, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(payload).hexdigest()


def public_snapshot(pin, offline=False):
    root = Path(snapshot_download(pin['repo'], revision=pin['revision'], token=False,
                 local_files_only=offline, max_workers=5,
                 allow_patterns=[*pin['weights'], '*.json', '*.model', '*.jinja', '*.txt', '*.tiktoken'],
                 ignore_patterns=['original/*', 'onnx/*', 'metal/*']))
    if root.name != pin['revision']:
        raise ValueError('Unexpected base revision')
    return root


class TrainingWitness(TrainerCallback):
    def on_train_begin(self, args, state, control, model, train_dataloader, **kwargs):
        if len(train_dataloader.dataset) != 72 or state.max_steps != 9 or args.world_size != 1:
            raise ValueError('Halo created an unexpected number of training samples or updates')
        self.initial = signatures(model)
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        if not trainable or any('lora_' not in n or 'vision' in n for n, _ in trainable):
            raise ValueError('Unexpected trainable parameter')
        self.trainable = sum(p.numel() for _, p in trainable)
        self.dtypes = Counter(str(p.dtype) for _, p in trainable)
        self.gradients = []
        self.losses = []

    def on_pre_optimizer_step(self, args, state, control, model, **kwargs):
        norms = [p.grad.detach().float().norm() for p in model.parameters() if p.requires_grad and p.grad is not None]
        value = torch.linalg.vector_norm(torch.stack(norms)).item()
        if not math.isfinite(value) or value <= 0:
            raise ValueError('Nonpositive or nonfinite adapter gradient')
        self.gradients.append(value)

    def on_log(self, args, state, control, logs, **kwargs):
        if 'loss' in logs:
            if not math.isfinite(logs['loss']):
                raise ValueError('Nonfinite training loss')
            self.losses.append({'step': state.global_step, 'loss': logs['loss']})

    def on_train_end(self, args, state, control, model, **kwargs):
        final = signatures(model)
        if self.initial.keys() != final.keys():
            raise ValueError('Adapter parameter roster changed')
        changed = sum(self.initial[k] != current for k, current in final.items())
        if not changed or [v['step'] for v in self.losses] != list(range(1, 10)) or len(self.gradients) != 9:
            raise ValueError('Incomplete fit or unchanged checkpoint')
        save('witness.json', {'initial_sha256': fingerprint(self.initial),
             'final_sha256': fingerprint(final), 'tensor_signatures': final, 'changed_tensors': changed,
             'tensors': len(final), 'trainable_parameters': self.trainable, 'dtypes': self.dtypes,
             'optimizer_steps': state.global_step, 'losses': self.losses, 'gradient_norms': self.gradients})


def train(pin):
    root = public_snapshot(pin)
    for name, expected in pin['weights'].items():
        if digest(root/name) != expected:
            raise ValueError('Unexpected fingerprint for '+name)
    expected = json.loads((STAGE/'mask.json').read_bytes())
    observed = measure('mistral', root, ENTRY, STAGE/'train.jsonl')
    if observed != expected or expected['rows'] != 72 or expected['supervised_tokens'] != 1158:
        raise ValueError('Unexpected native labels or training bytes')
    save('runtime-mask.json', observed)
    script = ENTRY/'scripts/training/sft.py'
    trainer.DEFAULT_CALLBACKS.append(TrainingWitness)
    sys.argv = [str(script), str(STAGE/'recipe.yaml')]
    os.chdir(ENTRY)
    runpy.run_path(str(script), run_name='__main__')


def reload_checkpoint(pin):
    root = public_snapshot(pin, offline=True)
    base = AutoModelForImageTextToText.from_pretrained(root, device_map={'': 0}, dtype=torch.bfloat16,
                                                      attn_implementation='eager', local_files_only=True)
    reloaded = PeftModel.from_pretrained(base, CHECKPOINT, autocast_adapter_dtype=False).eval()
    restored = signatures(reloaded)
    witness = json.loads((OUTPUT/'witness.json').read_bytes())
    if restored != witness['tensor_signatures']:
        raise ValueError('Adapter restored on the GPU differs from the final in-memory weights')
    payload = {key: witness[key] for key in ('initial_sha256', 'final_sha256', 'changed_tensors', 'tensors',
               'trainable_parameters', 'dtypes', 'optimizer_steps', 'losses', 'gradient_norms')}
    payload.update(base_revision=pin['revision'], base_repository=pin['repo'], gpu=torch.cuda.get_device_name(),
                   recipe_sha256=digest(STAGE/'recipe.yaml'), training_sha256=digest(STAGE/'train.jsonl'),
                   mask=json.loads((OUTPUT/'runtime-mask.json').read_bytes()),
                   adapter={f: digest(CHECKPOINT/f) for f in ('adapter_model.safetensors', 'adapter_config.json')},
                   separate_process_gpu_reload=True, restored_sha256=fingerprint(restored),
                   versions={p: version(p) for p in ('peft', 'torch', 'transformers')})
    save('fit.json', payload)


if __name__ == '__main__':
    pin = json.loads((STAGE/'base.json').read_bytes())
    if torch.cuda.get_device_name() != 'NVIDIA H200':
        raise ValueError('Unexpected training hardware')
    {'train': train, 'reload': reload_checkpoint}[sys.argv[1]](pin)
