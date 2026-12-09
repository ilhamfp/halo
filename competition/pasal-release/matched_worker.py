"""Run the original nine-step worker from a fresh, user-selected stage."""
import json
import os
from pathlib import Path
import sys

import torch

import train_worker as worker

worker.STAGE=Path(os.environ['PASAL_FIT_STAGE'])
worker.OUTPUT=Path(os.environ['PASAL_FIT_OUTPUT'])
worker.ENTRY=Path(__file__).resolve().parents[2]
worker.CHECKPOINT=worker.OUTPUT/'checkpoints/checkpoint-9'
if torch.cuda.get_device_name()!='NVIDIA H200':
    raise ValueError('The measured recipe uses one H200')
pin=json.loads((worker.STAGE/'model-pins.json').read_bytes())['mistral']
{'train':worker.train,'reload':worker.reload_checkpoint}[sys.argv[1]](pin)
