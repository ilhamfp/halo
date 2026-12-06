"""Stage the pinned one-epoch recipe and execute the measured Halo entry point inside the image."""
import argparse,hashlib,json,os,shutil,subprocess
from pathlib import Path
from huggingface_hub import snapshot_download
here=Path(__file__).resolve().parent
def main(args):
    if Path(args.dataset).is_dir():ds=Path(args.dataset)
    else:
        if not args.revision or len(args.revision)!=40:raise ValueError('Use an immutable Hub dataset revision')
        ds=Path(snapshot_download(args.dataset,repo_type='dataset',revision=args.revision,allow_patterns=['train.jsonl'],token=False))
    data=ds/'train.jsonl';mask=json.loads((here/'mask.json').read_bytes());assert hashlib.sha256(data.read_bytes()).hexdigest()==mask['training_sha256']
    if args.out.exists():raise FileExistsError(args.out)
    stage=Path('/tmp/pasal-legal');stage.mkdir(exist_ok=False)
    for src in (data,here/'mask.json',here/'recipe.yaml',here/'train.py'):shutil.copyfile(src,stage/src.name)
    subprocess.run(['torchrun','--standalone','--nproc-per-node=1',str(stage/'train.py')],cwd='/workspace',check=True,env={**os.environ,'WANDB_DISABLED':'true','HF_HUB_DISABLE_IMPLICIT_TOKEN':'1','TOKENIZERS_PARALLELISM':'false'})
    args.out.mkdir(parents=True)
    for f in stage.glob('checkpoint/checkpoint-*/*'):
        if f.name in ('adapter_config.json','adapter_model.safetensors','trainer_state.json'):shutil.copyfile(f,args.out/f.name)
    for n in ('longest-probe.json','training-witness.json'):shutil.copyfile(stage/n,args.out/n)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',required=True);p.add_argument('--revision');p.add_argument('--out',type=Path,required=True);main(p.parse_args())
