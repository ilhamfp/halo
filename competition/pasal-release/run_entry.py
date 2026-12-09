"""Fit or evaluate the published configuration, or replay the archived scored outputs on CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import zipfile
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ENTRY = HERE.parents[1]


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def checked(root, manifest, names):
    for name in names:
        if digest(root/name) != manifest[name]:
            raise ValueError('Wrong file fingerprint: '+name)


def invoke(cmd):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ENTRY),str(HERE),os.environ.get('PYTHONPATH','')]))
    subprocess.run([sys.executable,*map(str,cmd)],env=env,check=True)


def snapshot(repo, **kwargs):
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo,token=False,**kwargs))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['score','generate','fit'])
    parser.add_argument('model',help='base, tuned, format (Ministral), a registered Hub model ID or a local adapter')
    parser.add_argument('seeds',nargs='*',type=int)
    parser.add_argument('--data',type=Path,help='Local copy of the staged dataset repository')
    parser.add_argument('--out',type=Path,help='New work directory (defaults to a temporary directory)')
    args=parser.parse_args()
    cfg=load(HERE/'release.json')
    seeds=args.seeds or [42,43,44]
    if len(set(seeds))!=len(seeds) or not set(seeds)<={42,43,44}:
        parser.error('choose distinct registered seeds')
    out=args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix='pasal-entry-'))/'run'
    out.mkdir(parents=True,exist_ok=False)
    if args.action in ('generate','fit'):
        # The stock measured image needs these two wheels. Materialize their
        # verified files on PYTHONPATH without installing or fetching packages.
        deps=out/'image-deps'
        deps.mkdir()
        for name,expected in cfg['image_wheels'].items():
            wheel=HERE/'wheels'/name
            if digest(wheel)!=expected:
                raise ValueError('Unexpected image compatibility wheel')
            with zipfile.ZipFile(wheel) as package:
                package.extractall(deps)
        os.environ['PYTHONPATH']=os.pathsep.join([str(deps),os.environ.get('PYTHONPATH','')])
        sys.path.insert(0,str(deps))
    data=args.data.resolve() if args.data else snapshot(cfg['dataset'],repo_type='dataset',
                        allow_patterns=['evaluation/*','training/*','outputs/*'])
    family=cfg['family']
    models=cfg['models']
    model=next((k for k,v in models.items() if v==args.model),args.model)
    local=Path(args.model)
    if local.is_dir():
        model=next((k for k in models if k!='base' and
                    cfg['adapters'][k]['adapter_model.safetensors']==digest(local/'adapter_model.safetensors')),None)
    if model not in models:
        parser.error('unknown model or unmatched adapter')
    if args.action=='fit' and (model=='base' or args.seeds):
        parser.error('select a training arm; the registered training seed is 42')
    if args.action=='fit':
        stage=out/'stage'
        stage.mkdir()
        for src,dst in [(f'training/{model}.jsonl','train.jsonl'),(f'training/{model}-mask.json','mask.json')]:
            checked(data,cfg['files'],[src]);shutil.copyfile(data/src,stage/dst)
        shutil.copyfile(HERE/'model-pins.json',stage/'model-pins.json')
        if family=='mistral':
            import yaml
            recipe=yaml.safe_load((HERE/'recipe.yaml').read_bytes())
            recipe.update(dataset=[str(stage/'train.jsonl')],output_dir=str(out/'checkpoints'))
            (stage/'recipe.yaml').write_text(yaml.safe_dump(recipe,sort_keys=False))
            os.environ['PASAL_FIT_STAGE']=str(stage)
            os.environ['PASAL_FIT_OUTPUT']=str(out)
            worker=HERE/'matched_worker.py'
            invoke(['-m','torch.distributed.run','--standalone','--nproc-per-node=1',worker,'train'])
            invoke([worker,'reload'])
        else:
            invoke(['-m','torch.distributed.run','--standalone','--nproc-per-node=1',HERE/'fit.py',family,stage,ENTRY,out/'fit'])
        return
    files=['evaluation/'+f for f in ['pack.jsonl','legal.jsonl','controls.jsonl',model+'.json']]
    checked(data,cfg['files'],files)
    study=data/'evaluation'
    if args.action=='score':
        fn='outputs/'+model+'.jsonl'
        checked(data,cfg['files'],[fn])
        from score import rows,score
        outputs=[r for r in rows(data/fn) if r['seed'] in seeds]
    else:
        native=out/'generator'
        native.mkdir()
        for f in ['native_eval.py','model-pins.json']:
            shutil.copyfile(HERE/f,native/f)
        m=load(study/(model+'.json'))
        m['seeds']=seeds
        manifest=native/'manifest.json'
        manifest.write_text(json.dumps(m,sort_keys=True)+'\n')
        (native/'checkpoints.json').write_text(json.dumps({family:{'adapter':m['adapter']}}))
        cmd=[native/'native_eval.py','generate',manifest,study/'pack.jsonl',ENTRY,out/'native','--manifest-sha256',digest(manifest)]
        if model!='base':
            adapter=local.resolve() if local.is_dir() else snapshot(models[model],allow_patterns=list(m['adapter']))
            checked(adapter,m['adapter'],m['adapter'])
            cmd+=['--adapter',adapter]
        invoke(cmd)
        from score import rows,score
        outputs=rows(out/'native/predictions.jsonl')
    scores={k:score(study,outputs,seeds,k=='single_fence') for k in ('strict','single_fence')}
    if family=='gpt-oss':
        scores['label_alias']=score(study,outputs,seeds,alias=True)
    (out/'scores.json').write_text(json.dumps(scores,indent=2)+'\n')
    print(json.dumps(scores['strict']['pooled']),flush=True)
    print(out/'scores.json')


if __name__=='__main__':
    main()
