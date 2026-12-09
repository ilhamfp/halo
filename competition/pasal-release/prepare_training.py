"""Rebuild the measured SFT rows from the original public Indonesian court release."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from curriculum import build, REVISION
from native_eval import sha

HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--source',type=Path,help='Local pinned upstream training dataset')
    p.add_argument('--assets',type=Path,help='Local parent of four pinned tokenizer directories (format comparator)')
    p.add_argument('--include-format',action='store_true')
    args=p.parse_args()
    cfg=json.loads((HERE/'release.json').read_bytes())
    source=args.source
    if source is None:
        from huggingface_hub import snapshot_download
        source=Path(snapshot_download('ilhamfp/Pasal-Evidence-Tool-Training-ID',repo_type='dataset',
            revision=REVISION,token=False,allow_patterns=['legal-train.jsonl','legal-provenance.jsonl','tool-train.jsonl']))
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    build(source,out/'train')
    outputs={'tuned':out/'train/train.jsonl'}
    if cfg['family']=='mistral':
        from next_inventory import make
        make(source,out)
        outputs['tuned']=out/'next-train/reasoning.jsonl'
        if args.include_format:
            from format_control import build as match
            from huggingface_hub import snapshot_download
            pins=json.loads((HERE/'model-pins.json').read_bytes())
            (out/'assets').mkdir()
            for key,pin in pins.items():
                local=(args.assets/key).resolve() if args.assets else Path(snapshot_download(pin['repo'],revision=pin['revision'],
                    token=False,allow_patterns=['*.json','*.model','*.jinja','*.txt','*.tiktoken']))
                (out/'assets'/key).symlink_to(local,target_is_directory=True)
            match(source,out,HERE.parents[1])
            outputs['format']=out/'next-train/format-matched-v2.jsonl'
    for arm,src in outputs.items():
        if sha(src)!=cfg['files']['training/'+arm+'.jsonl']:
            raise ValueError('Rebuilt training bytes differ: '+arm)
        shutil.copyfile(src,out/(arm+'.jsonl'))
        print(arm,sha(src))


if __name__=='__main__':
    main()
