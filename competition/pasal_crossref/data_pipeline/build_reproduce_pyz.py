"""Build a self-contained, SHA-256-verifiable `reproduce.pyz` zipapp for `submission.yaml:run.command`.

Works cleanly on BOTH unmodified Halo `base_commit` (where `competition/submission.yaml`
has an empty `finetune.checkpoint`, so it evaluates `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`)
AND on our submitted branch (where `finetune.checkpoint` points to `ilhamfp/Pasal-CrossRef-Nemotron-3.5-Lightning`).
Can also be overridden explicitly with `MODEL_ID=...` or positional arg.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import tempfile
import zipapp
from pathlib import Path

MAIN_PY = r'''
import os, re, sys
from pathlib import Path

BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"

def detect_model_from_manifest() -> str:
    manifest = Path("competition/submission.yaml")
    if manifest.exists():
        txt = manifest.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r'(?m)^\s+checkpoint:\s*["\']?([^"\'\n#]+?)["\']?\s*(?:#.*)?$', txt)
        if m:
            val = m.group(1).strip()
            if val and val not in ('""', "''", "null", "None"):
                return val
    return BASE_MODEL

def main() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    args = list(sys.argv[1:])
    model_id = os.environ.get("MODEL_ID")
    if not model_id:
        if args and not args[0].startswith("-"):
            model_id = args.pop(0)
        else:
            model_id = detect_model_from_manifest()
    out_dir = Path(os.environ.get("OUT_DIR", "/tmp/pasal-crossref-nemotron/eval_out"))
    seeds = os.environ.get("SEEDS", "42 43 44").split()
    batch_size = os.environ.get("BATCH_SIZE", "48")
    bench_repo = os.environ.get("BENCH_REPO", "ilhamfp/PasalCrossRef-Bench-2026")
    import eval_repro
    sys.argv = [
        "eval_repro.py",
        "--model", model_id,
        "--bench-repo", bench_repo,
        "--splits", "test", "reserve", "firecrawl_live",
        "--seeds", *seeds,
        "--batch-size", str(batch_size),
        "--max-new-tokens", "2048",
        "--temperature", "0.2",
        "--top-p", "0.95",
        "--top-k", "64",
        "--out-dir", str(out_dir),
        *args,
    ]
    print(f"[reproduce.pyz] Evaluating model={model_id} on {bench_repo} (seeds={seeds})", flush=True)
    eval_repro.main()

if __name__ == "__main__":
    main()
'''


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    with tempfile.TemporaryDirectory() as td:
        stage = Path(td) / "app"
        stage.mkdir()
        (stage / "controls").mkdir()
        for fn in ("schema.py", "scorer.py", "baselines.py", "eval_harness.py", "eval_repro.py"):
            shutil.copy2(args.src_dir / fn, stage / fn)
        (stage / "controls" / "__init__.py").write_text("", encoding="utf-8")
        shutil.copy2(args.src_dir / "controls" / "grade_general.py", stage / "controls" / "grade_general.py")
        shutil.copy2(args.src_dir / "controls" / "score_controls.py", stage / "controls" / "score_controls.py")
        (stage / "__main__.py").write_text(MAIN_PY.lstrip(), encoding="utf-8")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        zipapp.create_archive(stage, target=args.out, interpreter="/usr/bin/env python3", compressed=True)

    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f"Built {args.out} ({args.out.stat().st_size} bytes) sha256={sha}")


if __name__ == "__main__":
    main()
