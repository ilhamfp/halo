"""Build a self-contained, SHA-256-verifiable `reproduce.pyz` zipapp for `ft-gpt-oss` submission.yaml:run.command.

Works cleanly on BOTH unmodified Halo `base_commit` (`b9da225f...`, where `competition/submission.yaml`
has an empty `finetune.checkpoint`, so it evaluates untouched `openai/gpt-oss-20b`) AND on our
submitted branch `HEAD` (where `finetune.checkpoint` is `ilhamfp/Pasal-CrossRef-gpt-oss-20b`, so it
evaluates `openai/gpt-oss-20b` + `--adapter ilhamfp/Pasal-CrossRef-gpt-oss-20b` via stock PeftModel).
Bundles `gpt-oss-harmony.jinja` inside the archive so both commits share the exact same chat template.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import tempfile
import zipapp
from pathlib import Path

MAIN_PY = r'''
import os, re, sys, tempfile, zipfile
from pathlib import Path

BASE_MODEL = "openai/gpt-oss-20b"

def detect_adapter_from_manifest() -> str | None:
    manifest = Path("competition/submission.yaml")
    if manifest.exists():
        txt = manifest.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"(?m)^\s+checkpoint:\s*[\"']?([^\"'\n#]+?)[\"']?\s*$", txt)
        if m:
            val = m.group(1).strip()
            if val and val not in ('""', "''", "null", "None", BASE_MODEL):
                return val
    return None

def extract_bundled_template(out_dir: Path) -> str | None:
    archive = Path(__file__).resolve().parent
    if archive.is_file():
        with zipfile.ZipFile(archive, "r") as zf:
            if "gpt-oss-harmony.jinja" in zf.namelist():
                out_dir.mkdir(parents=True, exist_ok=True)
                tpl_p = out_dir / "gpt-oss-harmony.jinja"
                tpl_p.write_bytes(zf.read("gpt-oss-harmony.jinja"))
                return str(tpl_p)
    local_tpl = archive / "gpt-oss-harmony.jinja"
    return str(local_tpl) if local_tpl.exists() else None

def main() -> None:
    args = list(sys.argv[1:])
    base_model = os.environ.get("BASE_MODEL", BASE_MODEL)
    adapter_id = os.environ.get("ADAPTER_ID")
    if adapter_id is None:
        if args and not args[0].startswith("-"):
            adapter_id = args.pop(0)
        else:
            adapter_id = detect_adapter_from_manifest()
    if adapter_id in ("", "none", "None", "BASE", base_model):
        adapter_id = None

    out_dir = Path(os.environ.get("OUT_DIR", "/tmp/pasal_gptoss/eval_out"))
    seeds = os.environ.get("SEEDS", "42 43 44").split()
    batch_size = os.environ.get("BATCH_SIZE", "16")
    bench_repo = os.environ.get("BENCH_REPO", "ilhamfp/PasalCrossRef-Bench-2026")
    tpl_path = extract_bundled_template(out_dir)

    import eval_repro
    argv = [
        "eval_repro.py",
        "--model", base_model,
        "--bench-repo", bench_repo,
        "--splits", "test", "reserve", "firecrawl_live",
        "--seeds", *seeds,
        "--batch-size", str(batch_size),
        "--max-new-tokens", "2048",
        "--control-max-new-tokens", "512",
        "--temperature", "0.2",
        "--top-p", "0.95",
        "--top-k", "64",
        "--out-dir", str(out_dir),
    ]
    if adapter_id:
        argv.extend(["--adapter", adapter_id])
    if tpl_path:
        argv.extend(["--chat-template", tpl_path])
    argv.extend(args)
    sys.argv = argv
    print(f"[reproduce.pyz] Evaluating base={base_model} adapter={adapter_id or 'NONE (untouched base)'} on {bench_repo} (seeds={seeds})", flush=True)
    eval_repro.main()

if __name__ == "__main__":
    main()
'''


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src-dir", type=Path, required=True)
    p.add_argument("--jinja", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    with tempfile.TemporaryDirectory() as td:
        stage = Path(td) / "app"
        stage.mkdir()
        (stage / "controls").mkdir()
        for fn in ("schema.py", "scorer.py", "baselines.py", "eval_harness.py", "eval_repro.py"):
            shutil.copy2(args.src_dir / fn, stage / fn)
        shutil.copy2(args.jinja, stage / "gpt-oss-harmony.jinja")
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
