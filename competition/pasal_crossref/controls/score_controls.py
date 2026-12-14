"""Score the 100 general capability controls with both strict and extracted-math metrics."""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

try:
    from controls.grade_general import correct as strict_correct  # noqa: E402
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from grade_general import correct as strict_correct  # noqa: E402


def math_extracted_correct(row: dict[str, Any], prediction: dict[str, Any]) -> bool:
    if strict_correct(row, prediction):
        return True
    if row["grading"] != "number" or prediction.get("finish_reason") != "stop":
        return False
    txt = prediction["raw_text"].strip()
    gold = Decimal(row["answer"])
    # Check \boxed{N}, Answer: N, or last number in output
    for pat in (
        r"\\boxed\{\s*([-+]?\d[\d.,]*)\s*\}",
        r"(?:final\s+)?answer\s*[:=]\s*\*?\*?([-+]?\d[\d.,]*)",
    ):
        m = list(re.finditer(pat, txt, re.I))
        if m:
            try:
                val = Decimal(m[-1].group(1).replace(",", ""))
                if val.is_finite() and val == gold:
                    return True
            except InvalidOperation:
                pass
    nums = re.findall(r"[-+]?\d+(?:\.\d+)?", txt)
    if nums:
        try:
            if Decimal(nums[-1]) == gold:
                return True
        except InvalidOperation:
            pass
    return False


def score_controls(answers_path: Path, preds: list[dict[str, Any]]) -> dict[str, Any]:
    ans = {r["id"]: r for r in (json.loads(l) for l in answers_path.read_text().splitlines() if l.strip())}
    strict_ok: Counter[str] = Counter()
    ext_ok: Counter[str] = Counter()
    tot: Counter[str] = Counter()
    for p in preds:
        if p["id"] not in ans:
            continue
        r = ans[p["id"]]
        k = f"{r.get('cohort', 'general')}/{r['domain']}"
        tot[k] += 1
        strict_ok[k] += int(strict_correct(r, p))
        ext_ok[k] += int(math_extracted_correct(r, p) if r["domain"] == "math" else strict_correct(r, p))
    out: dict[str, Any] = {}
    for k in sorted(tot):
        out[k] = {
            "strict_correct": strict_ok[k],
            "total": tot[k],
            "strict_pct": round(100 * strict_ok[k] / tot[k], 2),
        }
        if k.endswith("/math"):
            out[k]["extracted_correct"] = ext_ok[k]
            out[k]["extracted_pct"] = round(100 * ext_ok[k] / tot[k], 2)
    return out
