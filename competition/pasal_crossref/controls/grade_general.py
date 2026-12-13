"""Score the four fixed-answer controls from untouched generation records."""
import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re


def strict_object(text):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate JSON key")
        return obj
    def invalid(token):
        raise ValueError(token)
    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid)


ALIASES = {
    "Pacific": {"pacific ocean"}, "Arctic": {"arctic ocean"},
    "Adriatic": {"adriatic sea"}, "Aegean": {"aegean sea"},
    "nitrogen": {"n2"}, "argon": {"ar"},
    "C": {"vitamin c"}, "D": {"vitamin d"},
    "kidneys": {"kidney"}, "Maya": {"maya civilization"},
}


def correct(row, prediction):
    if prediction.get("finish_reason") != "stop":
        return False
    value = prediction["raw_text"].strip()
    gold, mode = row["answer"], row["grading"]
    if mode == "exact":
        return value == gold
    if mode == "knowledge":
        if gold in {"Sn", "W"}:
            return value == gold
        value = re.sub(r"^the ", "", value.casefold()).rstrip(".")
        return value in {gold.casefold(), *ALIASES.get(gold, ())}
    if mode == "number":
        try:
            return Decimal(value).is_finite() and Decimal(value) == Decimal(gold)
        except InvalidOperation:
            return False
    if mode == "json":
        try:
            parsed = strict_object(value)
        except ValueError:
            return False
        return json.dumps(parsed, sort_keys=True) == json.dumps(gold, sort_keys=True)
    raise ValueError(f"Unknown grading mode {mode}")


def grade(answers, predictions, seeds):
    refs = {row["id"]:row for row in answers}
    expected = {(uid, seed) for uid in refs for seed in seeds}
    seen = {}
    for row in predictions:
        key = row["id"], row["seed"]
        if key not in expected or key in seen:
            raise ValueError(f"Duplicate or unexpected prediction {key}")
        seen[key] = row
    domains = Counter(row["domain"] for row in answers)
    if len(refs) != len(answers) or set(domains.values()) != {20} or len(domains) != 4:
        raise ValueError("Expected 20 unique questions in each of four domains")
    score = {}
    for d, n in sorted(domains.items()):
        score[d] = {}
        for seed in seeds:
            items = {(r["id"],seed):r for r in answers if r["domain"] == d}
            miss = [uid for uid,s in items if (uid,s) not in seen]
            right = sum(correct(r,seen[key]) for key,r in items.items() if key in seen)
            score[d][str(seed)] = dict(correct=right,total=n,missing=miss)
    return score


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("answers",type=Path)
    cli.add_argument("predictions",type=Path)
    cli.add_argument("--seeds",type=int,nargs="+",required=True)
    args = cli.parse_args()
    def load(path):
        return [json.loads(line) for line in path.read_bytes().splitlines()]
    print(json.dumps(grade(load(args.answers),load(args.predictions),args.seeds),indent=2))
