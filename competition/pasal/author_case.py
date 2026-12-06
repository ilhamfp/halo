"""Make single-case authoring inputs or remove one passage for a blind reviewer."""
import argparse
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent


def author(case, templates):
    # Excerpts supplied by the case curator must have independently verified physical pages.
    passages = case["passages"]
    identifiers = {p["id"] for p in passages}
    if len(identifiers) < 4 or len(identifiers) != len(passages):
        raise ValueError("Provide at least four uniquely numbered excerpts from one case")
    payload = {"court": case["court"], "physical_excerpts": [
        [p["id"], p["page"], p["text"]] for p in passages
    ]}
    return [{"role": "system", "content": templates["fresh_author_synthesis"]},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def blind(case, templates, seed):
    evidence = case["evidence"]
    distractors = case["distractors"]
    replacement = case["replacement"]
    required = [*evidence, *distractors, replacement]
    lookup = {p["id"]: p["text"] for p in case["passages"]}
    if len(required) != len(set(required)) or any(i not in lookup for i in required):
        raise ValueError("Every selected passage must be distinct and belong to the same case")
    order = [*evidence, *distractors]
    random.Random(seed).shuffle(order)
    packets = []
    for remove in [None, *evidence]:
        ids = [replacement if i == remove else i for i in order]
        passages = [{"id": str(n), "text": lookup[i]} for n, i in enumerate(ids, 1)]
        packets.append([{"role": "system", "content": templates["blind_reader"]},
                        {"role": "user", "content": json.dumps(
                            {"klaim": case["claim"], "petikan": passages}, ensure_ascii=False)}])
    return packets


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["author", "blind"])
    cli.add_argument("case", type=Path)
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    case = json.loads(args.case.read_bytes())
    templates = json.loads((HERE / "author-prompts.json").read_bytes())
    result = author(case, templates) if args.mode == "author" else blind(case, templates, args.seed)
    print(json.dumps(result, ensure_ascii=False, indent=2))
