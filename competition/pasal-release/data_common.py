"""Serialization and content-hash helpers shared by the original data constructors."""
from hashlib import sha256
import json


def h(text):
    return sha256(text.encode()).hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def encoded(records):
    return b''.join((json.dumps(row,sort_keys=True,ensure_ascii=False)+'\n').encode() for row in records)


def freeze(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError('Frozen file differs: '+path.name)
    else:
        with path.open('xb') as handle:
            handle.write(data)
