"""Content identities use only canonical JSON and explicit artifact kind."""
import hashlib
import json


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def identity(kind, value):
    digest = hashlib.sha256(encode(value).encode()).hexdigest()
    return f'{kind}-{digest}'
