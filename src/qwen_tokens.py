"""Read the Qwen BPE merge rules from the installed Ollama model. No downloads."""
import json
import os
import struct
from functools import lru_cache
from pathlib import Path

import regex

# Qwen splits the text into words, individual digits and punctuation before BPE.
PIECES = regex.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

def model_file():
    root = Path(os.getenv("OLLAMA_MODELS", Path.home() / ".ollama/models"))
    manifest = root / "manifests/registry.ollama.ai/library/qwen3/4b-instruct"
    if not manifest.is_file():
        raise FileNotFoundError("Install qwen3:4b-instruct or set OLLAMA_MODELS.")
    layers = json.loads(manifest.read_text(encoding="utf-8"))["layers"]
    key = next(x["digest"] for x in layers if x["mediaType"].endswith(".model"))
    return root / "blobs" / key.replace(":", "-")

@lru_cache(maxsize=1)
def merge_rules():
    with model_file().open("rb") as f:
        def read(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def string():
            return f.read(read("Q")).decode("utf-8")

        def value(kind):
            if kind == 8:
                return string()
            if kind == 9:
                item, size = read("I"), read("Q")
                return [value(item) for _ in range(size)]
            return read("BbHhIif?xxQqd"[kind])

        if f.read(4) != b"GGUF" or read("I") != 3:
            raise ValueError("Expected GGUF v3")
        read("Q")  # Tensor count
        for _ in range(read("Q")):
            name = string()
            data = value(read("I"))
            if name == "tokenizer.ggml.merges":
                return {tuple(pair.split(" ")): i for i, pair in enumerate(data)}
    raise ValueError("Model has no BPE merge table")

# GPT-style reversible mapping from bytes to printable Unicode symbols.
visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
other = [i for i in range(256) if i not in visible]
symbols = [chr(i) if i in visible else chr(256 + other.index(i)) for i in range(256)]

@lru_cache(maxsize=30000)
def piece_length(piece):
    rules = merge_rules()
    parts = [symbols[b] for b in piece.encode("utf-8")]
    while len(parts) > 1:
        rank, idx = min((rules.get(pair, float("inf")), i)
                        for i, pair in enumerate(zip(parts, parts[1:])))
        if rank == float("inf"):
            break
        parts[idx:idx + 2] = [parts[idx] + parts[idx + 1]]
    return len(parts)

def count_tokens(text):
    """Plain text only. Excludes the chat template and the generated answer."""
    return sum(piece_length(piece) for piece in PIECES.findall(text))
