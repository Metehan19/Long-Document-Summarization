"""Long-document summarization with a local Ollama model."""
import json
import os
import random
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen

from qwen_tokens import count_tokens
from metrics import rouge

ROOT = Path(__file__).resolve().parents[1]
API = "http://127.0.0.1:" + os.getenv("P3_PORT", "11434") + "/api/"
MODEL = "qwen3:4b-instruct"
NUM_CTX = 3072
OPTIONS = dict(num_ctx=NUM_CTX, seed=42, temperature=0.1, top_p=0.9,
               top_k=40, repeat_penalty=1.0, min_p=0.0)
MAP = ("Summarize this research excerpt in 65-85 English words. Retain concrete "
       "methods, results, exceptions and important numbers. Use only the excerpt. "
       "Return one paragraph without headings.\n\n")
FINAL = ("Write a single English research abstract of 110-130 words based only on "
         "the material below. State the research question, tasks, key findings "
         "and limitations. Preserve specific contrasts. No title or commentary.\n\n")

def read(name):
    folder = {".csv": "csv", ".txt": "data", ".json": "results"}[Path(name).suffix]
    return (ROOT / folder / name).read_text(encoding="utf-8-sig").strip()

def split_document(text, limit):
    """Greedily pack intact paragraphs. This article's longest one fits all limits."""
    if not text:
        return []
    chunks = []
    current = ""
    for paragraph in text.split("\n\n"):
        if count_tokens(paragraph) > limit:
            raise ValueError("One paragraph exceeds the limit. Increase the limit.")
        candidate = current + "\n\n" + paragraph if current else paragraph
        if count_tokens(candidate) > limit:
            chunks.append(current)
            current = paragraph
        else:
            current = candidate
    chunks.append(current)  # A1: keep the last partial chunk
    return chunks

def api(route, **params):
    body = json.dumps(params).encode() if params else None
    request = Request(API + route, body, {"Content-Type": "application/json"})
    with urlopen(request, timeout=300) as response:
        return json.load(response)

def generate(prompt, budget):
    # Reserve room for the Ollama chat template and the entire answer.
    size = count_tokens(prompt)
    if size + 32 + budget > NUM_CTX:
        raise ValueError("Prompt too long. Shorten it or reduce in stages.")
    start = perf_counter()
    reply = api("generate", model=MODEL, prompt=prompt, stream=False,
                options=dict(OPTIONS, num_predict=budget))
    elapsed = round(perf_counter() - start, 3)
    used = reply["prompt_eval_count"]
    if not size <= used <= size + 32 or used + budget > NUM_CTX:
        raise ValueError("Unexpected prompt length. Check the tokenizer and template.")
    if not reply["response"].strip() or reply["done_reason"] != "stop":
        raise RuntimeError("Incomplete answer. Check the output budget.")
    return dict(text=reply["response"].strip(), seconds=elapsed, prompt_tokens=used,
                plain_tokens=size, generated=reply["eval_count"], budget=budget)

def reduce_summaries(maps):
    notes = "\n\n".join(m["text"] for m in maps)
    return generate(FINAL + notes, 340)

def evaluate(label, chunks, maps, final, reference):
    return dict(method=label, chunks=[count_tokens(c) for c in chunks],
                maps=maps, final=final, scores=rouge(reference, final["text"]),
                seconds=round(sum(m["seconds"] for m in maps) + final["seconds"], 3))

def baseline(document, reference):
    prefix = split_document(document, 2700)[0]
    final = generate(FINAL + prefix, 340)
    return evaluate("Prefix", [prefix], [], final, reference)

def map_reduce(document, reference, limit, live=False):
    chunks = split_document(document, limit)
    maps = []
    for i, chunk in enumerate(chunks, 1):
        result = generate(MAP + chunk, 380)
        maps.append(result)
        if live:
            print(f"\nMap {i}/{len(chunks)} ({count_tokens(chunk)} tokens)")
            print(result["text"], flush=True)
    final = reduce_summaries(maps)
    if live:
        print("\nReduce\n" + final["text"])
    return evaluate(f"MR {limit}", chunks, maps, final, reference)

def shuffle_test(run, reference):
    order = list(range(len(run["maps"])))
    random.Random(42).shuffle(order)
    final = reduce_summaries([run["maps"][i] for i in order])
    return dict(order=[i+1 for i in order], final=final,
                scores=rouge(reference, final["text"]))

def introduction(document):
    return document.split("\n\n2 Multi-Document")[0]
