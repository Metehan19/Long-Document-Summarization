"""Offline checks. Run from the project folder with python src/check.py."""
import hashlib
import json
import math
import project as p

doc = p.read("document.txt")
ref = p.read("reference.txt")
results = json.loads(p.read("results.json"))
assert ref not in doc
assert hashlib.sha256(doc.encode()).hexdigest() == results["settings"]["sha256"]
assert p.count_tokens(doc) == results["settings"]["tokens"] > 2 * p.NUM_CTX
assert list(p.rouge("one two three", "one two three").values()) == [100, 100, 100]
assert list(p.rouge("a b c", "a c b").values()) == [100, 0, 66.67]
assert list(p.rouge("a a a", "a a").values()) == [80, 66.67, 80]
assert not any(p.rouge("", "").values())
for group, text, sizes in [("full", doc, [2700, 1500, 2500]),
                           ("live", p.introduction(doc), [350, 600])]:
    for size, r in zip(sizes, results[group], strict=True):
        parts = p.split_document(text, size)
        assert "\n\n".join(parts) == text
        if size == 2700:
            parts = parts[:1]
        else:
            assert len(parts) == len(r["maps"]) >= 3
        assert r["chunks"] == list(map(p.count_tokens, parts))
        assert max(r["chunks"]) <= size
        assert r["scores"] == p.rouge(ref, r["final"]["text"])
        outputs = r["maps"] + [r["final"]]
        assert math.isclose(sum(x["seconds"] for x in outputs), r["seconds"])
        for x in outputs:
            assert x["prompt_tokens"] + x["budget"] <= p.NUM_CTX
            assert x["generated"] < x["budget"]
        print(r["method"], r["chunks"], r["scores"])
s = results["shuffle"]
assert sorted(s["order"]) == [1, 2, 3, 4, 5]
assert s["scores"] == p.rouge(ref, s["final"]["text"])
repeat = json.loads(p.read("live_repeat.json"))
for r in [repeat["350"], repeat["600"], repeat["shuffle"]]:
    assert r["scores"] == p.rouge(ref, r["final"])
assert s["order"] == repeat["shuffle"]["order"]
print("All checks passed.")
