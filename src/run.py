"""Reproduce the experiments in a fresh folder, keeping the submitted data intact."""
import csv
import hashlib
import json
from pathlib import Path
from datetime import datetime
import project as p

def run_all():
    out = p.ROOT / "results" / ("run_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir()
    print("Saving in", out)
    doc, ref = p.read("document.txt"), p.read("reference.txt")
    info = p.api("show", model=p.MODEL)
    meta = dict(model=p.MODEL, quantization=info["details"]["quantization_level"],
                version=p.api("version")["version"], options=p.OPTIONS,
                model_max=info["model_info"]["qwen3.context_length"],
                tokens=p.count_tokens(doc), intro_tokens=p.count_tokens(p.introduction(doc)),
                sha256=hashlib.sha256(doc.encode()).hexdigest())
    print(meta)
    p.api("generate", model=p.MODEL, prompt="Reply OK.", stream=False,
          options=dict(p.OPTIONS, num_predict=5))  # Warm-up is never scored.
    data = dict(settings=meta, full=[], live=[])
    def save():
        (out / "results.json").write_text(json.dumps(data, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    data["full"].append(p.baseline(doc, ref))
    save()
    print("Prefix", data["full"][0]["scores"])
    for group, text, sizes in [("full", doc, [1500, 2500]),
                               ("live", p.introduction(doc), [350, 600])]:
        for size in sizes:
            print(group, size)
            result = p.map_reduce(text, ref, size, live=True)
            data[group].append(result)
            save()
            print(result["scores"])
    data["shuffle"] = p.shuffle_test(data["full"][1], ref)
    save()
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["scope", "method", "chunks", "seconds", "ROUGE-1", "ROUGE-2", "ROUGE-L"])
        for group in ["full", "live"]:
            for r in data[group]:
                writer.writerow([group, r["method"], len(r["chunks"]), r["seconds"],
                                 *r["scores"].values()])
        s = data["shuffle"]
        writer.writerow(["full", "MR 1500 shuffled (Reduce only)", len(s["order"]),
                         s["final"]["seconds"], *s["scores"].values()])
    print("Finished", out)

if __name__ == "__main__":
    run_all()
