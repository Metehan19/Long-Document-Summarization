"""Small notebook views. No model calls here."""
import csv
import io
import matplotlib.pyplot as plt
from IPython.display import display, HTML
from html import escape
from project import read
from metrics import rouge

def table(headers, rows):
    def line(row, tag):
        return "<tr>" + "".join(f"<{tag} style='text-align:left;padding:7px 12px'>"
                                f"{escape(str(x))}</{tag}>" for x in row) + "</tr>"
    display(HTML("<table><thead>" + line(headers, "th") + "</thead><tbody>" +
                 "".join(line(row, "td") for row in rows) + "</tbody></table>"))

def compare(runs, ref):
    rows = []
    for r in runs:
        scores = rouge(ref, r["final"]["text"])
        rows.append([r["method"], len(r["chunks"]), *scores.values(), r["seconds"]])
    table(["Method", "Parts", "ROUGE-1", "ROUGE-2", "ROUGE-L", "Seconds"], rows)

def plot(runs):
    fig, ax = plt.subplots(figsize=(8, 3.5), dpi=120)
    for i, (r, color) in enumerate(zip(runs, ["#637890", "#007E72", "#B5521E"])):
        bars = ax.bar([j + (i-1)*.25 for j in range(3)], r["scores"].values(),
                      width=.23, label=r["method"], color=color)
        ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=3)
    ax.set_xticks(range(3), runs[0]["scores"].keys())
    ax.set_ylim(0, max(max(r["scores"].values()) for r in runs) * 1.25)
    ax.set_ylabel("F1 × 100")
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.22)
    ax.tick_params(length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=3, frameon=False)
    fig.tight_layout()
    plt.show()
    plt.close(fig)

def audit():
    facts = list(csv.DictReader(io.StringIO(read("facts.csv"))))
    rows = [[f["zone"], f["paragraph"], f["claim"], f["prefix"], f["map1500"],
             f["mr1500"], f["map2500"], f["mr2500"]] for f in facts]
    table(["Third", "¶", "Claim", "Prefix", "Map 1.5k", "Final 1.5k",
           "Map 2.5k", "Final 2.5k"], rows)

def show_live(run, ref):
    for i, m in enumerate(run["maps"], 1):
        print(f"\nMap {i} ({run['chunks'][i-1]} tokens)\n{m['text']}")
    print("\nReduce\n" + run["final"]["text"])
    compare([run], ref)
