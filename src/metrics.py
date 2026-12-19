"""ROUGE F1 on English words, without stemming. One reference per summary."""
import re
from collections import Counter

def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def lcs(a, b):
    """Length of the longest common subsequence, using one previous row."""
    previous = [0] * (len(b) + 1)
    for x in a:
        row = [0]
        for j, y in enumerate(b):
            match = previous[j] + 1
            row.append(match if x == y else max(row[-1], previous[j+1]))
        previous = row
    return previous[-1]

def rouge(reference, prediction):
    a, b = words(reference), words(prediction)
    def f1(matches, total):
        return round(200 * matches / total, 2) if total else 0.0

    scores = {}
    for n in [1, 2]:
        left = Counter(tuple(a[i:i+n]) for i in range(len(a)-n+1))
        right = Counter(tuple(b[i:i+n]) for i in range(len(b)-n+1))
        overlap = sum((left & right).values())
        scores[f"ROUGE-{n}"] = f1(overlap, left.total() + right.total())
    scores["ROUGE-L"] = f1(lcs(a, b), len(a) + len(b))
    return scores
