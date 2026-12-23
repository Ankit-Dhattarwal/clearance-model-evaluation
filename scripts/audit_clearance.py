"""Recalculate S7 from saved predictions without importing the fitting pipeline."""
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

root = Path("results/expansion")


def rows(file):
    path = root / file
    if file == "crossed_scales.csv" and Path("tables/S7_crossed_scales.csv").exists():
        path = Path("tables/S7_crossed_scales.csv")
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def contrast(row, pair):
    fit, score = float(pair["fit"]), float(pair["score"])

    def transform(key):
        v = float(row[key])
        return v if fit == score else math.log10(max(0, 10**v - fit) + score)

    a, b = transform(pair["method"]), transform(pair["reference"])
    y = transform("value")
    kind = int(row["kind"])
    # Piecewise linear. Include both kinks when feasible. Above the last
    # kink the difference is constant, even for an unbounded observation.
    left = math.log10(score) if kind < 0 else y
    right = max(y, a, b) if kind > 0 else y
    values = [abs(a-t) - abs(b-t) for t in (left, right, a, b) if left <= t <= right]
    return min(values), max(values), kind == 0


def summaries(groups):
    exact, lower, upper = [], [], []
    for group in groups:
        exact.extend(l for l, _, observed in group if observed)
        lower.extend(l for l, _, _ in group)
        upper.extend(h for _, h, _ in group)
    return fmean(exact), fmean(lower), fmean(upper)


def classify(stats):
    d, lo, hi = stats
    if lo <= 0 <= hi:
        return "unresolved"
    if not d:
        return "exact tie"
    return "reversed" if d * lo < 0 else "preserved"


def main():
    data = defaultdict(list)
    for r in rows("predictions.csv"):
        data[r["design"], r["endpoint"]].append(r)
    seen = set()
    for p in rows("crossed_scales.csv"):
        key = tuple(p[k] for k in ("endpoint", "fit", "score", "method", "reference"))
        if key in seen:
            raise ValueError(key)
        seen.add(key)
        groups = defaultdict(list)
        design = "official" if float(p["fit"]) == 1 else "offset01"
        for r in data[design, p["endpoint"]]:
            groups[r["group"]].append(contrast(r, p))
        stats = summaries(groups.values())
        for name, value in zip(("exact_delta", "low", "high"), stats, strict=True):
            if abs(float(p[name]) - value) > 1e-12 or not math.isfinite(value):
                raise ValueError((key, name, value))
        if classify(stats) != p["status"]:
            raise ValueError(key)
        if key[1:3] == ("1.0", "1.0") and classify(stats) == "reversed":
            retained = sum(classify(summaries(v for k, v in groups.items() if k != omit))
                           == "reversed" for omit in groups)
            print(key, retained, "of", len(groups), "cluster omissions retain a reversal")
    if len(seen) != 224:
        raise ValueError(len(seen))
    print("Verified 224 comparisons against S7.")


if __name__ == "__main__":
    main()
