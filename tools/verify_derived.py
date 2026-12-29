"""Compare two copies of 03_derived. Usage: python tools/verify_derived.py REFERENCE REBUILT [--tol 1e-6]

Every value, interval, numerator and denominator in metrics.json, and every cell of the CSV tables, must agree within the
relative tolerance. LaTeX tables must agree as text. For figures only the presence of the file is checked. Exit 1 on any difference.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path


def number(x):
    if isinstance(x, bool) or x is None:
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def same(a, b, tol):
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y, tol) for x, y in zip(a, b))
    x, y = number(a), number(b)
    if x is None or y is None:
        return a == b
    return math.isclose(x, y, rel_tol=tol, abs_tol=1e-9)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("rebuilt", type=Path)
    p.add_argument("--tol", type=float, default=1e-6)
    a = p.parse_args()
    bad = []
    ref, new = (json.loads((d / "metrics.json").read_text(encoding="utf-8"))["metrics"] for d in (a.reference, a.rebuilt))
    bad += [f"metrics.json: {k} is in one copy only" for k in sorted(set(ref) ^ set(new))]
    for k in ref.keys() & new.keys():
        for field in ("value", "ci95", "numerator", "denominator"):
            if not same(ref[k].get(field), new[k].get(field), a.tol):
                bad.append(f"metrics.json: {k}.{field}: {ref[k].get(field)} / {new[k].get(field)}")
    cells = 0
    for f in sorted(a.reference.glob("*.csv")):
        g = a.rebuilt / f.name
        if not g.exists():
            bad.append(f"missing {f.name}")
            continue
        x, y = (list(csv.reader(q.open(encoding="utf-8", newline=""))) for q in (f, g))
        if [len(r) for r in x] != [len(r) for r in y]:
            bad.append(f"{f.name}: different shape")
            continue
        for i, (r, s) in enumerate(zip(x, y), 1):
            for c, d in zip(r, s):
                cells += 1
                if not same(c, d, a.tol):
                    bad.append(f"{f.name} line {i}: {c} / {d}")
    for f in sorted(a.reference.glob("tab_*.tex")):
        g = a.rebuilt / f.name
        if not g.exists() or f.read_text(encoding="utf-8") != g.read_text(encoding="utf-8"):
            bad.append(f"{f.name}: text differs or file is missing")
    bad += [f"missing {f.name}" for f in sorted(a.reference.glob("fig_*")) if not (a.rebuilt / f.name).exists()]
    print(f"{len(ref)} metrics and {cells} table cells compared, {len(bad)} differences")
    print("\n".join(bad[:40]))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
