"""How stable is the mismatch count across splits?"""

from statistics import mean

from .figure import Bar, read, report

SOURCE = "reports/thresholds.csv"


def stability(data):
    samples = {k: {} for k in (0.3, 0.4, 0.5, 0.6, 0.7)}
    for r in data:
        k = float(r["cutoff"])
        if k not in samples:
            continue
        tn, fp, fn, tp = (int(r[key]) for key in ("tn", "fp", "fn", "tp"))
        if min(tn, fp, fn, tp) < 0 or (tn + fp, fn + tp) != (138, 164):
            raise ValueError("Inconsistent label totals")
        if r["seed"] in samples[k]:
            raise ValueError("Duplicate partition")
        samples[k][r["seed"]] = fp + fn
    seeds = set(samples[0.5])
    if len(seeds) != 10 or any(set(d) != seeds for d in samples.values()):
        raise ValueError("Each cutoff needs the same ten partitions")
    rows = []
    for k, batch in samples.items():
        values = list(batch.values())
        avg = mean(values)
        rows.append(
            Bar(
                f"Cutoff {k:.1f}",
                avg,
                f"{avg:.1f}",
                f"Range {min(values)} to {max(values)}",
            )
        )
    return rows


def calculate():
    return stability(read(SOURCE))


if __name__ == "__main__":
    report(
        "How stable is the mismatch count across splits?",
        "Classroom labels  /  mean errors per 302 rows",
        calculate(),
    )
