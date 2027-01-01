# How stable is the mismatch count across splits?

[Project overview](../README.md) · [All cutoffs](../reports/thresholds.csv) · [Input quality](../reports/quality.csv) · [Study design](../docs/METHOD.md)

**The average mismatch count differs by only 0.3 between cutoffs 0.4 and 0.5.** At 0.5 the count spans 41 to 52 across the ten partitions. Choosing one split could make the difference between cutoffs look larger than it usually is.

![Across ten partitions the 0.4 and 0.5 cutoffs average 45.4 and 45.1 mismatches, with overlapping ranges.](result.svg)

For each partition I add the two off-diagonal entries of the confusion matrix. I keep the same 302 distinct rows and the same ten seeds across the five central cutoffs, then report the mean and the observed range. An observed range is descriptive and carries no confidence level.

**Interpretation.** Review the two error types separately before deciding what matters in a classification exercise. The archive codes have unverified meanings. This classroom comparison has no clinical application.

## Reproduce the comparison

Run from the repository root with Python 3.11 or newer. The [calculation](review.py) reads the committed data directly and uses only the standard library.

```sh
python -m insights.review
python -m unittest insights.test_review
python -m insights.review --check
```

The [tests](test_review.py) cover the calculation and invalid inputs. The final command checks the saved figure. After reviewing a change to the data or method, run `python -m insights.review --write` to refresh it.
