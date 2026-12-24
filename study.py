"""Repeated validation of a binary archive label, with aggregate diagnostics only."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import brier_score_loss, roc_auc_score, log_loss, confusion_matrix
from reporting import main, page, TEAL, BLUE, AMBER, MUTED

NUMERIC = "age trestbps chol thalach oldpeak".split()
CODES = "sex cp fbs restecg exang slope ca thal".split()
TARGET = "target"
DATA = Path(__file__).with_name("heart.csv")


def clean(raw):
    features = NUMERIC + CODES
    df = raw[features + [TARGET]].copy()
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError("Expected complete finite values")
    if set(df[TARGET]) != {0, 1}:
        raise ValueError("Expected both 0 and 1 labels")
    distinct = df.drop_duplicates()
    if distinct.duplicated(features).any():
        raise ValueError("Conflicting labels for identical features")
    return distinct.reset_index(drop=True)


def build_model():
    transform = ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC),
            ("codes", OneHotEncoder(handle_unknown="ignore"), CODES),
        ]
    )
    return make_pipeline(transform, LogisticRegression(C=1, max_iter=500))


def out_of_fold(x, y, seed):
    predictions = {
        "Prevalence": np.full(len(y), np.nan),
        "Logistic": np.full(len(y), np.nan),
    }
    for train, test in StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y):
        predictions["Prevalence"][test] = y[train].mean()
        model = build_model().fit(x.iloc[train], y[train])
        predictions["Logistic"][test] = model.predict_proba(x.iloc[test])[:, 1]
    return predictions


def counts(y, p, cutoff):
    tn, fp, fn, tp = confusion_matrix(y, p >= cutoff, labels=[0, 1]).ravel()
    return dict(
        cutoff=cutoff,
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        recall_1=tp / (tp + fn),
        recall_0=tn / (tn + fp),
    )


def reliability(y, p):
    # Score 1 belongs in the final bin.
    bins = np.minimum((p * 5).astype(int), 4)
    for i in np.unique(bins):
        mask = bins == i
        yield dict(
            lower=i / 5,
            upper=(i + 1) / 5,
            rows=mask.sum(),
            mean_score=p[mask].mean(),
            observed=y[mask].mean(),
        )


def compute():
    raw = pd.read_csv(DATA)
    df = clean(raw)
    x, y = df.drop(columns=TARGET), df[TARGET].to_numpy()
    scores, tradeoffs, calibration = [], [], []
    for seed in range(20, 30):
        out = out_of_fold(x, y, seed)
        for model, p in out.items():
            scores.append(
                dict(
                    seed=seed,
                    model=model,
                    rows=len(y),
                    brier=brier_score_loss(y, p),
                    auc=roc_auc_score(y, p),
                    log_loss=log_loss(y, p),
                )
            )
        for cutoff in np.arange(1, 10) / 10:
            tradeoffs.append(dict(seed=seed, **counts(y, out["Logistic"], cutoff)))
        calibration.extend(
            dict(seed=seed, **r) for r in reliability(y, out["Logistic"])
        )
    results = pd.DataFrame(scores)
    summary = results.groupby("model", as_index=False).agg(
        rows=("rows", "first"),
        repetitions=("seed", "size"),
        brier=("brier", "mean"),
        log_loss=("log_loss", "mean"),
        mean_auc=("auc", "mean"),
        min_auc=("auc", "min"),
        max_auc=("auc", "max"),
    )
    quality = pd.DataFrame(
        [
            dict(
                source_rows=len(raw),
                removed=len(raw) - len(df),
                retained=len(df),
                label_0=(y == 0).sum(),
                label_1=(y == 1).sum(),
            )
        ]
    )
    return {
        "summary": summary,
        "repeats": results,
        "thresholds": pd.DataFrame(tradeoffs),
        "reliability": pd.DataFrame(calibration),
        "quality": quality,
    }


def plot(tables):
    fig, left, right = page(
        "Binary label study    /    Repeated validation",
        "Stable rankings can hide a changing error mix",
        "Ten partitions of the same rows. Each dot is one seed and one score bin. Bands show the full range across seeds.",
    )
    cal = tables["reliability"]
    left.plot(
        [0, 1], [0, 1], linestyle="--", color=MUTED, lw=1.2, label="Perfect agreement"
    )
    left.scatter(
        cal.mean_score,
        cal.observed,
        s=cal.rows * 0.95,
        alpha=0.55,
        color=TEAL,
        linewidth=0.3,
        edgecolor="white",
    )
    left.set(
        xlim=(-0.02, 1.02),
        ylim=(-0.02, 1.02),
        xlabel="Mean model score",
        ylabel="Fraction labeled 1",
    )
    left.legend(loc="upper left")
    left.set_title("Agreement across score bins", loc="left")
    trade = tables["thresholds"].groupby("cutoff")
    for metric, name, color in [
        ("recall_1", "Label 1", BLUE),
        ("recall_0", "Label 0", AMBER),
    ]:
        rows = trade[metric].agg(["min", "max", "mean"])
        right.fill_between(
            rows.index, rows["min"], rows["max"], color=color, alpha=0.18
        )
        right.plot(
            rows.index, rows["mean"], "o-", ms=5, lw=2.5, color=color, label=name
        )
    right.set(
        xlabel="Score cutoff",
        ylabel="Class recall",
        ylim=(0, 1.04),
        xticks=np.arange(1, 10, 2) / 10,
    )
    right.legend(ncol=2, loc="lower center")
    right.set_title("Recall across fixed cutoffs", loc="left")
    return fig


if __name__ == "__main__":
    main(compute, plot)
