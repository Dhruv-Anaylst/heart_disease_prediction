import numpy as np
import pandas as pd
import pytest
from study import (
    clean,
    DATA,
    NUMERIC,
    CODES,
    out_of_fold,
    counts,
    reliability,
    build_model,
)
from reporting import OUT


def test_duplicate_handling():
    frame = pd.read_csv(DATA)
    assert len(frame) == 303
    assert len(clean(frame)) == 302
    assert clean(pd.concat([frame, frame])).equals(clean(frame))


def test_conflicting_labels():
    frame = pd.read_csv(DATA)
    extra = frame.iloc[:1].copy()
    extra.target = 1 - extra.target
    with pytest.raises(ValueError, match="Conflicting"):
        clean(pd.concat([frame, extra]))


@pytest.mark.parametrize(
    "field,bad", [("target", 2), ("age", np.nan), ("oldpeak", np.inf)]
)
def test_invalid_inputs(field, bad):
    frame = pd.read_csv(DATA)
    frame.loc[0, field] = bad
    with pytest.raises(ValueError):
        clean(frame)


def test_unseen_codes_are_handled():
    frame = clean(pd.read_csv(DATA))
    x = frame[NUMERIC + CODES]
    estimator = build_model().fit(x, frame.target)
    assert np.isfinite(estimator.predict_proba(x.iloc[:1].assign(cp=999))).all()


def test_out_of_fold_reproducibility():
    df = clean(pd.read_csv(DATA))
    x = df[NUMERIC + CODES]
    y = df.target.to_numpy()
    first = out_of_fold(x, y, 20)
    second = out_of_fold(x, y, 20)
    for model, p in first.items():
        assert ((p >= 0) & (p <= 1)).all()
        np.testing.assert_allclose(p, second[model])


def test_boundary_scores():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.0, 0.5, 0.5, 1.0])
    report = counts(y, p, 0.5)
    assert report["tp"] == 2 and report["fp"] == 1 and report["recall_0"] == 0.5
    bins = list(reliability(y, p))
    assert [b["rows"] for b in bins] == [1, 2, 1]
    assert bins[-1]["upper"] == 1


def test_published_denominators():
    scores = pd.read_csv(OUT / "thresholds.csv")
    assert (scores[["tn", "fp", "fn", "tp"]].sum(axis=1) == 302).all()
    assert (
        pd.read_csv(OUT / "reliability.csv").groupby("seed").rows.sum() == 302
    ).all()


def test_interactive_controls():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file("heart_disease.py", default_timeout=15).run()
    assert not app.exception
    app.selectbox[0].select(20)
    app.select_slider[0].set_value(0.7).run()
    assert not app.exception
    assert app.metric[2].value == "53"
