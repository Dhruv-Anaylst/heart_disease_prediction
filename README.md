# Heart dataset • What does a single accuracy number hide?

[**Interactive case**](https://dhruvagnihotri.cv/projects/#classification-thresholds) · [Compare repeated splits](insights/) · [One-page PDF](PROJECT-BRIEF.pdf)

One row in the 303-row file appears twice. After removing the duplicate, logistic regression ranks the two archive labels with mean **ROC AUC 0.9153** over ten partitions. The error mix still changes sharply with the score cutoff.

![Score-bin agreement on the left and recall for both labels across nine cutoffs on the right](reports/study.png)

| Seed 20 | Label 1 missed | Label 0 missed | Total mismatches |
|---|---:|---:|---:|
| Cutoff 0.3 | 10 | 45 | 55 |
| Cutoff 0.5 | 17 | 25 | 42 |
| Cutoff 0.7 | 40 | 13 | 53 |

This is a **classroom model evaluation**. The local file's label meanings and collection history are unverified. The analysis treats 0 and 1 as archive codes. It cannot diagnose disease, estimate personal risk or guide care.

[Validation design](docs/METHOD.md) · [Summary](reports/summary.csv) · [Thresholds](reports/thresholds.csv) · [Calibration bins](reports/reliability.csv) · [Checks](.github/workflows/verify.yml)

## Run locally

Use Python 3.11 in an activated virtual environment at the repository root.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python study.py --check
python -m streamlit run "heart_disease.py"
```

`--check` refits the models and compares all report tables within numerical tolerance. It also checks the published PNG's dimensions and readability. Run `python study.py` to regenerate [the report files](reports/).

Move the dashboard's cutoff from 0.3 to 0.7, then switch partition seed. The confusion matrix updates from aggregate results. The dashboard accepts no patient data.

## Scope and history

The original [notebook](ML%20Model%20Heart%20Disease%20Prediction.ipynb), figures and model file remain for provenance. The previous Streamlit prototype moved to [legacy](legacy/). The current `heart_disease.py` replaces individual predictions with an aggregate validation explorer. The new [study](study.py) reads the local CSV and never opens a serialized estimator or downloads records.
