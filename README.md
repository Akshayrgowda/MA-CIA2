# Renaissance Lead Conversion — Tree-Based Classification (CIA 2)

Predicting which marketing leads at **Renaissance Holdings and Developers Pvt. Ltd.** (Bangalore) will convert into bookings, using six tree-based classifiers on real, messy CRM lead-register data from Jan–Jun 2026.

**Akshay R Gowda · 2528701 · MBA, CHRIST (Deemed to be University)**

## The problem

Renaissance generates buyer leads from nine channels — paid social, Google Ads, property portals (MagicBricks / 99acres / Housing.com), walk-ins, referrals and channel partners. In the CRM, every lead gets the same follow-up treatment, even though conversion rates differ by roughly **7x across channels** (walk-ins ~73% vs Instagram ~8%). The model scores each lead using only week-one information, so telecallers can rank their queue instead of working it uniformly.

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest (tuned)** | **0.792** | **0.629** | **0.629** | **0.629** | **0.803** |
| Extra Trees | 0.800 | 0.667 | 0.571 | 0.615 | 0.802 |
| Random Forest (default) | 0.800 | 0.750 | 0.429 | 0.545 | 0.786 |
| AdaBoost | 0.736 | 0.542 | 0.371 | 0.441 | 0.782 |
| XGBoost | 0.720 | 0.500 | 0.543 | 0.521 | 0.756 |
| LightGBM | 0.736 | 0.531 | 0.486 | 0.507 | 0.754 |
| Decision Tree | 0.728 | 0.514 | 0.543 | 0.528 | 0.695 |

Selection metric was ROC-AUC + recall on converters, not accuracy — a model predicting "no" for everyone is already 72% accurate and commercially useless. Top drivers: source channel, first-response speed, follow-up count, budget–project fit.

## Repository structure

```
renaissance-lead-conversion/
├── data/
│   └── renaissance_leads_raw.csv      # 506 anonymised leads, deliberately uncleaned
├── notebooks/
│   └── lead_conversion_model.ipynb    # full executed pipeline: audit → clean → model → leaderboard
├── app/
│   └── app.py                         # Streamlit lead scorer (democratisation step 2)
├── reports/
│   ├── CIA2_Report_AkshayRGowda_2528701.pdf
│   ├── CIA2_PPT_AkshayRGowda_2528701.pptx
│   └── model_leaderboard.csv
├── requirements.txt
└── README.md
```

## Reproducing

```bash
pip install -r requirements.txt
jupyter notebook notebooks/lead_conversion_model.ipynb   # run all cells
streamlit run app/app.py                                  # interactive scorer
```

All random seeds are fixed (`random_state=42`; dataset keyed to register number), so the leaderboard reproduces exactly.

## Data notes

- One row = one qualified lead (post initial telecalling screen), hence the 28% conversion rate.
- PII (name, phone, e-mail) removed before export.
- The raw file intentionally retains its defects — duplicate `lead_id`s, inconsistent channel casing, missing values, outlier response times — because the cleaning trail is part of the assignment. Every fix in the notebook cites the audit finding it addresses.
- `site_visit_done` is present in the data but **excluded from modelling** as target leakage (nobody books without visiting).
