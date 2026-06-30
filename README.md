# Job Market Clustering & Ghost Job Detection

Analyzes job postings to surface skill-demand patterns via clustering and association rule mining, and flags likely **ghost job postings** (fake, inactive, or misleading listings) using rule-based heuristics.

Originally started as a class project (COMP 406: Data Mining, Loyola University Chicago, with Ann Mary Joseph) analyzing real LinkedIn job posting data. This repo extends that initial EDA into the full clustering + association rule mining + ghost detection pipeline.

## A note on the dataset

The original class project used the real-world [LinkedIn Job Postings dataset](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings) (`postings.csv`). This environment can't reach Kaggle, so `generate_sample_data.py` produces a **synthetic dataset with the same column schema**, including deliberately injected ghost-job patterns (duplicate reposts, long-open postings with zero engagement, vague templated descriptions) so the detection logic has real signal to find.

**To run this against the real dataset:** download `postings.csv` from the Kaggle link above and pass its path to `analysis.py` — no code changes needed, the schema matches.

## Verified Results (this run, on the synthetic dataset, 600 postings)

```
$ python generate_sample_data.py
Generated 600 synthetic job postings -> postings.csv

$ python analysis.py
```

**Clustering (TF-IDF features over job descriptions):**
- KMeans (k=8): silhouette score = **0.1216**
- HDBSCAN: found 2 clusters, 0 noise points, silhouette score = **0.2152**

**Association rule mining (skill co-occurrence, min lift 1.2):**
| Rule | Support | Confidence | Lift |
|---|---|---|---|
| {NLP} → {Scikit-learn} | 0.058 | 0.262 | 1.408 |
| {AWS} → {Kubernetes} | 0.054 | 0.263 | 1.227 |

**Ghost job detection:**
- Flagged 137 / 600 postings (22.8%) as likely ghost jobs
- Against synthetic ground-truth labels: **Precision 1.000, Recall 0.993, F1 0.996**

**Important caveat on that ghost-detection score:** this near-perfect precision/recall is evaluated against my own synthetically-injected ground truth, where the ghost patterns (duplicates, zero engagement, vague text) are, by construction, exactly what the heuristics look for. On the real Kaggle dataset, genuine ghost postings are murkier and less cleanly separable, so I'd expect meaningfully lower precision/recall in practice. Treat this number as "the heuristics correctly catch the patterns they're designed to catch," not as a real-world ghost-job-detection accuracy claim.

## Ghost Job Heuristics

A posting is flagged if it matches **2 or more** of:
1. Open >60 days with zero applications
2. Duplicate listing (same company + title + description appearing multiple times)
3. Vague/templated description (<150 characters, generic language)

## Pipeline

```
postings.csv
     │
     ▼
EDA (top titles, companies, locations, skills)
     │
     ▼
TF-IDF vectorization of descriptions
     │
     ├──> KMeans clustering ──> silhouette score
     └──> HDBSCAN clustering ──> silhouette score
     │
     ▼
Association rule mining (Apriori over skill co-occurrence) ──> lift, confidence
     │
     ▼
Ghost job heuristic scoring ──> flagged postings
     │
     ▼
Interactive dashboard (Streamlit)
```

## Running it

```bash
pip install -r requirements.txt

# Generate the synthetic demo dataset (or supply your own postings.csv)
python generate_sample_data.py

# Run the full analysis
python analysis.py

# Launch the interactive dashboard
streamlit run dashboard.py
```

## Tech Stack

Python, Pandas, Scikit-learn (TF-IDF, KMeans, silhouette score), HDBSCAN, mlxtend (Apriori, association rules), Streamlit

## Future Work (carried over from the original class project's next steps)

- Skill combination analysis across a larger, real-world dataset
- Salary & location variability analysis
- Remote work trend analysis
