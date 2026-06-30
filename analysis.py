"""
analysis.py

Full pipeline for analyzing job postings:
  1. EDA — top titles, companies, locations, skills
  2. Feature engineering — TF-IDF on job descriptions
  3. Clustering — KMeans and HDBSCAN over TF-IDF features, evaluated via silhouette score
  4. Association rule mining — Apriori over co-occurring skills, evaluated via lift
  5. Ghost job detection — rule-based heuristics (long-open + zero engagement,
     duplicate listings, vague/templated descriptions)

Run: python analysis.py [path_to_postings.csv]
Defaults to postings.csv (generate with generate_sample_data.py if missing).
"""

import sys

import hdbscan
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["description"] = df["description"].fillna("")
    df["skills_desc"] = df["skills_desc"].fillna("")
    return df


def run_eda(df: pd.DataFrame):
    print("=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    print(f"\nTotal postings: {len(df)}")
    print(f"\nTop 10 job titles:\n{df['title'].value_counts().head(10)}")
    print(f"\nTop 10 hiring companies:\n{df['company_name'].value_counts().head(10)}")
    print(f"\nTop locations:\n{df['location'].value_counts().head(10)}")

    all_skills = df["skills_desc"].str.split(", ").explode()
    all_skills = all_skills[all_skills != ""]
    print(f"\nTop 10 most-requested skills:\n{all_skills.value_counts().head(10)}")


def run_clustering(df: pd.DataFrame, n_clusters: int = 8):
    print("\n" + "=" * 60)
    print("CLUSTERING (TF-IDF features over job descriptions)")
    print("=" * 60)

    tfidf = TfidfVectorizer(stop_words="english", max_features=500, min_df=2)
    X = tfidf.fit_transform(df["description"]).toarray()

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    kmeans_labels = kmeans.fit_predict(X)
    kmeans_sil = silhouette_score(X, kmeans_labels)
    print(f"\nKMeans (k={n_clusters}): silhouette score = {kmeans_sil:.4f}")
    print(f"Cluster sizes: {np.bincount(kmeans_labels)}")

    clusterer = hdbscan.HDBSCAN(min_cluster_size=15, metric="euclidean")
    hdbscan_labels = clusterer.fit_predict(X)
    n_noise = int((hdbscan_labels == -1).sum())
    n_clusters_found = len(set(hdbscan_labels)) - (1 if -1 in hdbscan_labels else 0)
    print(f"\nHDBSCAN: found {n_clusters_found} clusters, {n_noise} noise points "
          f"({n_noise/len(df)*100:.1f}%)")
    if n_clusters_found > 1:
        mask = hdbscan_labels != -1
        if mask.sum() > 1:
            hdbscan_sil = silhouette_score(X[mask], hdbscan_labels[mask])
            print(f"HDBSCAN silhouette score (excluding noise): {hdbscan_sil:.4f}")

    df = df.copy()
    df["kmeans_cluster"] = kmeans_labels
    df["hdbscan_cluster"] = hdbscan_labels
    return df, kmeans_sil


def run_association_rules(df: pd.DataFrame, min_support: float = 0.05, min_lift: float = 1.2):
    print("\n" + "=" * 60)
    print("ASSOCIATION RULE MINING (skill co-occurrence)")
    print("=" * 60)

    transactions = df["skills_desc"].apply(
        lambda s: [skill.strip() for skill in s.split(",") if skill.strip()]
    ).tolist()
    transactions = [t for t in transactions if t]

    encoder = TransactionEncoder()
    encoded = encoder.fit(transactions).transform(transactions)
    basket = pd.DataFrame(encoded, columns=encoder.columns_)

    frequent_itemsets = apriori(basket, min_support=min_support, use_colnames=True)
    if frequent_itemsets.empty:
        print("No frequent itemsets found at this support threshold.")
        return None

    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=min_lift)
    rules = rules.sort_values("lift", ascending=False)

    print(f"\nFound {len(rules)} rules with lift >= {min_lift}")
    print("\nTop skill co-occurrence rules by lift:")
    if not rules.empty:
        top = rules[["antecedents", "consequents", "support", "confidence", "lift"]].head(10)
        for _, row in top.iterrows():
            ant = ", ".join(row["antecedents"])
            cons = ", ".join(row["consequents"])
            print(f"  {{{ant}}} -> {{{cons}}}  "
                  f"(support={row['support']:.3f}, confidence={row['confidence']:.3f}, lift={row['lift']:.3f})")
    return rules


def detect_ghost_jobs(df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("GHOST JOB DETECTION (rule-based heuristics)")
    print("=" * 60)

    df = df.copy()

    # Heuristic 1: open a long time with zero engagement
    df["flag_long_open_no_applies"] = (df["days_open"] > 60) & (df["applies"] == 0)

    # Heuristic 2: duplicate postings (same company + title + description)
    dup_mask = df.duplicated(subset=["company_name", "title", "description"], keep=False)
    df["flag_duplicate"] = dup_mask

    # Heuristic 3: vague/templated description (very short, generic)
    df["flag_vague_description"] = df["description"].str.len() < 150

    df["ghost_score"] = (
        df["flag_long_open_no_applies"].astype(int)
        + df["flag_duplicate"].astype(int)
        + df["flag_vague_description"].astype(int)
    )
    df["predicted_ghost"] = df["ghost_score"] >= 2

    n_flagged = df["predicted_ghost"].sum()
    print(f"\nFlagged {n_flagged} / {len(df)} postings as likely ghost jobs "
          f"({n_flagged/len(df)*100:.1f}%)")

    if "is_ghost_synthetic_label" in df.columns:
        tp = ((df["predicted_ghost"]) & (df["is_ghost_synthetic_label"])).sum()
        fp = ((df["predicted_ghost"]) & (~df["is_ghost_synthetic_label"])).sum()
        fn = ((~df["predicted_ghost"]) & (df["is_ghost_synthetic_label"])).sum()
        precision = tp / (tp + fp) if (tp + fp) else 0
        recall = tp / (tp + fn) if (tp + fn) else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
        print(f"\n[Evaluation against synthetic ground truth labels]")
        print(f"  Precision: {precision:.3f}  Recall: {recall:.3f}  F1: {f1:.3f}")

    return df


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "postings.csv"
    df = load_data(path)

    run_eda(df)
    df, kmeans_sil = run_clustering(df)
    run_association_rules(df)
    df = detect_ghost_jobs(df)

    df.to_csv("postings_analyzed.csv", index=False)
    print(f"\n\nFull results written to postings_analyzed.csv")


if __name__ == "__main__":
    main()
