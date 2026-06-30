"""
dashboard.py

Interactive dashboard for exploring job posting clusters, skill associations,
and ghost-job flags. Run with:

    streamlit run dashboard.py
"""

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Job Market Clustering & Ghost Job Detection", layout="wide")
st.title("Job Market Clustering & Ghost Job Detection")

try:
    df = pd.read_csv("postings_analyzed.csv")
except FileNotFoundError:
    st.error("postings_analyzed.csv not found — run `python analysis.py` first to generate it.")
    st.stop()

col1, col2, col3 = st.columns(3)
col1.metric("Total Postings", len(df))
col2.metric("Flagged as Ghost Jobs", int(df["predicted_ghost"].sum()),
            f"{df['predicted_ghost'].mean()*100:.1f}%")
col3.metric("KMeans Clusters", df["kmeans_cluster"].nunique())

st.subheader("Top Job Titles")
fig, ax = plt.subplots(figsize=(8, 4))
df["title"].value_counts().head(10).plot(kind="barh", ax=ax)
ax.invert_yaxis()
st.pyplot(fig)

st.subheader("Cluster Sizes (KMeans)")
fig2, ax2 = plt.subplots(figsize=(8, 4))
df["kmeans_cluster"].value_counts().sort_index().plot(kind="bar", ax=ax2)
st.pyplot(fig2)

st.subheader("Ghost Job Flags by Heuristic")
flag_cols = ["flag_long_open_no_applies", "flag_duplicate", "flag_vague_description"]
flag_counts = df[flag_cols].sum()
fig3, ax3 = plt.subplots(figsize=(6, 4))
flag_counts.plot(kind="bar", ax=ax3)
st.pyplot(fig3)

st.subheader("Flagged Postings (sample)")
st.dataframe(
    df[df["predicted_ghost"]][["title", "company_name", "days_open", "applies", "ghost_score"]].head(20)
)

st.subheader("Explore by Cluster")
selected_cluster = st.selectbox("KMeans cluster", sorted(df["kmeans_cluster"].unique()))
st.dataframe(
    df[df["kmeans_cluster"] == selected_cluster][["title", "company_name", "location"]].head(15)
)
