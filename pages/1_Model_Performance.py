import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from db import get_connection

st.set_page_config(page_title="Model Performance", layout="wide")
st.title("Model Performance")
st.caption("Logistic Regression on CLIP embeddings, evaluated on a held-out test set. "
           "All values below are read from the PostgreSQL tables model_metrics and predictions.")


def fetch(sql):
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(sql)
        return pd.DataFrame(cur.fetchall(), columns=[c[0] for c in cur.description])
    finally:
        conn.close()


metrics = fetch("SELECT model_name, metric_name, metric_value, details FROM model_metrics")
lr = metrics[(metrics.model_name == "logistic_regression") & (metrics.metric_name != "details")]
if lr.empty:
    st.info("No model results yet. Run src/train_classifier.py first.")
    st.stop()

values = lr.set_index("metric_name")["metric_value"]
cols = st.columns(5)
for col, (label, key) in zip(cols, [("Accuracy", "accuracy"), ("Precision (macro)", "precision_macro"),
                                    ("Recall (macro)", "recall_macro"), ("F1 (macro)", "f1_macro")]):
    col.metric(label, f"{values[key]:.3f}")
base = metrics[metrics.model_name == "baseline"]
if not base.empty:
    cols[4].metric("Baseline accuracy", f"{base.iloc[0].metric_value:.3f}")

det = metrics[metrics.metric_name == "details"].iloc[0].details
labels = det["labels"]

left, right = st.columns(2)
with left:
    st.subheader("Confusion matrix (test set)")
    st.caption("Rows: true category. Columns: predicted category.")
    st.dataframe(pd.DataFrame(det["matrix"], index=labels, columns=labels), width="stretch")
with right:
    st.subheader("Per-category scores")
    report = pd.DataFrame({k: det["report"][k] for k in labels}).T[["precision", "recall", "f1-score", "support"]]
    st.dataframe(report.round(3), width="stretch")
    st.caption(f"Train size: {det['n_train']} | Test size: {det['n_test']}")

st.subheader("Stored predictions")
only_test = st.checkbox("Show only test set", value=True)
only_wrong = st.checkbox("Show only misclassified", value=False)
where = []
if only_test:
    where.append("p.is_test")
if only_wrong:
    where.append("p.true_genre <> p.predicted_genre")
sql = ("SELECT a.title, p.true_genre AS true_category, p.predicted_genre AS predicted_category, "
       "round(p.confidence::numeric, 3) AS confidence FROM predictions p "
       "JOIN posters a ON a.poster_id = p.poster_id "
       + ("WHERE " + " AND ".join(where) if where else "") + " ORDER BY a.title")
st.dataframe(fetch(sql), width="stretch")

st.subheader("Recommendation system (kNN)")
st.write("For every image the 5 nearest neighbours (cosine distance on CLIP vectors) are stored in "
         "the table similarity_results.")
sim = fetch("""SELECT count(*) AS rows_stored, round(avg(distance)::numeric, 4) AS mean_distance
               FROM similarity_results""")
st.dataframe(sim, width="stretch")
same = fetch("""SELECT round(100.0 * avg((a.primary_genre = b.primary_genre)::int), 1) AS same_category_percent
                FROM similarity_results s
                JOIN posters a ON a.poster_id = s.query_poster_id
                JOIN posters b ON b.poster_id = s.similar_poster_id""")
st.metric("Recommended images from the same category (%)", same.iloc[0, 0])