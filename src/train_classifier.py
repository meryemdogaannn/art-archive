import numpy as np
from psycopg2.extras import Json
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from db import get_connection
from features import to_vector

conn = get_connection()
cur = conn.cursor()


cur.execute("""
    SELECT p.poster_id, p.primary_genre, f.feature_vector
    FROM posters p JOIN poster_features f ON f.poster_id = p.poster_id
    ORDER BY p.poster_id
""")
rows = cur.fetchall()
ids = np.array([r[0] for r in rows])
y = np.array([r[1] for r in rows])
X = np.array([to_vector(r[2]) for r in rows])
labels = sorted(set(y))


X_tr, X_te, y_tr, y_te, id_tr, id_te = train_test_split(
    X, y, ids, test_size=0.25, random_state=42, stratify=y)


model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X_tr, y_tr)
baseline = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)

pred = model.predict(X_te)
acc = accuracy_score(y_te, pred)
prec, rec, f1, _ = precision_recall_fscore_support(
    y_te, pred, average="macro", zero_division=0)
base_acc = accuracy_score(y_te, baseline.predict(X_te))

print(f"Accuracy: {acc:.3f} | Precision: {prec:.3f} | Recall: {rec:.3f} | F1: {f1:.3f}")
print(f"Baseline accuracy: {base_acc:.3f}\n")
print(classification_report(y_te, pred, labels=labels, zero_division=0))

details = {
    "labels": labels,
    "matrix": confusion_matrix(y_te, pred, labels=labels).tolist(),
    "report": classification_report(y_te, pred, labels=labels,
                                    zero_division=0, output_dict=True),
    "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
}


cur.execute("DELETE FROM model_metrics WHERE model_name IN ('logistic_regression','baseline')")
for name, metric, value, det in [
    ("logistic_regression", "accuracy", acc, None),
    ("logistic_regression", "precision_macro", prec, None),
    ("logistic_regression", "recall_macro", rec, None),
    ("logistic_regression", "f1_macro", f1, None),
    ("logistic_regression", "details", None, details),
    ("baseline", "accuracy", base_acc, None),
]:
    cur.execute("""INSERT INTO model_metrics (model_name, metric_name, metric_value, details)
                   VALUES (%s, %s, %s, %s)""",
                (name, metric, value, Json(det) if det else None))

cur.execute("DELETE FROM predictions WHERE model_name = 'logistic_regression'")
proba = model.predict_proba(X)
all_pred = model.predict(X)
test_set = set(int(i) for i in id_te)
for pid, true, p, pr in zip(ids, y, all_pred, proba):
    cur.execute("""INSERT INTO predictions
        (poster_id, model_name, true_genre, predicted_genre, confidence, is_test)
        VALUES (%s, 'logistic_regression', %s, %s, %s, %s)""",
        (int(pid), true, p, float(pr.max()), int(pid) in test_set))

conn.commit()
cur.close()
conn.close()
print("Metrikler ve tahminler veritabanına yazıldı.")