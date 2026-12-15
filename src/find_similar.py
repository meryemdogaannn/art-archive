import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from db import get_connection
from features import to_vector

K = 5

conn = get_connection()
cur = conn.cursor()

cur.execute("SELECT poster_id, feature_vector FROM poster_features ORDER BY poster_id")
rows = cur.fetchall()
ids = [r[0] for r in rows]
X = np.array([to_vector(r[1]) for r in rows])
X = StandardScaler().fit_transform(X)

knn = NearestNeighbors(n_neighbors=K + 1, metric="euclidean").fit(X)
distances, indices = knn.kneighbors(X)

records = []
for i, query_id in enumerate(ids):
    rank = 0
    for dist, j in zip(distances[i], indices[i]):
        if j == i:
            continue
        rank += 1
        if rank > K:
            break
        records.append((query_id, ids[j], float(dist), rank))

cur.execute("DELETE FROM similarity_results")
cur.executemany("""
    INSERT INTO similarity_results
        (query_poster_id, similar_poster_id, distance, similarity_rank)
    VALUES (%s, %s, %s, %s)
""", records)
conn.commit()

cur.execute("SELECT poster_id, primary_genre FROM posters")
genre = dict(cur.fetchall())
same = sum(genre[q] == genre[s] for q, s, _, _ in records)

print("Karşılaştırılan görsel:", len(ids))
print("Yazılan benzerlik kaydı:", len(records))
print(f"Aynı kategoriden öneri oranı: {same / len(records):.3f}")
cur.close()
conn.close()