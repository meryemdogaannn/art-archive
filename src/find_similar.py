import numpy as np
from sklearn.neighbors import NearestNeighbors

from db import get_connection

K = 5

conn = get_connection()
cur = conn.cursor()

cur.execute("SELECT poster_id, embedding FROM poster_embeddings ORDER BY poster_id")
rows = cur.fetchall()
ids = [r[0] for r in rows]
X = np.array([r[1] for r in rows], dtype=np.float32)

knn = NearestNeighbors(n_neighbors=K + 1, metric="cosine").fit(X)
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

print("Karşılaştırılan görsel:", len(ids))
print("Yazılan benzerlik kaydı:", len(records))
cur.close()
conn.close()