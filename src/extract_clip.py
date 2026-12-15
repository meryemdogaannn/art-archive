import torch
from PIL import Image
from psycopg2.extras import Json
from transformers import CLIPModel, CLIPProcessor

from db import get_connection, resolve_path

MODEL_NAME = "openai/clip-vit-base-patch32"
BATCH = 16

device = "mps" if torch.backends.mps.is_available() else "cpu"
print("Cihaz:", device)

processor = CLIPProcessor.from_pretrained(MODEL_NAME)
model = CLIPModel.from_pretrained(MODEL_NAME).to(device).eval()

conn = get_connection()
cur = conn.cursor()

cur.execute("""
    SELECT p.poster_id, p.image_path FROM posters p
    WHERE NOT EXISTS (SELECT 1 FROM poster_embeddings e WHERE e.poster_id = p.poster_id)
    ORDER BY p.poster_id
""")
rows = cur.fetchall()
print("İşlenecek görsel:", len(rows))

ok = 0
for start in range(0, len(rows), BATCH):
    chunk = rows[start:start + BATCH]
    images, ids = [], []
    for poster_id, image_path in chunk:
        try:
            with Image.open(resolve_path(image_path)) as im:
                images.append(im.convert("RGB"))
            ids.append(poster_id)
        except Exception as error:
            print(f"Atlandı (id {poster_id}): {error}")

    if not images:
        continue

    inputs = processor(images=images, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.get_image_features(**inputs)
        if not isinstance(out, torch.Tensor):
            out = out.pooler_output
        feats = torch.nn.functional.normalize(out, p=2, dim=-1).cpu().tolist()

    for poster_id, vec in zip(ids, feats):
        cur.execute("""
            INSERT INTO poster_embeddings (poster_id, model_name, embedding)
            VALUES (%s, %s, %s)
            ON CONFLICT (poster_id) DO UPDATE SET embedding = EXCLUDED.embedding
        """, (poster_id, MODEL_NAME, Json(vec)))
        ok += 1
    conn.commit()
    print(f"{ok}/{len(rows)} işlendi")

cur.close()
conn.close()
print("\nBitti. Embedding sayısı:", ok)