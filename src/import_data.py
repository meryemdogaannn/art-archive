import json

from db import PROJECT_ROOT, get_connection

META_FILE = PROJECT_ROOT / "dataset" / "chicago_meta.json"
SOURCE = "Art Institute of Chicago"

with open(META_FILE, encoding="utf-8") as f:
    records = json.load(f)

conn = get_connection()
cur = conn.cursor()

for r in records:
    cur.execute("""
        INSERT INTO posters (source_id, title, primary_genre, image_path, source)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (source_id) DO UPDATE SET
            title = EXCLUDED.title,
            primary_genre = EXCLUDED.primary_genre,
            image_path = EXCLUDED.image_path
    """, (r["source_id"], r["title"], r["category"], r["image_path"], SOURCE))

conn.commit()

cur.execute("SELECT primary_genre, COUNT(*) FROM posters GROUP BY primary_genre ORDER BY 1")
print("Aktarılan toplam:", len(records))
for category, count in cur.fetchall():
    print(f" - {category}: {count}")

cur.close()
conn.close()