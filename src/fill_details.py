import time

import requests

from db import get_connection

conn = get_connection()
cur = conn.cursor()

session = requests.Session()
session.headers.update({"AIC-User-Agent": "PosterArchive course project"})


cur.execute("""SELECT poster_id, source_id FROM posters
               WHERE source = 'Art Institute of Chicago' AND date_display IS NULL""")
rows = cur.fetchall()
print("Güncellenecek eser:", len(rows))

ok = 0
for poster_id, source_id in rows:
    art_id = source_id.split("_")[-1]
    try:
        r = session.get(
            f"https://api.artic.edu/api/v1/artworks/{art_id}",
            params={"fields": "id,artist_display,date_display,medium_display"},
            timeout=30)
        r.raise_for_status()
        d = r.json()["data"]
        cur.execute("""UPDATE posters SET artist=%s, date_display=%s, medium=%s, source_url=%s
                       WHERE poster_id=%s""",
                    (d.get("artist_display"), d.get("date_display"),
                     d.get("medium_display"),
                     f"https://www.artic.edu/artworks/{art_id}", poster_id))
        conn.commit()
        ok += 1
        if ok % 50 == 0:
            print(f"{ok}/{len(rows)}")
        time.sleep(0.6)
    except Exception as error:
        conn.rollback()
        print(f"Atlandı ({source_id}): {error}")
        time.sleep(5)

cur.close()
conn.close()
print("Bitti. Güncellenen eser:", ok)