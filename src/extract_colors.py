import cv2
import numpy as np
from psycopg2.extras import Json
from sklearn.cluster import KMeans

from db import get_connection, resolve_path

PALETTE_SIZE = 8

conn = get_connection()
cur = conn.cursor()

cur.execute("SELECT poster_id, image_path FROM posters ORDER BY poster_id")
rows = cur.fetchall()
print("İşlenecek görsel:", len(rows))

ok = 0
fail = 0

for poster_id, image_path in rows:
    try:
        bgr = cv2.imread(str(resolve_path(image_path)))
        if bgr is None:
            raise ValueError("görsel okunamadı")

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        brightness = float(np.mean(gray))
        contrast = float(np.std(gray))
        saturation = float(np.mean(hsv[:, :, 1]))

        r = rgb[:, :, 0].astype(float)
        g = rgb[:, :, 1].astype(float)
        b = rgb[:, :, 2].astype(float)
        rg = r - g
        yb = 0.5 * (r + g) - b
        colorfulness = float(
            np.sqrt(np.std(rg) ** 2 + np.std(yb) ** 2)
            + 0.3 * np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2)
        )

        cur.execute("""
            INSERT INTO poster_features
                (poster_id, brightness, contrast, saturation, colorfulness, feature_vector)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (poster_id) DO UPDATE SET
                brightness = EXCLUDED.brightness,
                contrast = EXCLUDED.contrast,
                saturation = EXCLUDED.saturation,
                colorfulness = EXCLUDED.colorfulness,
                feature_vector = EXCLUDED.feature_vector
        """, (poster_id, brightness, contrast, saturation, colorfulness,
              Json({"brightness": brightness, "contrast": contrast,
                    "saturation": saturation, "colorfulness": colorfulness})))


        small = cv2.resize(rgb, (150, 150)).reshape(-1, 3)
        km = KMeans(n_clusters=PALETTE_SIZE, random_state=42, n_init=3)
        labels = km.fit_predict(small)
        shares = np.bincount(labels, minlength=PALETTE_SIZE) / len(labels)
        colors = np.clip(np.rint(km.cluster_centers_), 0, 255).astype(int)

        cur.execute("DELETE FROM palette_colors WHERE poster_id = %s", (poster_id,))
        for rank, idx in enumerate(np.argsort(shares)[::-1], start=1):
            red, green, blue = colors[idx]
            cur.execute("""
                INSERT INTO palette_colors (poster_id, hex_code, proportion, color_rank)
                VALUES (%s, %s, %s, %s)
            """, (poster_id, "#{:02X}{:02X}{:02X}".format(red, green, blue),
                  float(shares[idx]), rank))

        conn.commit()
        ok += 1
        if ok % 50 == 0:
            print(f"{ok}/{len(rows)} işlendi")

    except Exception as error:
        conn.rollback()
        fail += 1
        print(f"Hata (id {poster_id}): {error}")

cur.close()
conn.close()
print(f"\nBitti. Başarılı: {ok} | Başarısız: {fail}")