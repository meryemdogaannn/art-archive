import json
import time

import requests
from db import PROJECT_ROOT

PER_CATEGORY = 200


CATEGORIES = {
    "painting": "Painting",
    "photo": "Photograph",
    "graphic_design": "Print",
}

SEARCH_URL = "https://api.artic.edu/api/v1/artworks/search"
HEADERS = {"AIC-User-Agent": "PosterArchive course project"}
IIIF = "https://www.artic.edu/iiif/2"

session = requests.Session()
session.headers.update(HEADERS)

records = []

for category, artic_type in CATEGORIES.items():
    out_dir = PROJECT_ROOT / "dataset" / category
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {category} ({artic_type}) ===")

    body = {
        "query": {"bool": {"must": [
            {"term": {"is_public_domain": True}},
            {"term": {"artwork_type_title.keyword": artic_type}},
            {"exists": {"field": "image_id"}},
        ]}},
        "fields": ["id", "title", "artist_display", "image_id"],
        "limit": 100,
    }

    count = 0
    page = 1
    while count < PER_CATEGORY and page <= 5:
        body["page"] = page
        try:
            r = session.post(SEARCH_URL, json=body, timeout=30)
            r.raise_for_status()
            items = r.json().get("data", [])
        except Exception as error:
            print("Arama hatası:", error)
            break
        if not items:
            break

        for item in items:
            if count >= PER_CATEGORY:
                break
            try:
                url = f"{IIIF}/{item['image_id']}/full/600,/0/default.jpg"
                img = session.get(url, timeout=30)
                img.raise_for_status()
                filename = f"{category}_{item['id']}.jpg"
                (out_dir / filename).write_bytes(img.content)

                records.append({
                    "source_id": f"{category}_{item['id']}",
                    "title": item.get("title") or "Untitled",
                    "artist": item.get("artist_display"),
                    "category": category,
                    "image_path": f"dataset/{category}/{filename}",
                })
                count += 1
                print(f"{count}/{PER_CATEGORY}: {item.get('title')}")
                time.sleep(0.1)
            except Exception as error:
                print(f"{item.get('id')} atlandı: {error}")
        page += 1

    print(f"{category}: {count} görsel indirildi.")

with open(PROJECT_ROOT / "dataset" / "chicago_meta.json", "w", encoding="utf-8") as f:
    json.dump(records, f, ensure_ascii=False, indent=2)

print("\nBitti. Toplam:", len(records))