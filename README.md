# Art Archive

Resim, fotoğraf ve grafik tasarım koleksiyonunu inceleyen bir web uygulaması. Bir görsel seçilir ya da yüklenir; uygulama renk paletini çıkarır (Aseprite için `.gpl` olarak indirilebilir), benzer görselleri önerir ve yüklenen görselin kategorisini tahmin eder.

Veritabanı ve dağıtık sistemler dersi projesidir. Sistem tek makinede, iki Docker konteyneri (veritabanı ve uygulama) olarak çalışır.

## Mimari

- **PostgreSQL**: tüm veri (görsel bilgileri, renkler, vektörler, tahminler, metrikler) burada tutulur.
- **CLIP** (`openai/clip-vit-base-patch32`): her görseli 512 sayılık bir vektöre çevirir. Vektörler `poster_embeddings` tablosunda JSONB olarak saklanır.
- **Logistic Regression**: CLIP vektörleriyle kategori tahmini yapar. Sonuçlar `predictions` ve `model_metrics` tablolarına yazılır.
- **kNN (cosine)**: her görsel için en benzer 5 görseli bulur, `similarity_results` tablosuna yazar.
- **Streamlit**: web arayüzü. Veriyi doğrudan PostgreSQL'den okur.
- **Docker Compose**: veritabanı ve uygulamayı tek komutla ayağa kaldırır.

## Veri

Art Institute of Chicago açık API'sinden alınan, kamu malı (public domain) 600 görsel:

| Kategori | Adet |
|---|---|
| Paintings | 200 |
| Photographs | 200 |
| Graphic Design & Prints | 200 |

## Hızlı başlangıç (Docker)

Gereken tek şey [Docker Desktop](https://www.docker.com/products/docker-desktop/).

```bash
git clone https://github.com/meryemdogaannn/art-archive.git
cd art-archive
docker compose up --build
```

Sonra tarayıcıda `http://localhost:8501` adresini aç.

- İlk çalıştırmada veritabanı `db/backup.sql` dosyasından otomatik doldurulur, ayrıca bir şey çalıştırmak gerekmez.
- Kendi görselini yüklediğinde CLIP modeli ilk kullanımda internetten indirilir, bu yüzden ilk analiz biraz sürebilir.
- Veritabanı portu bilgisayarında `5433` olarak açılır (kullanıcı: `postgres`, şifre: `postgres`, veritabanı: `poster_db`).
- Durdurmak için `Ctrl + C`. Veriyi tamamen sıfırlamak için `docker compose down -v`.

## Veritabanı tabloları

| Tablo | Amaç |
|---|---|
| `posters` | Görsel bilgileri: başlık, sanatçı, tarih, teknik, kategori, kaynak |
| `poster_features` | Parlaklık, kontrast, doygunluk, renklilik |
| `palette_colors` | Her görselin 8 renkli paleti |
| `poster_embeddings` | CLIP vektörleri (JSONB) |
| `similarity_results` | Her görsel için en benzer 5 görsel |
| `predictions` | Model tahminleri (train/test işaretli) |
| `model_metrics` | Accuracy, precision, recall, F1, confusion matrix |

Şema: `db/schema.sql`. İndeksler: kategoriye göre arama, palet sırası ve benzerlik sorguları için.

## Model sonuçları

Logistic Regression, CLIP vektörleri üzerinde. %75 eğitim (450), %25 test (150), 3 sınıf:

- Accuracy / Precision / Recall / F1 (macro): yaklaşık **0.987**
- Rastgele tahmin (baseline): 0.333
- Önerilen görsellerin %89.7'si aynı kategoriden

Detaylı tablolar uygulamadaki **Model Performance** sayfasında.

## Sıfırdan kurulum (Docker olmadan)

PostgreSQL ve Python 3.12+ gerekir.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Veri hattını sırayla çalıştır (proje ana klasöründen):

```bash
python src/create_database.py
python src/create_tables.py
python src/download_chicago.py
python src/import_data.py
python src/fill_details.py
python src/extract_colors.py
python src/extract_clip.py
python src/find_similar.py
python src/train_classifier.py
streamlit run app.py
```

Bağlantı ayarları ortam değişkenleriyle verilebilir: `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`.

## Klasör yapısı

```
app.py                      Streamlit ana sayfa
pages/1_Model_Performance.py Model sonuçları sayfası
src/                        Veri hattı betikleri
db/schema.sql               Tablo tanımları
db/backup.sql               Hazır veritabanı yedeği (Docker bunu yükler)
dataset/                    Görseller ve meta veri
Dockerfile, docker-compose.yml
```

## Görsel kaynağı

Görseller [Art Institute of Chicago](https://www.artic.edu/open-access) açık erişim API'sinden alınmıştır (kamu malı).