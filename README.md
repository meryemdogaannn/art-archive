# Art Archive

Resim, fotoğraf ve grafik tasarım koleksiyonunu inceleyen bir web uygulaması. Bir görsel seçilir ya da yüklenir; uygulama renk paletini çıkarır, benzer görselleri önerir ve yüklenen görselin kategorisini tahmin eder.

Veritabanı ve dağıtık sistemler dersi projesidir. Sistem tek makinede, iki Docker konteyneri (veritabanı ve uygulama) olarak çalışır.

## Mimari

- **PostgreSQL**: tüm veri (görsel bilgileri, renkler, vektörler, tahminler, metrikler) burada tutulur.
- **Görsel özellikler** (OpenCV): her görselden parlaklık, kontrast, doygunluk, renklilik, kenar yoğunluğu ve renk histogramlarından oluşan 26 sayılık bir vektör çıkarılır. Vektörler `poster_features` tablosunda JSONB olarak saklanır.
- **Logistic Regression**: bu özelliklerle kategori tahmini yapar. Sonuçlar `predictions` ve `model_metrics` tablolarına yazılır.
- **kNN**: her görsel için en benzer 5 görseli bulur, `similarity_results` tablosuna yazar.
- **Streamlit**: web arayüzü. Veriyi doğrudan PostgreSQL'den okur.
- **Docker Compose**: veritabanı ve uygulamayı tek komutla ayağa kaldırır.

## Veri

Art Institute of Chicago açık API'sinden alınan, kamu malı (public domain) 600 görsel:

| Kategori | Adet |
|---|---|
| Paintings | 200 |
| Photographs | 200 |
| Graphic Design & Prints | 200 |

## Docker

Gereken tek şey [Docker Desktop](https://www.docker.com/products/docker-desktop/).

```bash
git clone https://github.com/meryemdogaannn/art-archive.git
cd art-archive
docker compose up --build

Durdurmak için `Ctrl + C`, veriyi sıfırlamak için `docker compose down -v`.
```

Sonra tarayıcıda `http://localhost:8501` adresini aç.


## Veritabanı tabloları

| Tablo | Amaç |
|---|---|
| `posters` | Görsel bilgileri: başlık, sanatçı, tarih, teknik, kategori, kaynak |
| `poster_features` | Parlaklık, kontrast, doygunluk, renklilik ve özellik vektörü (JSONB) |
| `palette_colors` | Her görselin 8 renkli paleti |
| `similarity_results` | Her görsel için en benzer 5 görsel |
| `predictions` | Model tahminleri (train/test işaretli) |
| `model_metrics` | Accuracy, precision, recall, F1, confusion matrix |

Şema: `db/schema.sql`. İndeksler: kategoriye göre arama, palet sırası ve benzerlik sorguları için.

## Model sonuçları

Logistic Regression, elle çıkarılmış görsel özellikler üzerinde. %75 eğitim (450), %25 test (150), 3 sınıf:

- Accuracy: **0.847**
- Precision / Recall / F1 (macro): **0.846 / 0.847 / 0.846**
- Rastgele tahmin (baseline): 0.333
- Önerilen görsellerin %74.1'i aynı kategoriden (rastgele öneride yaklaşık %33)

Detaylı tablolar uygulamadaki **Model Performance** sayfasında.

## Sıfırdan kurulum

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