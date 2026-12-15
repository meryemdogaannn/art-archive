CREATE TABLE IF NOT EXISTS posters (
    poster_id     SERIAL PRIMARY KEY,
    source_id     TEXT UNIQUE,
    title         TEXT NOT NULL,
    primary_genre TEXT,
    image_path    TEXT NOT NULL,
    source        TEXT DEFAULT 'Art Institute of Chicago',
    artist        TEXT,
    date_display  TEXT,
    medium        TEXT,
    source_url    TEXT
);


CREATE TABLE IF NOT EXISTS poster_features (
    poster_id      INT PRIMARY KEY REFERENCES posters(poster_id) ON DELETE CASCADE,
    brightness     DOUBLE PRECISION,
    contrast       DOUBLE PRECISION,
    saturation     DOUBLE PRECISION,
    colorfulness   DOUBLE PRECISION,
    feature_vector JSONB
);

CREATE TABLE IF NOT EXISTS palette_colors (
    id         SERIAL PRIMARY KEY,
    poster_id  INT REFERENCES posters(poster_id) ON DELETE CASCADE,
    hex_code   VARCHAR(7),
    proportion DOUBLE PRECISION,
    color_rank SMALLINT
);

CREATE TABLE IF NOT EXISTS poster_embeddings (
    poster_id  INT PRIMARY KEY REFERENCES posters(poster_id) ON DELETE CASCADE,
    model_name TEXT NOT NULL,
    embedding  JSONB NOT NULL,
    created_at TIMESTAMP DEFAULT now()
);

CREATE TABLE IF NOT EXISTS similarity_results (
    id                SERIAL PRIMARY KEY,
    query_poster_id   INT REFERENCES posters(poster_id) ON DELETE CASCADE,
    similar_poster_id INT REFERENCES posters(poster_id) ON DELETE CASCADE,
    distance          DOUBLE PRECISION,
    similarity_rank   SMALLINT
);

CREATE TABLE IF NOT EXISTS predictions (
    poster_id       INT NOT NULL REFERENCES posters(poster_id) ON DELETE CASCADE,
    model_name      TEXT NOT NULL,
    true_genre      TEXT,
    predicted_genre TEXT,
    confidence      DOUBLE PRECISION,
    is_test         BOOLEAN,
    created_at      TIMESTAMP DEFAULT now(),
    PRIMARY KEY (poster_id, model_name)
);

CREATE TABLE IF NOT EXISTS model_metrics (
    id           SERIAL PRIMARY KEY,
    model_name   TEXT,
    metric_name  TEXT,
    metric_value DOUBLE PRECISION,
    details      JSONB,
    created_at   TIMESTAMP DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_posters_genre ON posters(primary_genre);
CREATE INDEX IF NOT EXISTS idx_palette_poster ON palette_colors(poster_id, color_rank);
CREATE INDEX IF NOT EXISTS idx_sim_query ON similarity_results(query_poster_id, similarity_rank);