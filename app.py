import colorsys
import io
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression

sys.path.append(str(Path(__file__).resolve().parent / "src"))
from db import get_connection, resolve_path

st.set_page_config(page_title="Art Archive", page_icon="🎨", layout="wide")

CATEGORIES = {
    "painting": "Paintings",
    "photo": "Photographs",
    "graphic_design": "Graphic Design & Prints",
}
PAGE_SIZE = 12

st.markdown(
    "<style>"
    ".brand{font-family:Georgia,serif;font-size:26px;letter-spacing:3px;}"
    ".hero{font-family:Georgia,serif;font-size:42px;margin:10px 0 4px 0;}"
    ".subtle{opacity:.65;font-size:13px;letter-spacing:1px;}"
    ".ptable{width:100%;border-collapse:collapse;margin-top:10px;}"
    ".ptable th{text-align:left;opacity:.65;font-size:12px;letter-spacing:1px;padding:6px 8px;"
    "border-bottom:1px solid rgba(128,128,128,.35);}"
    ".ptable td{padding:6px 8px;border-bottom:1px solid rgba(128,128,128,.35);font-size:14px;}"
    ".sw{width:46px;height:26px;border-radius:5px;border:1px solid rgba(128,128,128,.5);}"
    "</style>",
    unsafe_allow_html=True,
)



# VERİTABANI

def run(sql, params=None):
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(sql, params)
        return cur.fetchall()
    finally:
        conn.close()


@st.cache_data(ttl=600)
def list_items(category):
    return run("SELECT poster_id, title, image_path FROM posters "
               "WHERE primary_genre = %s ORDER BY poster_id", (category,))


@st.cache_data(ttl=600)
def get_item(pid):
    return run("""SELECT poster_id, title, image_path, primary_genre,
                         artist, date_display, medium, source, source_url
                  FROM posters WHERE poster_id = %s""", (pid,))[0]


@st.cache_data(ttl=600)
def stored_palette(pid):
    rows = run("SELECT hex_code, proportion FROM palette_colors "
               "WHERE poster_id = %s ORDER BY color_rank", (pid,))
    return [(h, float(p)) for h, p in rows]


@st.cache_data(ttl=600)
def stored_features(pid):
    rows = run("SELECT brightness, contrast, saturation, colorfulness "
               "FROM poster_features WHERE poster_id = %s", (pid,))
    return rows[0] if rows else None


@st.cache_data(ttl=600)
def similar_of(pid):
    return run("""SELECT p.poster_id, p.title, p.image_path, p.primary_genre
                  FROM similarity_results s JOIN posters p ON p.poster_id = s.similar_poster_id
                  WHERE s.query_poster_id = %s ORDER BY s.similarity_rank""", (pid,))


@st.cache_resource
def load_index():
    rows = run("""SELECT p.poster_id, p.title, p.image_path, p.primary_genre, e.embedding
                  FROM posters p JOIN poster_embeddings e ON e.poster_id = p.poster_id
                  ORDER BY p.poster_id""")
    meta = [r[:4] for r in rows]
    X = np.array([r[4] for r in rows], dtype=np.float32)
    clf = LogisticRegression(max_iter=2000).fit(X, [m[3] for m in meta])
    return meta, X, clf


@st.cache_resource
def load_clip():
    from transformers import CLIPModel, CLIPProcessor
    name = "openai/clip-vit-base-patch32"
    return CLIPProcessor.from_pretrained(name), CLIPModel.from_pretrained(name).eval()


@st.cache_data(show_spinner="Analyzing your image...")
def upload_embedding(data: bytes):
    import torch
    processor, model = load_clip()
    img = Image.open(io.BytesIO(data)).convert("RGB")
    inputs = processor(images=[img], return_tensors="pt")
    with torch.no_grad():
        out = model.get_image_features(**inputs)
        if not isinstance(out, torch.Tensor):
            out = out.pooler_output
        out = torch.nn.functional.normalize(out, p=2, dim=-1)
    return out[0].tolist()



# GÖRSEL / PALET YARDIMCILARI

@st.cache_data(show_spinner=False)
def thumb(path):
    im = Image.open(resolve_path(path)).convert("RGB")
    return ImageOps.fit(im, (400, 300))


def full_image(path):
    return Image.open(resolve_path(path)).convert("RGB")


def compute_palette(rgb, size):
    small = cv2.resize(rgb, (150, 150)).reshape(-1, 3)
    km = KMeans(n_clusters=size, random_state=42, n_init=3)
    labels = km.fit_predict(small)
    shares = np.bincount(labels, minlength=size) / len(labels)
    colors = np.clip(np.rint(km.cluster_centers_), 0, 255).astype(int)
    out = []
    for idx in np.argsort(shares)[::-1]:
        r, g, b = colors[idx]
        out.append(("#{:02X}{:02X}{:02X}".format(r, g, b), float(shares[idx])))
    return out


def compute_features(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    r, g, b = [rgb[:, :, i].astype(float) for i in range(3)]
    rg, yb = r - g, 0.5 * (r + g) - b
    colorfulness = (np.sqrt(np.std(rg) ** 2 + np.std(yb) ** 2)
                    + 0.3 * np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2))
    return (float(np.mean(gray)), float(np.std(gray)),
            float(np.mean(hsv[:, :, 1])), float(colorfulness))


def hex_to_rgb(h):
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def show_palette(colors, name, key):
    strip = "".join(f'<div style="flex:{max(s, 0.01)};background:{h}"></div>' for h, s in colors)
    st.markdown('<div style="display:flex;height:64px;border-radius:8px;overflow:hidden;'
                f'border:1px solid rgba(128,128,128,.5)">{strip}</div>', unsafe_allow_html=True)

    rows = ""
    for i, (hx, share) in enumerate(colors, 1):
        r, g, b = hex_to_rgb(hx)
        h, l, s = colorsys.rgb_to_hls(r / 255, g / 255, b / 255)
        rows += (f'<tr><td>{i}</td><td><div class="sw" style="background:{hx}"></div></td>'
                 f'<td><code>{hx}</code></td><td>{r}, {g}, {b}</td>'
                 f'<td>{round(h * 360)}°, {round(s * 100)}%, {round(l * 100)}%</td>'
                 f'<td>{share * 100:.1f}%</td></tr>')
    st.markdown('<table class="ptable"><tr><th>#</th><th>COLOR</th><th>HEX</th><th>RGB</th>'
                f'<th>HSL</th><th>SHARE</th></tr>{rows}</table>', unsafe_allow_html=True)

    slug = "".join(c if c.isalnum() else "_" for c in name)[:40] or "palette"
    gpl = "GIMP Palette\nName: " + slug + "\n#\n" + "\n".join(
        f"{hex_to_rgb(hx)[0]:3d} {hex_to_rgb(hx)[1]:3d} {hex_to_rgb(hx)[2]:3d} {hx}"
        for hx, _ in colors) + "\n"
    st.download_button("⬇ Download palette", gpl, f"{slug}.gpl",
                       "text/plain", key=f"{key}_gpl")


def show_features(values):
    m = st.columns(4)
    for col, label, v in zip(m, ["Brightness", "Contrast", "Saturation", "Colorfulness"], values):
        col.metric(label, f"{v:.2f}")


def show_cards(items, title, selectable=False):
    st.markdown(f"### {title}")
    cols = st.columns(5)
    for col, (pid, t, path, cat) in zip(cols, items):
        with col:
            st.image(thumb(path), width="stretch")
            st.markdown(f"**{t[:50]}**")
            st.caption(CATEGORIES.get(cat, cat))
            if selectable and st.button("View palette", key=f"rel_{pid}", width="stretch"):
                st.session_state["selected_id"] = pid
                st.session_state["browse_category"] = cat
                st.rerun()


def show_grid(items, prefix):
    cols = st.columns(4)
    for i, (pid, title, path, cat) in enumerate(items):
        with cols[i % 4]:
            with st.container(border=True):
                st.image(thumb(path), width="stretch")
                st.caption(f"{title[:60]}  ·  {CATEGORIES.get(cat, cat)}")
                chosen = st.session_state.get("selected_id") == pid
                if st.button("✓ Selected" if chosen else "Select", key=f"{prefix}_{pid}",
                             disabled=chosen, width="stretch"):
                    st.session_state["selected_id"] = pid
                    st.rerun()


def show_analysis(selected):
    pid, title, path, cat, artist, date_display, medium, source, source_url = get_item(selected)
    st.markdown("## Image Analysis")
    left, right = st.columns([1, 1.4])
    with left:
        st.subheader(title)
        st.caption(CATEGORIES.get(cat, cat))
        st.image(full_image(path), width="stretch")
    with right:
        st.subheader("About this image")
        info = [("Artist", artist), ("Date", date_display), ("Medium", medium),
                ("Category", CATEGORIES.get(cat, cat)), ("Source", source)]
        for label, value in info:
            if value:
                st.markdown(f"**{label}**  \n{value}")
        if source_url:
            st.markdown(f"[View original source ↗]({source_url})")

        with st.expander("Color palette", expanded=False):
            size = st.slider("Number of colors", 4, 32, 8, key="size_db")
            if size == 8 and stored_palette(pid):
                colors = stored_palette(pid)
            else:
                colors = compute_palette(np.array(full_image(path)), size)
            show_palette(colors, title, key="db")

    feats = stored_features(pid)
    if feats:
        st.divider()
        st.markdown("## Visual Properties")
        show_features(feats)

    sim = similar_of(pid)
    if sim:
        st.divider()
        show_cards(sim, "Visually Related Images", selectable=True)



# ÜST BÖLÜM

st.markdown('<div class="brand">◈ ART ARCHIVE</div>', unsafe_allow_html=True)
st.markdown('<div class="subtle">VISUAL COLLECTION / 2026</div>', unsafe_allow_html=True)
st.markdown('<div class="hero">Discover Visual Worlds.</div>', unsafe_allow_html=True)
st.markdown('<div class="subtle">Explore images through color, composition and visual similarity.</div>',
            unsafe_allow_html=True)
st.divider()

MODES = ["Browse the collection", "Upload my own image"]
mode = st.radio("How would you like to start?", MODES, horizontal=True)


# MOD 1: KOLEKSİYON

if mode == MODES[0]:
    if "browse_category" in st.session_state:
        st.session_state["cat_radio"] = st.session_state.pop("browse_category")
    category = st.radio("What kind of images are you looking for?", list(CATEGORIES),
                        format_func=CATEGORIES.get, horizontal=True, key="cat_radio")
    items = list_items(category)
    if not items:
        st.warning("No images in this category yet.")
        st.stop()

    page_key = f"page_{category}"
    pages = max(1, -(-len(items) // PAGE_SIZE))
    page = min(st.session_state.get(page_key, 0), pages - 1)

    nav = st.columns([1, 2, 1])
    with nav[0]:
        if st.button("← Previous", disabled=page == 0, key="prev"):
            st.session_state[page_key] = page - 1
            st.rerun()
    with nav[1]:
        st.markdown(f"<p style='text-align:center;padding-top:6px'>Page <b>{page + 1}</b> / {pages}"
                    f" &nbsp;·&nbsp; {len(items)} images</p>", unsafe_allow_html=True)
    with nav[2]:
        if st.button("Next →", disabled=page >= pages - 1, key="next"):
            st.session_state[page_key] = page + 1
            st.rerun()

    page_items = [(pid, t, p, category)
                  for pid, t, p in items[page * PAGE_SIZE:(page + 1) * PAGE_SIZE]]
    show_grid(page_items, "sel")

    selected = st.session_state.get("selected_id")
    if selected is None:
        st.info("Select an image above to see its details and color palette.")
        st.stop()
    st.divider()
    show_analysis(selected)


# MOD 2: KENDİ GÖRSELİN

else:
    file = st.file_uploader("Upload an image (JPG, PNG or WEBP)", type=["jpg", "jpeg", "png", "webp"])
    if file is None:
        st.info("Upload an image to extract its palette and find similar images.")
        st.stop()

    data = file.getvalue()
    img = Image.open(io.BytesIO(data)).convert("RGB")
    img.thumbnail((900, 900))
    rgb = np.array(img)

    st.markdown("## Image Analysis")
    left, right = st.columns([1, 1.4])
    with left:
        st.subheader(file.name)
        st.image(img, width="stretch")
    with right:
        st.subheader("Color Palette")
        size = st.slider("Number of colors", 4, 32, 8, key="size_up")
        show_palette(compute_palette(rgb, size), Path(file.name).stem, key="up")

    st.divider()
    st.markdown("## Visual Properties")
    show_features(compute_features(rgb))

    meta, X, clf = load_index()
    emb = np.array(upload_embedding(data), dtype=np.float32)

    proba = clf.predict_proba(emb.reshape(1, -1))[0]
    best = int(np.argmax(proba))
    st.divider()
    st.markdown("## Predicted Category")
    c = st.columns(2)
    c[0].metric("Most likely", CATEGORIES.get(clf.classes_[best], clf.classes_[best]))
    c[1].metric("Confidence", f"{proba[best] * 100:.1f}%")

    top5 = np.argsort(X @ emb)[::-1][:5]
    st.divider()
    show_cards([meta[i] for i in top5], "Similar Images in the Collection")