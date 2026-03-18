"""
╔══════════════════════════════════════════════════════════════════╗
║  CineMatch — Content-Based Movie Recommendation System           ║
║  Dataset  : TMDB 5000 Movies (or your own CSV)                   ║
║  ML Model : TF-IDF + Cosine Similarity                           ║
║  Posters  : TMDB API (free key at themoviedb.org)                ║
║  Run      : streamlit run app.py                                 ║
╚══════════════════════════════════════════════════════════════════╝
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import re
import os
import json
import requests
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import plotly.graph_objects as go

# ─── PAGE CONFIG ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CineMatch · Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CUSTOM CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,600;0,700;1,600&family=JetBrains+Mono:wght@400;600&display=swap');

  html, body, [class*="css"] { background-color: #07070f !important; color: #e0d8c8 !important; }
  .stApp { background: #07070f; }

  .brand-header { display:flex; align-items:center; gap:16px; padding:18px 0 10px; border-bottom:1px solid #141420; margin-bottom:24px; }
  .brand-icon { width:46px; height:46px; border-radius:50%; background:radial-gradient(circle,#f5c518,#b8940a); display:flex; align-items:center; justify-content:center; font-size:22px; box-shadow:0 0 24px #f5c51840; flex-shrink:0; }
  .brand-title { font-family:'Playfair Display',Georgia,serif; font-size:clamp(24px,3vw,38px); font-weight:700; color:#f8f0e0; margin:0; line-height:1.1; }
  .brand-sub { font-family:'JetBrains Mono',monospace; font-size:11px; color:#4a4438; letter-spacing:2px; text-transform:uppercase; margin-top:3px; }

  .stTextInput > div > div > input { background:#0e0e1c !important; border:1px solid #2a2a3a !important; border-radius:10px !important; color:#f0e8d8 !important; font-size:16px !important; padding:14px 18px !important; }
  .stTextInput > div > div > input:focus { border-color:#f5c518 !important; box-shadow:0 0 20px #f5c51820 !important; }

  .stTabs [data-baseweb="tab-list"] { background:#0a0a16 !important; gap:4px !important; padding:4px !important; border-radius:10px !important; border:1px solid #141420 !important; }
  .stTabs [data-baseweb="tab"] { background:transparent !important; color:#5a5448 !important; font-family:'JetBrains Mono',monospace !important; font-size:12px !important; letter-spacing:1px !important; border-radius:7px !important; padding:8px 18px !important; }
  .stTabs [aria-selected="true"] { background:#f5c518 !important; color:#07070f !important; font-weight:700 !important; }

  .poster-card { background:#0a0a18; border:1px solid #161624; border-radius:14px; overflow:hidden; transition:border-color 0.2s,transform 0.2s; position:relative; height:100%; }
  .poster-card:hover { border-color:rgba(245,197,24,0.4); transform:translateY(-3px); box-shadow:0 12px 32px rgba(0,0,0,0.5); }
  .poster-img { width:100%; aspect-ratio:2/3; object-fit:cover; display:block; }
  .poster-placeholder { width:100%; aspect-ratio:2/3; display:flex; flex-direction:column; align-items:center; justify-content:center; }
  .poster-info { padding:12px 14px 14px; }
  .poster-title { font-family:'Playfair Display',Georgia,serif; font-size:14px; font-weight:700; color:#f8f0e0; line-height:1.3; margin:0 0 4px; display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden; }
  .poster-meta { font-family:'JetBrains Mono',monospace; font-size:10px; color:#3a3830; margin-bottom:7px; }
  .rank-badge-card { position:absolute; top:10px; left:10px; font-family:'JetBrains Mono',monospace; font-size:10px; font-weight:700; background:rgba(0,0,0,0.85); color:#f5c518; padding:3px 9px; border-radius:4px; border:1px solid #f5c51840; }
  .score-badge { position:absolute; top:10px; right:10px; font-family:'JetBrains Mono',monospace; font-size:11px; font-weight:700; background:rgba(0,0,0,0.85); color:#f5c518; padding:3px 9px; border-radius:6px; border:1px solid #f5c51840; }

  .selected-panel { background:#0d0d1e; border-radius:16px; overflow:hidden; margin-bottom:28px; }
  .selected-title { font-family:'Playfair Display',Georgia,serif; font-size:clamp(20px,3vw,30px); font-weight:700; color:#f8f0e0; line-height:1.2; margin:0 0 6px; }
  .tagline-txt { font-style:italic; color:#6a6048; font-size:14px; margin:4px 0 10px; }
  .overview-text { font-size:13px; color:#9a9088; line-height:1.65; margin:0 0 12px; border-left:3px solid #f5c51840; padding-left:12px; }

  .chip { display:inline-block; font-family:'JetBrains Mono',monospace; font-size:10px; padding:2px 9px; border-radius:20px; margin:2px; white-space:nowrap; }
  .kw-chip { display:inline-block; font-family:'JetBrains Mono',monospace; font-size:10px; padding:2px 8px; border-radius:4px; margin:2px; background:#141420; color:#5a5868; border:1px solid #1e1e2c; }

  .stat-card { background:#0a0a18; border-radius:12px; padding:18px 16px; border:1px solid #141420; text-align:center; }
  .stat-value { font-family:'JetBrains Mono',monospace; font-size:28px; font-weight:700; color:#f5c518; line-height:1; }
  .stat-label { font-family:'JetBrains Mono',monospace; font-size:10px; color:#4a4438; letter-spacing:2px; margin-top:6px; }

  [data-testid="stSidebar"] { background:#09091a !important; border-right:1px solid #131320 !important; }
  [data-testid="metric-container"] { background:#0a0a18; border-radius:10px; padding:14px; border:1px solid #141420; }
  [data-testid="metric-container"] label { color:#5a5448 !important; }
  [data-testid="metric-container"] [data-testid="stMetricValue"] { color:#f5c518 !important; font-family:'JetBrains Mono',monospace !important; }

  .stButton > button { background:#f5c518 !important; color:#07070f !important; border:none !important; border-radius:8px !important; font-family:'JetBrains Mono',monospace !important; font-size:12px !important; font-weight:700 !important; letter-spacing:1px !important; padding:10px 22px !important; }
  .stButton > button:hover { opacity:0.88 !important; }

  .stSelectbox > div > div { background:#0e0e1c !important; border:1px solid #1e1e2e !important; border-radius:8px !important; color:#e0d8c8 !important; }

  .api-info-box { background:#0d0d1e; border:1px solid #f5c51830; border-radius:10px; padding:12px 14px; font-family:'JetBrains Mono',monospace; font-size:11px; color:#6a6048; margin-bottom:12px; line-height:1.6; }

  #MainMenu, footer, header { visibility:hidden; }
  ::-webkit-scrollbar { width:5px; background:#07070f; }
  ::-webkit-scrollbar-thumb { background:#1e1e2e; border-radius:3px; }

  /* ── CHATBOT ── */
  .chat-bubble-bot { background:#0d0d1e; border:1px solid #1e1e2e; border-radius:0 16px 16px 16px; padding:14px 16px; font-size:13px; line-height:1.7; color:#e0d8c8; margin-bottom:4px; }
  .chat-bubble-user { background:#f5c518; color:#07070f; border-radius:16px 0 16px 16px; padding:12px 16px; font-size:13px; font-weight:600; margin-bottom:4px; }
  .chat-genre-pill { display:inline-block; padding:3px 12px; border-radius:20px; font-family:"JetBrains Mono",monospace; font-size:11px; font-weight:700; margin:3px 2px; }
  .chat-rec-item { background:#0a0a18; border:1px solid #1a1a28; border-radius:10px; padding:10px 14px; margin:6px 0; border-left:3px solid #f5c51860; }
  .chat-rec-title { font-family:"Playfair Display",Georgia,serif; font-size:14px; font-weight:700; color:#f8f0e0; margin-bottom:2px; }
  .chat-rec-meta { font-family:"JetBrains Mono",monospace; font-size:10px; color:#4a4438; }
</style>
""", unsafe_allow_html=True)

# ─── CONSTANTS ───────────────────────────────────────────────────────────────
GENRE_COLORS = {
    "Action":"#e8612a","Adventure":"#18b89a","Animation":"#f5c518",
    "Comedy":"#f0a020","Crime":"#c0392b","Documentary":"#7ecba1",
    "Drama":"#c8a84b","Family":"#2ecc71","Fantasy":"#6c5ce7",
    "History":"#8d8068","Horror":"#9b1b30","Music":"#1db954",
    "Mystery":"#8e44ad","Romance":"#e91e8c","Science Fiction":"#0984e3",
    "Thriller":"#7d3c98","War":"#c0392b","Western":"#b7950b",
}
DATA_DIR = Path(__file__).parent

def gc(g): return GENRE_COLORS.get(g, "#888888")


# ─── POSTER FETCHING (TMDB API) ─────────────────────────────────────────────
TMDB_API_KEY   = "c6aa70606594b4e0b715d05ee0d1db6e"
TMDB_API_TOKEN = "eyJhbGciOiJIUzI1NiJ9.eyJhdWQiOiJjNmFhNzA2MDY1OTRiNGUwYjcxNWQwNWVlMGQxZGI2ZSIsIm5iZiI6MTc3MzA1NjIzNC4wNDYwMDAyLCJzdWIiOiI2OWFlYjBlYTRiNjIzZDExYTM3OTQ4OTUiLCJzY29wZXMiOlsiYXBpX3JlYWQiXSwidmVyc2lvbiI6MX0.iK6dDxBvFXFwDmb4R95Xo-xuiadq_Rei72AV8isy9SY"
TMDB_IMG_BASE  = "https://image.tmdb.org/t/p/w500"
TMDB_API_BASE  = "https://api.themoviedb.org/3"
TMDB_HEADERS   = {
    "Authorization": f"Bearer {TMDB_API_TOKEN}",
    "accept": "application/json",
}

@st.cache_data(ttl=86400*30, show_spinner=False)
def fetch_poster(title: str, tmdb_id: int = 0, _v: int = 2):
    """Fetch poster using TMDB Bearer token — most reliable method."""
    try:
        # ── Method 1: Direct ID (fastest — dataset already has TMDB IDs) ─
        if tmdb_id and tmdb_id > 0:
            r = requests.get(
                f"{TMDB_API_BASE}/movie/{tmdb_id}",
                headers=TMDB_HEADERS,
                timeout=8,
            )
            if r.status_code == 200:
                path = r.json().get("poster_path")
                if path:
                    return f"{TMDB_IMG_BASE}{path}"

            # ── Method 1b: Images endpoint (more paths available) ────────
            r2 = requests.get(
                f"{TMDB_API_BASE}/movie/{tmdb_id}/images",
                headers=TMDB_HEADERS,
                timeout=8,
            )
            if r2.status_code == 200:
                posters = r2.json().get("posters", [])
                if posters:
                    # prefer English poster, else first available
                    en = [p for p in posters if p.get("iso_639_1") == "en"]
                    best = en[0] if en else posters[0]
                    path = best.get("file_path")
                    if path:
                        return f"{TMDB_IMG_BASE}{path}"

        # ── Method 2: Search by title (fallback for missing IDs) ─────────
        r = requests.get(
            f"{TMDB_API_BASE}/search/movie",
            headers=TMDB_HEADERS,
            params={"query": title, "language": "en-US", "include_adult": False},
            timeout=8,
        )
        if r.status_code == 200:
            results = r.json().get("results", [])
            for result in results[:3]:          # check top 3 results
                path = result.get("poster_path")
                if path:
                    return f"{TMDB_IMG_BASE}{path}"

    except Exception:
        pass
    return None

def poster_html(url, title, color="#f5c518"):
    initials = "".join(w[0].upper() for w in str(title).split()[:2])
    if url:
        return (f'<img class="poster-img" src="{url}" alt="{title}" loading="lazy" '
                f'onerror="this.style.display=\'none\';this.nextElementSibling.style.display=\'flex\'">'
                f'<div class="poster-placeholder" style="display:none;background:linear-gradient(145deg,{color}18,#0a0a18)">'
                f'<div style="font-size:44px;font-weight:700;color:{color}40">{initials}</div>'
                f'<div style="font-size:10px;font-family:monospace;color:{color}50;margin-top:8px;text-align:center;padding:0 10px">{str(title)[:28]}</div>'
                f'</div>')
    return (f'<div class="poster-placeholder" style="background:linear-gradient(145deg,{color}18,#0a0a18)">'
            f'<div style="font-size:44px;font-weight:700;color:{color}40">{initials}</div>'
            f'<div style="font-size:10px;font-family:monospace;color:{color}50;margin-top:8px;text-align:center;padding:0 10px">{str(title)[:28]}</div>'
            f'</div>')


# ─── DATA LOADING ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="🎬 Building recommendation model…")
def load_data():
    pkl_m = DATA_DIR / "movies_df.pkl"
    pkl_s = DATA_DIR / "sim_index.pkl"

    if pkl_m.exists() and pkl_s.exists():
        try:
            with open(pkl_m, "rb") as f: df = pickle.load(f)
            with open(pkl_s, "rb") as f: sim = pickle.load(f)
            _ = df["title"].astype(str).tolist()  # compatibility check
            return df, sim
        except Exception:
            pkl_m.unlink(missing_ok=True)
            pkl_s.unlink(missing_ok=True)

    # Find CSV
    csv_files = sorted(DATA_DIR.glob("*.csv"))
    if not csv_files:
        st.error("❌ No CSV found. Place your movie dataset CSV in the same folder as app.py"); st.stop()
    csv_path = next((f for f in csv_files if "tmdb" in f.name.lower()), csv_files[0])
    st.info(f"📂 Loading: **{csv_path.name}**")

    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    # Auto-detect columns
    def find_col(candidates):
        return next((c for c in candidates if c in df.columns), None)

    title_col   = find_col(["title","movie_title","name","film","movie_name"])
    overview_col= find_col(["overview","description","plot","synopsis","summary"])
    genres_col  = find_col(["genres","genre","categories","category"])
    keywords_col= find_col(["keywords","tags","keyword"])
    rating_col  = find_col(["vote_average","rating","imdb_score","score","imdb_rating","user_rating"])
    votes_col   = find_col(["vote_count","votes","num_votes","numvotes","rating_count"])
    date_col    = find_col(["release_date","year","release_year","date","premiered"])
    runtime_col = find_col(["runtime","duration","length","minutes"])
    tagline_col = find_col(["tagline","slogan"])
    id_col      = find_col(["id","tmdb_id","movie_id","movieid","tmdbid"])

    if not title_col:
        st.error("❌ Cannot find a title column. Your CSV must have a column named 'title'."); st.stop()

    # Rename to standard names
    rename = {}
    for std, found in [("title",title_col),("overview",overview_col),("genres",genres_col),
                        ("keywords",keywords_col),("vote_average",rating_col),("vote_count",votes_col),
                        ("release_date",date_col),("runtime",runtime_col),("tagline",tagline_col),
                        ("tmdb_id",id_col)]:
        if found and found != std: rename[found] = std
    df = df.rename(columns=rename)

    # Fill missing cols
    for c in ["overview","tagline","genres","keywords"]:
        if c not in df.columns: df[c] = ""
        df[c] = df[c].fillna("")
    for c in ["vote_average","vote_count","runtime"]:
        if c not in df.columns: df[c] = 0.0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    if "tmdb_id" not in df.columns: df["tmdb_id"] = 0
    df["tmdb_id"] = pd.to_numeric(df["tmdb_id"], errors="coerce").fillna(0).astype(int)

    # Year
    if "release_date" in df.columns:
        df["year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year.fillna(0).astype(int)
    else:
        df["year"] = 0

    # Parse genres / keywords (handles JSON or plain string formats)
    def parse_names(val, key="name", limit=5):
        if not val or str(val) in ("[]", "nan", ""): return []
        try:
            items = json.loads(str(val))
            if isinstance(items, list):
                return [x[key] for x in items[:limit] if isinstance(x, dict) and key in x]
        except Exception:
            pass
        # Plain string: "Action|Comedy" or "Action, Comedy"
        parts = re.split(r"[|,/;]", str(val))
        return [p.strip() for p in parts if p.strip()][:limit]

    df["genres_list"]   = df["genres"].apply(lambda x: parse_names(x, "name", 5))
    df["keywords_list"] = df["keywords"].apply(lambda x: parse_names(x, "name", 8))

    df = df[df["title"].astype(str).str.len() > 0].drop_duplicates("title").reset_index(drop=True)

    # TF-IDF soup
    def make_soup(row):
        g  = " ".join(g.replace(" ","") for g in row["genres_list"])
        k  = " ".join(k.replace(" ","") for k in row["keywords_list"])
        o  = re.sub(r"[^a-zA-Z0-9 ]"," ", str(row["overview"])).lower()
        tl = re.sub(r"[^a-zA-Z0-9 ]"," ", str(row.get("tagline",""))).lower()
        return f"{g} {g} {g} {k} {k} {o} {tl}"

    df["soup"] = df.apply(make_soup, axis=1)

    tfidf  = TfidfVectorizer(max_features=8000, sublinear_tf=True,
                              stop_words="english", ngram_range=(1,2))
    matrix = tfidf.fit_transform(df["soup"])

    n, top_k = len(df), 15
    sim_index = {}
    prog = st.progress(0, text="Computing cosine similarity…")
    for start in range(0, n, 500):
        end   = min(start+500, n)
        block = cosine_similarity(matrix[start:end], matrix)
        for li, gi in enumerate(range(start, end)):
            row   = block[li]
            top_j = np.argsort(row)[::-1]
            top_j = [j for j in top_j if j != gi][:top_k]
            sim_index[gi] = [(int(j), round(float(row[j]),4)) for j in top_j]
        prog.progress(end/n, text=f"Computing cosine similarity… {end}/{n}")
    prog.empty()

    # Weighted score
    va, vc = df["vote_average"], df["vote_count"]
    C, m   = va.mean(), vc.quantile(0.25)
    df["wscore"] = ((vc/(vc+m))*va + (m/(vc+m))*C).round(3)
    df["genres_str"]     = df["genres_list"].apply(lambda x: ", ".join(x))
    df["keywords_str"]   = df["keywords_list"].apply(lambda x: ", ".join(x[:5]))
    df["overview_short"] = df["overview"].astype(str).str[:300]

    keep = [c for c in ["title","year","genres_str","keywords_str","overview_short","tagline",
                         "vote_average","vote_count","runtime","wscore","genres_list",
                         "keywords_list","tmdb_id"] if c in df.columns]
    df_out = df[keep].copy()

    with open(pkl_m,"wb") as f: pickle.dump(df_out, f, protocol=4)
    with open(pkl_s,"wb") as f: pickle.dump(sim_index, f, protocol=4)
    return df_out, sim_index


# ─── HELPERS ─────────────────────────────────────────────────────────────────
def get_recommendations(query, df, sim_index, top_n):
    tl = df["title"].astype(str).str.lower().tolist()
    q  = query.strip().lower()
    idx = next((i for i,t in enumerate(tl) if t==q), None)
    if idx is None: idx = next((i for i,t in enumerate(tl) if q in t), None)
    if idx is None: return pd.DataFrame(), None
    pairs  = sim_index.get(idx, [])[:top_n]
    rows   = []
    for j, score in pairs:
        r = df.iloc[j].to_dict()
        rows.append({**r, "similarity": score, "rank": len(rows)+1})
    return pd.DataFrame(rows), df.iloc[idx].to_dict()

def fuzzy_suggestions(query, df, limit=8):
    if len(query) < 2: return []
    q   = query.lower().strip()
    out = []
    for t in df["title"].astype(str).tolist():
        tl = t.lower()
        if tl.startswith(q):  out.append((t,3))
        elif f" {q}" in tl:   out.append((t,2))
        elif q in tl:         out.append((t,1))
    out.sort(key=lambda x:-x[1])
    return [t for t,_ in out[:limit]]


# ─── CHATBOT ENGINE ──────────────────────────────────────────────────────────
import streamlit.components.v1 as components

HINDI_MARKERS = {
    'kya','hai','ka','ki','ko','mujhe','batao','bata','karo','jaisi','jaisa',
    'wali','wala','mein','se','aur','nahi','accha','theek','haan','nahin',
    'dekho','dekhu','pooch','kaun','kaunsa','kaunsi','kab','kyun','kitna',
    'kitni','sab','bahut','zyada','thoda','achha','bura','sunao','chalo',
    'yaar','dost','bhai','ek','do','teen','pehla','doosra','best','worst',
    'woh','yeh','is','us','un','in','iska','uska','unka','inka',
}

GENRE_COLORS_CHAT = {
    "Action":"#e8612a","Adventure":"#18b89a","Animation":"#f5c518",
    "Comedy":"#f0a020","Crime":"#c0392b","Documentary":"#7ecba1",
    "Drama":"#c8a84b","Family":"#2ecc71","Fantasy":"#6c5ce7",
    "Horror":"#9b1b30","Music":"#1db954","Mystery":"#8e44ad",
    "Romance":"#e91e8c","Science Fiction":"#0984e3","Thriller":"#7d3c98",
    "War":"#c0392b","Western":"#b7950b",
}

GENRE_KEYWORDS = {
    "Action":          ["action","fight","battle","war","combat","explosion","chase","superhero","ladi","ladaai"],
    "Adventure":       ["adventure","journey","quest","explore","discover","treasure","expedition","safar"],
    "Animation":       ["animation","animated","cartoon","pixar","disney","anime","cartoon movie"],
    "Comedy":          ["comedy","funny","humor","laugh","hilarious","comic","hassi","mazedaar","funny movie"],
    "Crime":           ["crime","criminal","detective","murder","heist","mafia","gangster","cop","police","investigation","jura","jasoosi"],
    "Documentary":     ["documentary","real story","biography","history","nature","sach","sacchi kahani"],
    "Drama":           ["drama","emotional","feelings","family","relationship","struggle","powerful","family drama"],
    "Fantasy":         ["fantasy","magic","wizard","dragon","supernatural","mythical","spell","jadu","jaaduee"],
    "Horror":          ["horror","scary","fear","ghost","monster","demon","haunted","terror","darawni","bhoot","dar"],
    "Romance":         ["romance","love","romantic","couple","heart","kiss","wedding","dating","pyaar","mohabbat","ishq"],
    "Science Fiction": ["science fiction","sci-fi","scifi","space","alien","future","robot","technology","universe","galaxy","time travel","antariksh"],
    "Thriller":        ["thriller","suspense","mystery","tension","psychological","twist","dark","rahasya"],
}

def is_hinglish(text: str) -> bool:
    words = set(re.sub(r"[^a-zA-Z ]", " ", text.lower()).split())
    return bool(words & HINDI_MARKERS)

def gcolor(genre):
    return GENRE_COLORS_CHAT.get(genre, "#888888")

def genre_pills(genres):
    return " ".join(
        f'<span style="display:inline-block;padding:3px 12px;border-radius:20px;'
        f'background:{gcolor(g)}22;color:{gcolor(g)};border:1px solid {gcolor(g)}44;'
        f'font-family:monospace;font-size:11px;font-weight:700;margin:2px">{g}</span>'
        for g in genres
    )

def rating_stars(r):
    f = round(float(r)/2)
    return "★"*f + "☆"*(5-f)

def rec_card(row, rank, hinglish=False):
    g   = row.get("genres_list") or []
    pc  = gcolor(g[0]) if g else "#f5c518"
    rt  = float(row.get("vote_average",0))
    yr  = int(row.get("year",0))
    sc  = float(row.get("similarity",0))
    bc  = "#2ecc71" if sc>0.3 else "#f5c518" if sc>0.15 else "#e67e22"
    pct = min(100,int(sc/0.55*100))
    gp  = " ".join(
        f'<span style="background:{gcolor(x)}22;color:{gcolor(x)};border:1px solid {gcolor(x)}44;'
        f'border-radius:10px;padding:1px 7px;font-size:10px;font-family:monospace">{x}</span>'
        for x in g[:2]
    )
    sim_label = "SAMANTA" if hinglish else "SIMILARITY"
    return f"""<div class="chat-rec-item" style="border-left-color:{pc}">
  <div style="display:flex;justify-content:space-between;align-items:flex-start">
    <div class="chat-rec-title">#{rank} {row['title']}</div>
    <div style="font-family:monospace;font-size:12px;color:#f5c518;font-weight:700">⭐ {rt:.1f}</div>
  </div>
  <div class="chat-rec-meta" style="margin:3px 0">{yr if yr>0 else '—'} &nbsp; {gp}</div>
  <div style="background:#141420;border-radius:2px;height:3px;margin-top:7px">
    <div style="width:{pct}%;height:100%;background:{bc};border-radius:2px"></div>
  </div>
  <div style="font-family:monospace;font-size:9px;color:#3a3830;margin-top:2px">{sim_label}: {sc:.4f} ({pct}%)</div>
</div>"""

def find_movie(text, df):
    t = text.lower().strip()
    titles    = df["title"].astype(str).tolist()
    titles_lc = [x.lower() for x in titles]
    for i,tl in enumerate(titles_lc):
        if tl == t: return titles[i], i
    cands = [(titles[i],i,len(tl)) for i,tl in enumerate(titles_lc) if len(tl)>=4 and tl in t]
    if cands:
        cands.sort(key=lambda x:-x[2])
        return cands[0][0], cands[0][1]
    return None, None

def detect_genre_in_text(text):
    t = text.lower()
    for genre, kws in GENRE_KEYWORDS.items():
        if any(k in t for k in kws):
            return genre
    return None

def chatbot_response(user_msg: str, df, sim_index) -> str:
    hi = is_hinglish(user_msg)
    t  = user_msg.lower().strip()

    movie_title, movie_idx = find_movie(user_msg, df)
    asked_genre = detect_genre_in_text(user_msg)

    # ── GREETING ──────────────────────────────────────────────────────────
    greet_words = {"hi","hello","hey","namaste","hii","helo","wassup","sup","yo","howdy"}
    if any(w in t.split() for w in greet_words) and movie_title is None:
        if hi:
            return """🎬 <b>Namaste! Main CineMatch AI Chatbot hoon!</b><br><br>
Mujhse yeh sab pooch sakte ho:<br>
🎭 <b>Genre:</b> "Avengers ka genre kya hai?"<br>
⭐ <b>Rating:</b> "Inception ki IMDB rating kya hai?"<br>
🍿 <b>Recommend:</b> "Spider-Man jaisi movies batao"<br>
🎬 <b>Info:</b> "Dark Knight ke baare mein batao"<br>
👻 <b>Genre Search:</b> "Horror movies suggest karo"<br><br>
<i>Koi bhi movie ya genre type karo — main jawab dunga! 🍿</i>"""
        return """🎬 <b>Hello! I'm the CineMatch AI Chatbot!</b><br><br>
You can ask me anything:<br>
🎭 <b>Genre:</b> "What genre is Avengers?"<br>
⭐ <b>Rating:</b> "What is the IMDB rating of Inception?"<br>
🍿 <b>Recommend:</b> "Suggest movies like Spider-Man"<br>
🎬 <b>Info:</b> "Tell me about The Dark Knight"<br>
👻 <b>Genre search:</b> "Recommend horror movies"<br><br>
<i>Type any movie name or genre — I'll answer! 🍿</i>"""

    # ── HELP ──────────────────────────────────────────────────────────────
    help_words = ["help","kya kar","how to","guide","kya puch","kya pooch","commands","kaise use"]
    if any(w in t for w in help_words) and movie_title is None:
        if hi:
            return """🤖 <b>Main yeh kaam kar sakta hoon:</b><br><br>
<b>1. Genre Batana</b> — "Inception kaunse genre ki hai?"<br>
<b>2. IMDB Rating</b> — "Dark Knight ki rating kya hai?"<br>
<b>3. Movie Info</b> — "Avatar ke baare mein batao"<br>
<b>4. Recommendations</b> — "Avengers jaisi movies dikhao"<br>
<b>5. Genre Search</b> — "Best thriller movies batao"<br>
<b>6. Best Movies</b> — "Best action movie kaun si hai?"<br><br>
<i>💡 Koi bhi movie ka naam ya genre type karo!</i>"""
        return """🤖 <b>Here's what I can do:</b><br><br>
<b>1. Tell Genre</b> — "What genre is Inception?"<br>
<b>2. IMDB Rating</b> — "Rating of The Dark Knight?"<br>
<b>3. Movie Info</b> — "Tell me about Avatar"<br>
<b>4. Recommendations</b> — "Movies like Avengers"<br>
<b>5. Genre Search</b> — "Best thriller movies"<br>
<b>6. Best Movies</b> — "Best action movie?"<br><br>
<i>💡 Just type any movie name or genre!</i>"""

    # ── BEST MOVIE IN GENRE ────────────────────────────────────────────────
    best_words = ["best","top","greatest","sabse accha","sabse achi","sabse acha","number 1","#1","no 1","worst","sabse bura"]
    is_best = any(w in t for w in best_words)

    if is_best and asked_genre and movie_title is None:
        gdf = df[df["genres_list"].apply(lambda gl: asked_genre in (gl or []))]\
              .sort_values("wscore", ascending=False).head(5)
        c = gcolor(asked_genre)
        label = "Sabse Behtar" if hi else "Top"
        in_label = "mein" if hi else "in"
        if hi:
            resp = f'🏆 <b>{label} {asked_genre} Movies:</b><br><br>'
        else:
            resp = f'🏆 <b>{label} {asked_genre} Movies:</b><br><br>'
        for rank, (_, row) in enumerate(gdf.iterrows(), 1):
            rt  = float(row.get("vote_average",0))
            yr  = int(row.get("year",0))
            col = "#2ecc71" if rt>=7.5 else "#f5c518" if rt>=6 else "#e67e22"
            resp += f"""<div class="chat-rec-item" style="border-left-color:{c}">
  <div class="chat-rec-title">#{rank} {row['title']}</div>
  <div class="chat-rec-meta">{yr if yr>0 else '—'} &nbsp;·&nbsp; <span style="color:{col};font-weight:700">⭐ {rt:.1f}/10</span> &nbsp; {rating_stars(rt)}</div>
</div>"""
        return resp

    # ── PURE GENRE SEARCH (no movie, just genre asked) ─────────────────────
    if asked_genre and movie_title is None:
        gdf = df[df["genres_list"].apply(lambda gl: asked_genre in (gl or []))]\
              .sort_values("wscore", ascending=False).head(6)
        c = gcolor(asked_genre)
        if hi:
            resp = f'{genre_pills([asked_genre])}<br><br><b>Top {asked_genre} Movies:</b><br>'
        else:
            resp = f'{genre_pills([asked_genre])}<br><br><b>Top {asked_genre} Movies:</b><br>'
        for _, row in gdf.iterrows():
            rt = float(row.get("vote_average",0))
            yr = int(row.get("year",0))
            resp += f"""<div class="chat-rec-item">
  <div class="chat-rec-title">{row['title']}</div>
  <div class="chat-rec-meta">{yr if yr>0 else '—'} &nbsp;·&nbsp; ⭐ {rt:.1f} &nbsp; {rating_stars(rt)}</div>
</div>"""
        return resp

    # ── NO MOVIE FOUND ─────────────────────────────────────────────────────
    if movie_title is None:
        if hi:
            return """🤔 <b>Samajh nahi aaya!</b><br><br>
Koi movie ka naam likho, jaise:<br>
• "Spider-Man ki genre kya hai?"<br>
• "Inception ki IMDB rating?"<br>
• "Action movies recommend karo"<br>
• "Avatar jaisi movies batao"<br><br>
<i>Ya 'help' type karo guide ke liye 😊</i>"""
        return """🤔 <b>I didn't understand!</b><br><br>
Try mentioning a movie name, like:<br>
• "What genre is Spider-Man?"<br>
• "IMDB rating of Inception?"<br>
• "Recommend action movies"<br>
• "Movies similar to Avatar"<br><br>
<i>Type 'help' for a full guide 😊</i>"""

    # ── MOVIE FOUND — get its data ─────────────────────────────────────────
    movie  = df.iloc[movie_idx].to_dict()
    genres = movie.get("genres_list") or []
    rating = float(movie.get("vote_average",0))
    votes  = int(movie.get("vote_count",0))
    year   = int(movie.get("year",0))
    runtime= int(movie.get("runtime",0))
    overview=str(movie.get("overview_short",""))
    tagline= str(movie.get("tagline","") or "")
    primary= gcolor(genres[0]) if genres else "#f5c518"
    stars  = rating_stars(rating)
    pills  = genre_pills(genres)
    meta   = f"{year if year>0 else '—'}"
    if runtime>0: meta += f" &nbsp;·&nbsp; {runtime} min"
    rcolor = "#2ecc71" if rating>=7.5 else "#f5c518" if rating>=6 else "#e67e22"

    # GENRE INTENT
    genre_triggers = ["genre","type","kaunsi","kaunsa","kya type","kya genre","which type",
                      "what genre","which genre","kya hai yeh","kis type","kya category"]
    if any(w in t for w in genre_triggers):
        genre_desc = {
            "Action":"Full action, fights aur stunts hain! 💥" if hi else "Full of action, fights and stunts! 💥",
            "Adventure":"Exciting journey aur exploration! 🗺️" if hi else "Exciting journeys and exploration! 🗺️",
            "Animation":"Animated characters aur visuals! 🎨" if hi else "Animated characters and visuals! 🎨",
            "Comedy":"Hassi aur mazedaar scenes! 😂" if hi else "Funny and entertaining scenes! 😂",
            "Crime":"Crime, detective aur mystery! 🔍" if hi else "Crime, detectives and mystery! 🔍",
            "Drama":"Emotional aur powerful story! 😢" if hi else "Emotional and powerful story! 😢",
            "Fantasy":"Jadu aur supernatural cheezein! ✨" if hi else "Magic and supernatural elements! ✨",
            "Horror":"Darawni aur bhoot wali! 👻" if hi else "Scary and terrifying! 👻",
            "Romance":"Pyaar aur romance! ❤️" if hi else "Love and romance! ❤️",
            "Science Fiction":"Space, future aur technology! 🚀" if hi else "Space, future and technology! 🚀",
            "Thriller":"Suspense aur twist! 😱" if hi else "Suspense and unexpected twists! 😱",
        }
        label = "yeh genres ki hai" if hi else "belongs to these genres"
        resp  = f'🎭 <b>{movie_title}</b> {label}:<br><br>{pills}<br><br>'
        for g in genres[:2]:
            if g in genre_desc:
                resp += f'<div style="font-size:12px;color:#9a9088;margin:3px 0">• <b>{g}:</b> {genre_desc[g]}</div>'
        return resp

    # RATING INTENT
    rating_triggers = ["rating","imdb","score","rate","kitne","stars","number","marks",
                       "rated","kitni rating","kya rating","what rating","how good","kaisa hai"]
    if any(w in t for w in rating_triggers):
        if hi:
            verdict = ("Ekdum mast! Zaroor dekho! 🔥" if rating>=8 else
                      "Bahut acchi movie hai! 👍" if rating>=7 else
                      "Theek-thaak movie hai." if rating>=6 else
                      "Average hai." if rating>=5 else "Khaas nahi hai.")
        else:
            verdict = ("Outstanding! Must watch! 🔥" if rating>=8 else
                      "Very good movie! 👍" if rating>=7 else
                      "Decent movie." if rating>=6 else
                      "Average." if rating>=5 else "Not great.")
        rating_label = "ki IMDB Rating" if hi else "IMDB Rating"
        votes_label  = "votes" if not hi else "log pasand karte hain"
        return f"""⭐ <b>{movie_title}</b> {rating_label}:<br><br>
<div style="font-size:48px;font-weight:700;color:{rcolor};font-family:monospace;line-height:1.1">{rating:.1f}<span style="font-size:22px;color:#4a4438">/10</span></div>
<div style="font-size:22px;margin:6px 0;color:{rcolor}">{stars}</div>
<div style="font-family:monospace;font-size:11px;color:#4a4438;margin-bottom:10px">{votes:,} {votes_label} &nbsp;·&nbsp; {meta}</div>
<div style="color:{rcolor};font-weight:700;font-size:14px">{verdict}</div>"""

    # RECOMMEND INTENT
    rec_triggers = ["recommend","suggest","similar","like this","jaisa","jaisi","next movie",
                    "kya dekhu","more like","movies like","aur movies","aur dikhao","aur batao",
                    "related","jaise","same type","suggest karo","batao","dikhao"]
    if any(w in t for w in rec_triggers):
        pairs = sim_index.get(movie_idx,[])[:6]
        if not pairs:
            msg = "Recommendations nahi mili." if hi else "No recommendations found."
            return msg
        label1 = "jaisi Top Movies" if hi else "— Top Similar Movies"
        label2 = "Genre" if not hi else "Genre"
        resp   = f'🍿 <b>{movie_title}</b> {label1}:<br>'
        resp  += f'<div style="font-family:monospace;font-size:10px;color:#4a4438;margin-bottom:10px">'
        resp  += f'{label2}: {", ".join(genres[:3])} &nbsp;·&nbsp; ⭐ {rating:.1f}</div>'
        for rank,(j,score) in enumerate(pairs,1):
            resp += rec_card(df.iloc[j].to_dict()|{"similarity":score}, rank, hi)
        return resp

    # INFO INTENT
    info_triggers = ["tell me","about","baare","batao","details","information","overview",
                     "story","plot","kya hai","describe","explain","kaisi hai","kaisa hai"]
    if any(w in t for w in info_triggers):
        tl_html = f'<div style="font-style:italic;color:#6a6048;font-size:12px;margin:8px 0">"{tagline}"</div>' if tagline else ""
        year_label   = "Saal" if hi else "Year"
        runtime_label= "Duratio" if hi else "Runtime"
        votes_label  = "Votes" if not hi else "Votes"
        return f"""🎬 <b>{movie_title}</b><br>
<div style="font-family:monospace;font-size:10px;color:#4a4438;margin:4px 0 8px">{meta} &nbsp;·&nbsp; ⭐ <span style="color:{rcolor};font-weight:700">{rating:.1f}/10</span> &nbsp;·&nbsp; {stars} &nbsp;·&nbsp; {votes:,} votes</div>
{pills}<br>
{tl_html}
<div style="font-size:12px;color:#9a9088;line-height:1.65;margin:8px 0;padding-left:10px;border-left:2px solid {primary}44">{overview}</div>"""

    # FALLBACK — show full info + top 3 recs
    pairs = sim_index.get(movie_idx,[])[:3]
    rec_html = "".join(rec_card(df.iloc[j].to_dict()|{"similarity":sc}, i+1, hi) for i,(j,sc) in enumerate(pairs))
    tl_html  = f'<div style="font-style:italic;color:#6a6048;font-size:12px;margin:8px 0">"{tagline}"</div>' if tagline else ""
    sim_label = "Milti Julti Movies" if hi else "Similar Movies"
    return f"""🎬 <b>{movie_title}</b><br>
<div style="font-family:monospace;font-size:10px;color:#4a4438;margin:4px 0 8px">{meta} &nbsp;·&nbsp; ⭐ <span style="color:{rcolor};font-weight:700">{rating:.1f}/10</span> &nbsp;·&nbsp; {stars}</div>
{pills}<br>
{tl_html}
<div style="font-size:12px;color:#9a9088;line-height:1.65;margin:8px 0 12px;padding-left:10px;border-left:2px solid {primary}44">{overview}</div>
<div style="font-family:monospace;font-size:10px;color:#f5c518;margin-bottom:8px">🍿 {sim_label}:</div>
{rec_html}"""


def mic_component():
    """Inject browser Web Speech API mic button — returns transcript via query param"""
    mic_html = """
    <style>
    #mic-btn {
        background: linear-gradient(135deg,#1a1a2e,#0d0d1e);
        border: 1.5px solid #2a2a3a;
        border-radius: 10px;
        color: #e0d8c8;
        cursor: pointer;
        font-size: 18px;
        padding: 8px 14px;
        transition: all 0.2s;
        display: inline-flex;
        align-items: center;
        gap: 6px;
    }
    #mic-btn:hover { border-color:#f5c518; box-shadow:0 0 12px #f5c51820; }
    #mic-btn.listening {
        background:linear-gradient(135deg,#3a0a0a,#1a0505);
        border-color:#e74c3c;
        color:#e74c3c;
        animation: pulse 1s infinite;
    }
    @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.6} }
    #status { font-size:11px; color:#4a4438; font-family:monospace; margin-top:4px; }
    </style>

    <button id="mic-btn" onclick="toggleMic()" title="Click to speak">
        🎤 <span id="mic-label">Speak</span>
    </button>
    <div id="status">Click mic to start voice input</div>

    <script>
    let recognition = null;
    let isListening = false;

    function initRecognition() {
        const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
        if (!SpeechRec) {
            document.getElementById('status').innerText = 'Mic not supported in this browser. Use Chrome.';
            document.getElementById('mic-btn').disabled = true;
            return null;
        }
        const rec = new SpeechRec();
        rec.continuous = false;
        rec.interimResults = false;
        rec.lang = 'en-IN';  // Indian English + Hindi support

        rec.onstart = () => {
            document.getElementById('mic-btn').className = 'listening';
            document.getElementById('mic-label').innerText = 'Listening...';
            document.getElementById('status').innerText = '🔴 Recording... Speak now';
        };

        rec.onresult = (event) => {
            const transcript = event.results[0][0].transcript;
            document.getElementById('status').innerText = '✅ Got: ' + transcript;
            // Send to Streamlit via URL param (causes rerun)
            const url = new URL(window.parent.location.href);
            url.searchParams.set('mic_input', transcript);
            window.parent.location.href = url.toString();
        };

        rec.onerror = (e) => {
            document.getElementById('mic-btn').className = '';
            document.getElementById('mic-label').innerText = 'Speak';
            document.getElementById('status').innerText = '❌ Error: ' + e.error + '. Try again.';
            isListening = false;
        };

        rec.onend = () => {
            document.getElementById('mic-btn').className = '';
            document.getElementById('mic-label').innerText = 'Speak';
            isListening = false;
        };
        return rec;
    }

    function toggleMic() {
        if (!recognition) recognition = initRecognition();
        if (!recognition) return;
        if (isListening) {
            recognition.stop();
        } else {
            recognition.start();
            isListening = true;
        }
    }
    </script>
    """
    components.html(mic_html, height=70)


def render_chatbot(df, sim_index):
    """Full chatbot UI with language detection + voice input"""

    # ── Handle mic input from query param ──────────────────────────
    mic_text = None
    if "mic_input" in st.query_params:
        mic_text = st.query_params["mic_input"]
        del st.query_params["mic_input"]

    # ── Init chat history ───────────────────────────────────────────
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [{
            "role": "bot",
            "text": """👋 <b>Hello! I am the CineMatch AI Chatbot!</b><br><br>
You can ask me anything:<br>
🎭 <b>Genre:</b> "What is the genre of Avengers?"<br>
⭐ <b>Rating:</b> "What is the IMDB rating of Inception?"<br>
🍿 <b>Recommend:</b> "Suggest movies like Spider-Man"<br>
🎬 <b>Info:</b> "Tell me about The Dark Knight"<br>
🔍 <b>Genre search:</b> "Recommend horror movies"<br><br>
<i>Just type any movie name or genre! 🎬</i><br>
<i style="font-size:11px;color:#6a6050">Tip: Hinglish mein bhi pooch sakte ho!</i>"""
        }]

    st.markdown(
        '<div style="font-family:monospace;font-size:10px;letter-spacing:3px;'
        'color:#f5c518;margin-bottom:14px">🤖 CINEMATCH AI CHATBOT</div>',
        unsafe_allow_html=True
    )

    # ── Quick suggestion buttons ────────────────────────────────────
    st.markdown(
        '<div style="font-family:monospace;font-size:10px;color:#4a4438;margin-bottom:8px">QUICK QUESTIONS:</div>',
        unsafe_allow_html=True
    )
    quick_qs = [
        "Inception ka genre kya hai?",
        "Avatar ki IMDB rating?",
        "Best horror movies batao",
        "The Dark Knight jaisi movies",
    ]
    q_cols = st.columns(4)
    quick_clicked = None
    for i, q in enumerate(quick_qs):
        with q_cols[i]:
            if st.button(q, key=f"qck_{i}", use_container_width=True):
                quick_clicked = q

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

    # ── Chat history ────────────────────────────────────────────────
    for msg in st.session_state.chat_history:
        if msg["role"] == "bot":
            c1, c2 = st.columns([1, 11])
            with c1:
                st.markdown(
                    '<div style="width:36px;height:36px;border-radius:50%;'
                    'background:radial-gradient(circle,#f5c518,#b8940a);'
                    'display:flex;align-items:center;justify-content:center;'
                    'font-size:18px;margin-top:6px">◈</div>',
                    unsafe_allow_html=True
                )
            with c2:
                st.markdown(f'<div class="chat-bubble-bot">{msg["text"]}</div>', unsafe_allow_html=True)
        else:
            c1, c2 = st.columns([11, 1])
            with c1:
                st.markdown(
                    f'<div style="display:flex;justify-content:flex-end">'
                    f'<div class="chat-bubble-user">{msg["text"]}</div></div>',
                    unsafe_allow_html=True
                )
            with c2:
                st.markdown(
                    '<div style="width:36px;height:36px;border-radius:50%;'
                    'background:#1a1a2e;border:1px solid #2a2a3a;'
                    'display:flex;align-items:center;justify-content:center;'
                    'font-size:16px;margin-top:6px">👤</div>',
                    unsafe_allow_html=True
                )

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # ── Input row: text + mic + send ────────────────────────────────
    inp_col, mic_col, btn_col = st.columns([6, 1, 1])
    with inp_col:
        user_input = st.text_input(
            "", key="chat_input",
            placeholder="🎬 Ask anything... 'Avengers ka genre?' or 'Horror movies suggest karo'",
            label_visibility="collapsed",
            value=mic_text or ""
        )
    with mic_col:
        mic_component()
    with btn_col:
        send = st.button("SEND ➤", use_container_width=True, key="chat_send")

    # Clear button
    if st.button("🗑️ Clear Chat", key="clr_chat"):
        st.session_state.chat_history = [st.session_state.chat_history[0]]
        st.rerun()

    # ── Process message ─────────────────────────────────────────────
    final = quick_clicked or (user_input if send else None) or (mic_text if mic_text else None)
    if final:
        st.session_state.chat_history.append({"role": "user", "text": final})
        lang_note = " (Hinglish detected 🇮🇳)" if is_hinglish(final) else ""
        with st.spinner(f"🤔 Thinking{lang_note}..."):
            reply = chatbot_response(final, df, sim_index)
        st.session_state.chat_history.append({"role": "bot", "text": reply})
        st.rerun()




# ─── RENDER HELPERS ──────────────────────────────────────────────────────────
def render_poster_card(row, col, api_key=None):
    genres  = row.get("genres_list") or []
    primary = gc(genres[0]) if genres else "#f5c518"
    score   = row.get("similarity", 0)
    tmdb_id = int(row.get("tmdb_id", 0))
    title   = str(row.get("title",""))
    year    = int(row.get("year", 0))
    rating  = float(row.get("vote_average", 0))
    runtime = int(row.get("runtime", 0))
    pct     = min(100, int(score / 0.55 * 100))
    bar_col = "#2ecc71" if score>0.3 else "#f5c518" if score>0.15 else "#e67e22"
    rank    = int(row.get("rank", 0))

    url    = fetch_poster(title, tmdb_id=tmdb_id)
    p_html = poster_html(url, title, primary)

    genre_html = "".join(
        f'<span class="chip" style="background:{gc(g)}22;color:{gc(g)};border:1px solid {gc(g)}44">{g}</span>'
        for g in genres[:3]
    )
    kw = row.get("keywords_list") or []
    kw_html = "".join(f'<span class="kw-chip">#{k}</span>' for k in kw[:3])
    overview = str(row.get("overview_short",""))

    with col:
        st.markdown(f"""
        <div class="poster-card" style="border-top:3px solid {primary}">
          <div style="position:relative">
            {p_html}
            <div class="rank-badge-card">#{rank}</div>
            <div class="score-badge">{rating:.1f}⭐</div>
          </div>
          <div class="poster-info">
            <div class="poster-title">{title}</div>
            <div class="poster-meta">{year if year>0 else '—'}{' · '+str(runtime)+'m' if runtime>0 else ''}</div>
            <div style="margin-bottom:7px">{genre_html}</div>
            <div style="font-size:11px;color:#6a6050;line-height:1.5;margin-bottom:8px;
              display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden">
              {overview}
            </div>
            <div style="margin-bottom:8px">{kw_html}</div>
            <div>
              <div style="display:flex;justify-content:space-between;
                font-family:monospace;font-size:9px;color:#3a3830;margin-bottom:3px">
                <span>COSINE SIM</span>
                <span style="color:{bar_col}">{score:.4f}</span>
              </div>
              <div style="background:#141420;border-radius:2px;height:3px">
                <div style="width:{pct}%;height:100%;background:{bar_col};border-radius:2px"></div>
              </div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)


def render_selected_panel(movie):
    genres  = movie.get("genres_list") or []
    primary = gc(genres[0]) if genres else "#f5c518"
    tmdb_id = int(movie.get("tmdb_id", 0))
    title   = str(movie.get("title",""))
    rating  = float(movie.get("vote_average", 0))
    votes   = int(movie.get("vote_count", 0))
    year    = int(movie.get("year", 0))
    runtime = int(movie.get("runtime", 0))
    tagline = str(movie.get("tagline","") or "")
    overview= str(movie.get("overview_short",""))

    url    = fetch_poster(title, tmdb_id=tmdb_id)
    p_html = poster_html(url, title, primary)

    stars      = "★" * round(rating/2) + "☆" * (5-round(rating/2))
    genre_html = "".join(
        f'<span class="chip" style="background:{gc(g)}22;color:{gc(g)};border:1px solid {gc(g)}44;font-size:11px;padding:3px 10px">{g}</span>'
        for g in genres
    )
    kw = movie.get("keywords_list") or []
    kw_html  = "".join(f'<span class="kw-chip">#{k}</span>' for k in kw[:6])
    tl_html  = f'<div class="tagline-txt">"{tagline}"</div>' if tagline else ""

    st.markdown(f"""
    <div class="selected-panel" style="border:1px solid {primary}40;box-shadow:0 0 40px {primary}10">
      <div style="display:flex;gap:0;flex-wrap:wrap">
        <div style="flex-shrink:0;width:200px;min-width:140px">
          {p_html}
        </div>
        <div style="flex:1;min-width:200px;padding:22px 24px;border-left:3px solid {primary}40">
          <div style="font-family:monospace;font-size:10px;letter-spacing:4px;color:{primary};margin-bottom:8px">
            NOW RECOMMENDING BASED ON
          </div>
          <div class="selected-title">{title}</div>
          {tl_html}
          <div style="display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-bottom:12px">
            <span style="color:#f5c518;font-size:20px">{stars}</span>
            <span style="font-family:monospace;font-size:26px;font-weight:700;color:#f5c518">{rating:.1f}</span>
            <span style="font-family:monospace;font-size:12px;color:#4a4438">
              {votes:,} votes
              {'&nbsp;·&nbsp;'+str(year) if year>0 else ''}
              {'&nbsp;·&nbsp;'+str(runtime)+' min' if runtime>0 else ''}
            </span>
          </div>
          <div style="margin-bottom:10px">{genre_html}</div>
          <p class="overview-text">{overview}</p>
          <div>{kw_html}</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)


# ─── SIDEBAR ─────────────────────────────────────────────────────────────────
def render_sidebar(df):
    with st.sidebar:
        st.markdown('<div style="font-family:monospace;font-size:10px;letter-spacing:3px;color:#f5c518;margin-bottom:12px">⚙ SETTINGS</div>', unsafe_allow_html=True)
        top_n = st.slider("Top-N recommendations", 5, 15, 10, 1)

        st.markdown("---")
        st.markdown('<div style="font-family:monospace;font-size:10px;letter-spacing:3px;color:#f5c518;margin-bottom:8px">🖼 MOVIE POSTERS</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="api-info-box">
          Posters powered by <b style="color:#f5c518">TMDB API</b><br>
          High quality official movie posters! 🎬
        </div>
        """, unsafe_allow_html=True)
        st.success("✅ TMDB Posters enabled!")

        st.markdown("---")
        st.markdown('<div style="font-family:monospace;font-size:10px;letter-spacing:3px;color:#f5c518;margin-bottom:8px">HOW IT WORKS</div>', unsafe_allow_html=True)
        for n, t, d in [
            ("01","Feature Engineering","Genres ×3 + Keywords ×2 + Overview + Tagline"),
            ("02","TF-IDF","8K features · sublinear TF · bigrams"),
            ("03","Cosine Similarity","sim = A·B / ‖A‖·‖B‖  ∈ [0,1]"),
            ("04","Ranking","Top-N by score · O(1) lookup"),
        ]:
            st.markdown(f'<div style="background:#0c0c1a;border-radius:8px;padding:9px 12px;margin-bottom:7px;border:1px solid #141422"><span style="font-family:monospace;font-size:14px;color:#f5c51830">{n}</span><div style="font-size:12px;color:#b0a898;margin:1px 0">{t}</div><div style="font-size:10px;color:#5a5048">{d}</div></div>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown(f'<div style="font-family:monospace;font-size:10px;color:#3a3028">{len(df):,} movies loaded</div>', unsafe_allow_html=True)

        st.markdown("---")
        if st.button("🔄 Reload Posters", use_container_width=True, help="Clear poster cache and re-fetch all images"):
            st.cache_data.clear()
            st.rerun()

    return top_n


# ─── MAIN ─────────────────────────────────────────────────────────────────────
def main():
    df, sim_index = load_data()
    top_n = render_sidebar(df)

    # Header
    st.markdown("""
    <div class="brand-header">
      <div class="brand-icon">◈</div>
      <div>
        <div class="brand-title">CineMatch</div>
        <div class="brand-sub">Content-Based Movie Recommendation · TF-IDF + Cosine Similarity</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Search bar
    cs, cb = st.columns([5,1])
    with cs:
        query = st.text_input("", placeholder="🎬  Search a movie… e.g. Spider-Man, The Dark Knight, Inception",
                               label_visibility="collapsed", key="q")
    with cb:
        st.markdown("<div style='padding-top:4px'>", unsafe_allow_html=True)
        st.button("SEARCH", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Autocomplete
    if query:
        suggs = fuzzy_suggestions(query, df, 8)
        exact = query.lower() in [s.lower() for s in df["title"].astype(str).tolist()]
        if suggs and not exact:
            chosen = st.selectbox("", ["— select title —"] + suggs, label_visibility="collapsed")
            if chosen != "— select title —":
                query = chosen

    # ── HOME ─────────────────────────────────────────────────────────────────
    if not query:
        st.markdown('<div style="font-family:monospace;font-size:10px;letter-spacing:4px;color:#f5c518;margin:20px 0 14px">POPULAR PICKS — CLICK TO TRY</div>', unsafe_allow_html=True)

        popular = df[df["vote_count"] > 200].sort_values("wscore", ascending=False).head(12)
        pop_cols = st.columns(6)

        for i, (_, row) in enumerate(popular.head(12).iterrows()):
            genres  = row.get("genres_list") or []
            primary = gc(genres[0]) if genres else "#f5c518"
            tmdb_id = int(row.get("tmdb_id", 0))
            title   = str(row["title"])
            url     = fetch_poster(title, tmdb_id=tmdb_id)
            p_html  = poster_html(url, title, primary)
            rating  = float(row.get("vote_average",0))

            with pop_cols[i % 6]:
                st.markdown(f"""
                <div style="border-radius:10px;overflow:hidden;border:1px solid #161624;
                  margin-bottom:4px;background:#0a0a18">
                  <div style="position:relative">
                    {p_html}
                    <div style="position:absolute;bottom:0;left:0;right:0;
                      background:linear-gradient(transparent,rgba(0,0,0,0.85));
                      padding:18px 8px 8px">
                      <div style="font-family:'Playfair Display',Georgia,serif;font-size:11px;
                        font-weight:700;color:#f8f0e0;line-height:1.3">{title[:24]}{'…' if len(title)>24 else ''}</div>
                      <div style="font-family:monospace;font-size:10px;color:#f5c518">{rating:.1f}⭐</div>
                    </div>
                  </div>
                </div>
                """, unsafe_allow_html=True)
                if st.button("Search", key=f"pop_{i}", use_container_width=True):
                    query = title

        # Stats
        st.markdown('<div style="font-family:monospace;font-size:10px;letter-spacing:4px;color:#f5c518;margin:28px 0 14px">DATASET OVERVIEW</div>', unsafe_allow_html=True)
        c1,c2,c3,c4 = st.columns(4)
        yrs = df[df["year"]>0]["year"]
        n_genres = len(set(g for gl in df["genres_list"] for g in gl))
        with c1: st.markdown(f'<div class="stat-card"><div class="stat-value">{len(df):,}</div><div class="stat-label">MOVIES</div></div>', unsafe_allow_html=True)
        with c2: st.markdown(f'<div class="stat-card"><div class="stat-value">{df["vote_average"].mean():.2f}⭐</div><div class="stat-label">AVG RATING</div></div>', unsafe_allow_html=True)
        with c3: st.markdown(f'<div class="stat-card"><div class="stat-value">{int(yrs.min()) if len(yrs) else "—"}–{int(yrs.max()) if len(yrs) else "—"}</div><div class="stat-label">YEARS</div></div>', unsafe_allow_html=True)
        with c4: st.markdown(f'<div class="stat-card"><div class="stat-value">{n_genres}</div><div class="stat-label">GENRES</div></div>', unsafe_allow_html=True)

        # Genre chart
        st.markdown('<div style="font-family:monospace;font-size:10px;letter-spacing:4px;color:#f5c518;margin:24px 0 10px">GENRE DISTRIBUTION</div>', unsafe_allow_html=True)
        gcounts = {}
        for gl in df["genres_list"]:
            for g in gl: gcounts[g] = gcounts.get(g,0)+1
        gdf = pd.DataFrame(sorted(gcounts.items(),key=lambda x:-x[1]),columns=["Genre","Count"]).head(14)
        fig = go.Figure(go.Bar(x=gdf["Count"],y=gdf["Genre"],orientation="h",
            marker_color=[gc(g) for g in gdf["Genre"]],
            text=gdf["Count"],textposition="outside",
            textfont=dict(family="JetBrains Mono",size=11,color="#5a5448")))
        fig.update_layout(height=380,plot_bgcolor="#07070f",paper_bgcolor="#07070f",
            font=dict(family="JetBrains Mono",color="#5a5448"),
            xaxis=dict(showgrid=False,zeroline=False,showticklabels=False),
            yaxis=dict(showgrid=False,autorange="reversed",tickfont=dict(size=12,color="#b0a888")),
            margin=dict(l=10,r=60,t=10,b=10),showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

        # ── CHATBOT on home screen ────────────────────────────
        st.markdown('<div style="font-family:monospace;font-size:10px;letter-spacing:4px;color:#f5c518;margin:32px 0 14px">🤖 AI CHATBOT</div>', unsafe_allow_html=True)
        render_chatbot(df, sim_index)
        return

    # ── RESULTS ──────────────────────────────────────────────────────────────
    recs, input_movie = get_recommendations(query, df, sim_index, top_n)
    if recs.empty or input_movie is None:
        st.warning(f'⚠️ **"{query}"** not found. Try a different spelling.')
        for s in fuzzy_suggestions(query, df, 5): st.markdown(f"- {s}")
        return

    # Selected panel
    render_selected_panel(input_movie)

    tab_recs, tab_analysis, tab_model, tab_chat = st.tabs(["🎬  RECOMMENDATIONS","📊  ANALYSIS","🔬  MODEL DETAILS","🤖  AI CHATBOT"])

    # ── TAB 1: POSTER GRID ────────────────────────────────────────────────────
    with tab_recs:
        st.markdown(f'<div style="font-family:monospace;font-size:10px;letter-spacing:3px;color:#4a4438;margin-bottom:14px">TOP {len(recs)} SIMILAR MOVIES · COSINE SIMILARITY</div>', unsafe_allow_html=True)

        m1,m2,m3,m4 = st.columns(4)
        with m1: st.metric("Best Match",     f"{recs['similarity'].max():.4f}")
        with m2: st.metric("Avg Similarity", f"{recs['similarity'].mean():.4f}")
        with m3: st.metric("Avg TMDB Rating",f"{recs['vote_average'].mean():.1f} ⭐")
        with m4:
            yrs = [y for y in recs["year"] if y>0]
            st.metric("Year Range", f"{min(yrs)}–{max(yrs)}" if yrs else "—")

        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

        NCOLS = 4
        for row_start in range(0, len(recs), NCOLS):
            chunk = recs.iloc[row_start:row_start+NCOLS]
            cols  = st.columns(NCOLS)
            for ci, (_, row) in enumerate(chunk.iterrows()):
                render_poster_card(row, cols[ci])
            st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

    # ── TAB 2: ANALYSIS ───────────────────────────────────────────────────────
    with tab_analysis:
        cl, cr = st.columns(2)
        with cl:
            st.markdown('<div style="font-family:monospace;font-size:10px;letter-spacing:3px;color:#f5c518;margin-bottom:8px">SIMILARITY SCORES</div>', unsafe_allow_html=True)
            bc = ["#2ecc71" if s>0.3 else "#f5c518" if s>0.15 else "#e67e22" for s in recs["similarity"]]
            fig = go.Figure(go.Bar(
                x=recs["similarity"],
                y=[f"#{int(r)} {t[:18]}…" if len(t)>18 else f"#{int(r)} {t}" for r,t in zip(recs["rank"],recs["title"])],
                orientation="h",marker_color=bc,
                text=[f"{s:.4f}" for s in recs["similarity"]],textposition="outside",
                textfont=dict(family="JetBrains Mono",size=10,color="#8a8070")))
            fig.update_layout(height=380,plot_bgcolor="#07070f",paper_bgcolor="#07070f",
                font=dict(family="JetBrains Mono",color="#5a5448"),
                xaxis=dict(showgrid=False,zeroline=False,showticklabels=False),
                yaxis=dict(showgrid=False,autorange="reversed",tickfont=dict(size=11,color="#8a8070")),
                margin=dict(l=10,r=70,t=10,b=10),showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        with cr:
            st.markdown('<div style="font-family:monospace;font-size:10px;letter-spacing:3px;color:#f5c518;margin-bottom:8px">RATINGS DISTRIBUTION</div>', unsafe_allow_html=True)
            fig2 = go.Figure(go.Histogram(x=recs["vote_average"],nbinsx=10,marker_color="#f5c518",opacity=0.85))
            fig2.add_vline(x=float(input_movie.get("vote_average",0)),line_color="#e8612a",line_dash="dash",line_width=2,
                annotation_text=f"Input: {float(input_movie.get('vote_average',0)):.1f}",
                annotation_font=dict(color="#e8612a",family="JetBrains Mono",size=10))
            fig2.update_layout(height=380,plot_bgcolor="#07070f",paper_bgcolor="#07070f",
                font=dict(family="JetBrains Mono",color="#5a5448"),
                xaxis=dict(showgrid=False,tickfont=dict(color="#8a8070")),
                yaxis=dict(showgrid=False,tickfont=dict(color="#8a8070")),
                margin=dict(l=10,r=10,t=10,b=10),showlegend=False,bargap=0.1)
            st.plotly_chart(fig2, use_container_width=True)

        # Genre pie
        st.markdown('<div style="font-family:monospace;font-size:10px;letter-spacing:3px;color:#f5c518;margin:4px 0 8px">GENRE MIX IN RESULTS</div>', unsafe_allow_html=True)
        gcounts2 = {}
        for gl in recs["genres_list"]:
            for g in (gl or []): gcounts2[g] = gcounts2.get(g,0)+1
        if gcounts2:
            items = sorted(gcounts2.items(),key=lambda x:-x[1])
            fig3 = go.Figure(go.Pie(labels=[x[0] for x in items],values=[x[1] for x in items],
                marker_colors=[gc(x[0]) for x in items],
                textfont=dict(family="JetBrains Mono",size=11),hole=0.4))
            fig3.update_layout(height=300,plot_bgcolor="#07070f",paper_bgcolor="#07070f",
                font=dict(family="JetBrains Mono",color="#8a8070"),margin=dict(l=20,r=20,t=10,b=10))
            st.plotly_chart(fig3, use_container_width=True)

        # Year scatter
        recs_yr = recs[recs["year"]>0]
        if not recs_yr.empty:
            st.markdown('<div style="font-family:monospace;font-size:10px;letter-spacing:3px;color:#f5c518;margin:4px 0 8px">YEAR vs SIMILARITY</div>', unsafe_allow_html=True)
            fig4 = go.Figure(go.Scatter(
                x=recs_yr["year"],y=recs_yr["similarity"],mode="markers+text",
                marker=dict(size=recs_yr["vote_average"]*4,
                    color=recs_yr["similarity"],colorscale=[[0,"#e67e22"],[0.5,"#f5c518"],[1,"#2ecc71"]],
                    showscale=True,line=dict(color="#2a2a3a",width=1)),
                text=[t[:15]+"…" if len(t)>15 else t for t in recs_yr["title"]],
                textposition="top center",textfont=dict(family="JetBrains Mono",size=9,color="#6a6050"),
                hovertemplate="<b>%{text}</b><br>Year:%{x}<br>Sim:%{y:.4f}<extra></extra>"))
            fig4.add_vline(x=int(input_movie.get("year",2000)),line_color="#f5c518",line_dash="dash",line_width=1.5)
            fig4.update_layout(height=340,plot_bgcolor="#07070f",paper_bgcolor="#0a0a18",
                font=dict(family="JetBrains Mono",color="#5a5448"),
                xaxis=dict(showgrid=False,tickfont=dict(color="#8a8070")),
                yaxis=dict(showgrid=False,tickfont=dict(color="#8a8070")),
                margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(fig4, use_container_width=True)

    # ── TAB 3: MODEL DETAILS ─────────────────────────────────────────────────
    with tab_model:
        st.markdown('<div style="font-family:monospace;font-size:10px;letter-spacing:3px;color:#f5c518;margin-bottom:14px">ALGORITHM PIPELINE</div>', unsafe_allow_html=True)
        for t, formula, desc in [
            ("Step 1 — Feature Engineering",
             "soup = genres×3  +  keywords×2  +  overview  +  tagline",
             "Combines all movie features into a weighted text representation. Genres repeated 3× and keywords 2× give them higher TF-IDF weight than plain overview text."),
            ("Step 2 — TF-IDF Vectorisation",
             "TF-IDF(t,d) = (1+log TF) × log(N/df)  |  8,000 features, bigrams",
             "Converts text to a sparse 8,000-dim numeric vector. Sublinear TF dampens very frequent terms. IDF penalises words common across all movies. English stopwords removed. Bigrams capture multi-word phrases."),
            ("Step 3 — Cosine Similarity",
             "sim(A,B) = A·B / (‖A‖ × ‖B‖)  ∈  [0, 1]",
             "Dot product of unit-norm vectors. Measures the angle between feature vectors — 1 = identical content profile, 0 = no shared features. Length-invariant: short and long overviews compared fairly."),
            ("Step 4 — Pre-computed Index",
             "sim_index[i] = top-15 neighbours stored as (j, score) pairs",
             "Full similarity matrix computed once, top-15 neighbours persisted in sim_index.pkl. Each user query is a single dictionary lookup — instantaneous regardless of dataset size."),
        ]:
            with st.expander(t, expanded=True):
                st.markdown(f'<div style="font-family:monospace;font-size:11px;background:#08080f;border-radius:6px;padding:10px 14px;color:#4a78a8;border:1px solid #101018;margin-bottom:8px;overflow-x:auto">{formula}</div>', unsafe_allow_html=True)
                st.markdown(desc)

        st.markdown('<div style="font-family:monospace;font-size:10px;letter-spacing:3px;color:#f5c518;margin:14px 0 10px">FULL RESULTS TABLE</div>', unsafe_allow_html=True)
        tbl = pd.DataFrame({
            "Rank":  [int(r["rank"]) for _,r in recs.iterrows()],
            "Title": recs["title"].tolist(),
            "Year":  [int(y) if y>0 else "—" for y in recs["year"]],
            "Genres":recs["genres_str"].tolist(),
            "Rating⭐":[f"{v:.1f}" for v in recs["vote_average"]],
            "Votes": [f"{int(v):,}" for v in recs["vote_count"]],
            "Similarity":[f"{s:.4f}" for s in recs["similarity"]],
        })
        st.dataframe(tbl.set_index("Rank"), use_container_width=True, height=420)


    # ── TAB 4: CHATBOT ───────────────────────────────────────────────────────
    with tab_chat:
        render_chatbot(df, sim_index)


if __name__ == "__main__":
    main()
