# 🎬 CineMatch — AI Movie Recommendation System

<div align="center">

![CineMatch Banner](https://img.shields.io/badge/CineMatch-AI%20Movie%20Recommender-f5c518?style=for-the-badge&logo=imdb)

**A production-ready, content-based movie recommendation engine built from scratch using Machine Learning — powered by TF-IDF Vectorization and Cosine Similarity, with an AI chatbot, real TMDB movie posters, interactive Plotly analytics, and Hinglish/English voice support.**

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Plotly](https://img.shields.io/badge/Plotly-Charts-3F4F75?style=flat-square&logo=plotly)](https://plotly.com)
[![TMDB](https://img.shields.io/badge/TMDB-API-01D277?style=flat-square)](https://themoviedb.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

</div>

---

## 📌 Table of Contents

1. [Project Overview](#-project-overview)
2. [Why Content-Based Filtering?](#-why-content-based-filtering)
3. [System Architecture](#-system-architecture)
4. [Dataset](#-dataset)
5. [Complete ML Pipeline — Step by Step](#-complete-ml-pipeline--step-by-step)
   - [Step 1 — Data Cleaning](#step-1--data-cleaning)
   - [Step 2 — Feature Engineering & Text Soup](#step-2--feature-engineering--text-soup)
   - [Step 3 — TF-IDF Vectorization](#step-3--tf-idf-vectorization-why-and-how)
   - [Step 4 — Cosine Similarity](#step-4--cosine-similarity-why-and-how)
   - [Step 5 — Pre-Computed Similarity Index](#step-5--pre-computed-similarity-index)
   - [Step 6 — Bayesian Weighted Ranking](#step-6--bayesian-weighted-ranking)
6. [AI Chatbot — Logic Behind It](#-ai-chatbot--logic-behind-it)
7. [Movie Poster Fetching — TMDB API](#-movie-poster-fetching--tmdb-api)
8. [Caching System — Why Pickle?](#-caching-system--why-pickle)
9. [Web Application Features](#-web-application-features)
10. [Tech Stack](#-tech-stack)
11. [Project Structure](#-project-structure)
12. [Installation & Setup](#-installation--setup)
13. [How to Use](#-how-to-use)
14. [Sample Results](#-sample-results)
15. [Limitations & Future Improvements](#-limitations--future-improvements)
16. [Author](#-author)

---

## 📖 Project Overview

**CineMatch** answers one simple question: *"I liked this movie — what should I watch next?"*

Most people solve this by Googling, asking friends, or spending 20 minutes scrolling through Netflix. CineMatch solves it in under a second by analyzing the **content** of movies — their genre, plot keywords, description, and tagline — and finding other movies that share similar content profiles.

This is not a simple keyword search. The system understands that *"The Dark Knight"* is similar to *"Batman Begins"* not just because both have "Batman" in the plot, but because their entire **content fingerprint** — action, crime, superhero, psychological themes — points in the same direction in a high-dimensional mathematical space.

### What makes this project complete?

- Built **from scratch** — no pre-built recommendation library used
- Complete pipeline: raw CSV → cleaned data → ML model → deployed web app
- Real **TMDB API** integration for official movie posters
- **AI chatbot** with automatic language detection (English / Hinglish)
- **Voice input** support using browser's built-in Speech API
- Sub-2-second response time using pre-computed similarity index
- Interactive **Plotly analytics** for every search result

---

## 🤔 Why Content-Based Filtering?

There are three main approaches to recommendation systems. Understanding why Content-Based Filtering was chosen is important.

### 1. Collaborative Filtering
**How it works:** Finds users similar to you and recommends what they liked.
*"Users who watched Spider-Man also watched Iron Man."*

**Why NOT used here:** Requires user ratings and watch history. A new user with no history gets no recommendations. This project has no user data — only movie metadata.

### 2. Matrix Factorization (SVD, ALS)
**How it works:** Decomposes a user-item rating matrix into latent factors representing hidden patterns.

**Why NOT used here:** Again requires a large matrix of user ratings. Without user interaction data, there is nothing to factorize.

### 3. Content-Based Filtering ✅ **(Chosen)**
**How it works:** Analyzes the **attributes of the movie itself** — genre, plot, keywords — and finds other movies with similar attributes.
*"Spider-Man is an Action + Adventure + Sci-Fi movie about a superhero saving a city. Find other movies with a similar content profile."*

**Why it works perfectly here:**
- No user data needed — works entirely from movie metadata
- No cold start problem — every movie can be recommended from day one
- Transparent and explainable — you can clearly state WHY a movie was recommended
- Scales efficiently — similarity is pre-computed, query is O(1)

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     CineMatch Architecture                      │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   RAW CSV (4803 movies)                                         │
│        │                                                        │
│        ▼                                                        │
│   DATA CLEANING ─────────────────────────── 4,501 movies       │
│   (filter language, parse JSON, fill nulls)                     │
│        │                                                        │
│        ▼                                                        │
│   FEATURE ENGINEERING ─────────── text "soup" per movie        │
│   genres×3 + keywords×2 + overview + tagline                   │
│        │                                                        │
│        ▼                                                        │
│   TF-IDF VECTORIZATION ──────── 4501 × 8000 sparse matrix      │
│   (text → numbers, 8000 features, bigrams)                     │
│        │                                                        │
│        ▼                                                        │
│   COSINE SIMILARITY ────────── similarity score per pair        │
│   (angle between TF-IDF vectors, processed in 500-row chunks)  │
│        │                                                        │
│        ▼                                                        │
│   PRE-COMPUTED INDEX ─────── top-15 neighbours per movie        │
│   sim_index = {movie_idx: [(j, score), ...]}                   │
│        │                                                        │
│        ▼                                                        │
│   PICKLE CACHE ─────── movies_df.pkl + sim_index.pkl           │
│   (saved to disk, reloaded in < 2 seconds on next run)         │
│        │                                                        │
│        ▼                                                        │
│   STREAMLIT WEB APP ──────────────── runs on localhost:8501    │
│   search → O(1) lookup → display posters + charts + chatbot    │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📂 Dataset

**TMDB 5000 Movies Dataset**

| Property | Detail |
|---|---|
| Source | [Kaggle — TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) |
| Raw Size | 4,803 movies |
| After Cleaning | 4,501 English films |
| Format | CSV |

### Key Columns Used

| Column | Type | Used For |
|---|---|---|
| `title` | String | Search, display |
| `id` | Integer | TMDB API poster fetch |
| `genres` | JSON String | Feature engineering |
| `keywords` | JSON String | Feature engineering |
| `overview` | String | Feature engineering |
| `tagline` | String | Feature engineering |
| `vote_average` | Float | Display, Bayesian ranking |
| `vote_count` | Integer | Bayesian ranking |
| `release_date` | String | Year extraction for display |
| `runtime` | Integer | Display on cards |

---

## ⚙️ Complete ML Pipeline — Step by Step

### Step 1 — Data Cleaning

The raw dataset has multiple quality issues that must be resolved before any machine learning can happen.

```python
# Load raw data
df = pd.read_csv("tmdb_5000_movies.csv")

# Filter to English movies only, with valid title and sufficient overview
df = df[
    (df["original_language"] == "en") &
     df["title"].notna() &
    (df["overview"].str.len() > 20)
].copy()

# Remove duplicate titles
df = df.drop_duplicates("title").reset_index(drop=True)

# Fill missing values for text columns
df["overview"] = df["overview"].fillna("")
df["tagline"]  = df["tagline"].fillna("")

# Convert numeric columns safely
for col in ["vote_average", "vote_count", "runtime"]:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
```

**Why filter to English only?**
Non-English movies use different character sets and grammar structures. Mixing languages in TF-IDF creates noise — "La La Land" would show similarity to French movies simply due to the word "La", not actual content similarity.

**Why require overview > 20 characters?**
Movies with descriptions like "N/A" or "No overview available" have no useful content signal. Including them pollutes the similarity scores and wastes vocabulary slots in the TF-IDF model.

**Parsing JSON columns:**

Genres and keywords in the CSV are stored as JSON strings:
```
'[{"id": 28, "name": "Action"}, {"id": 12, "name": "Adventure"}]'
```

```python
def parse_names(val, key="name", limit=5):
    try:
        return [x[key] for x in json.loads(val)[:limit] if key in x]
    except:
        return []

df["genres_list"]   = df["genres"].apply(lambda x: parse_names(x, "name", 5))
df["keywords_list"] = df["keywords"].apply(lambda x: parse_names(x, "name", 8))
# Result: ["Action", "Adventure", "Science Fiction"]
```

---

### Step 2 — Feature Engineering & Text Soup

**The Core Idea:** Every movie must be represented as a single text string that captures all its important content signals. This string is called the "soup".

```python
def make_soup(row):
    # Step 1: Remove spaces from multi-word genre/keyword names
    # "Science Fiction" → "ScienceFiction" (one token, not two)
    g  = " ".join(g.replace(" ", "") for g in row["genres_list"])
    k  = " ".join(k.replace(" ", "") for k in row["keywords_list"])

    # Step 2: Clean text — remove special characters, lowercase
    o  = re.sub(r"[^a-zA-Z0-9 ]", " ", row["overview"]).lower()
    tl = re.sub(r"[^a-zA-Z0-9 ]", " ", row["tagline"]).lower()

    # Step 3: Combine with repetition for importance weighting
    return f"{g} {g} {g}  {k} {k}  {o}  {tl}"
                 #  ↑×3         ↑×2
```

**Example soup for "The Dark Knight":**
```
Action Crime Drama Thriller  Action Crime Drama Thriller  Action Crime Drama Thriller
joker batman villain gotham hero dccomics  joker batman villain gotham hero dccomics
when the menace known as the joker wreaks havoc and chaos on the people of gotham
the city batman must accept one of the greatest psychological tests of his ability
why so serious
```

**Why repeat genres 3 times and keywords 2 times?**

TF-IDF computes a term's importance partly based on how frequently it appears in the document (TF score). By repeating genres 3 times, we artificially increase their TF score, making genre matching contribute 3× more to the final similarity than a random word in the overview.

Without repetition, the word "explosion" from an overview description would carry the same mathematical weight as the genre "Action". That is incorrect — genre is far more important for content similarity than individual plot words.

**Why join multi-word names as one token?**

TF-IDF splits text on whitespace. "Science Fiction" becomes two tokens: "science" and "fiction". The token "science" would match with a documentary about science, creating false similarity. "ScienceFiction" as one token only matches movies that genuinely have that genre.

---

### Step 3 — TF-IDF Vectorization (Why and How)

**The Problem:** Machine learning cannot process raw text. We need to convert each movie's soup into a numeric vector that mathematically represents its content.

**Why not just count words (Bag of Words)?**

A simple word count treats all words equally. The word "the" appears in every single movie's description — it tells us nothing about content. The word "vibranium" appears only in Black Panther movies — it is highly informative. We need a method that rewards rare, specific words and penalizes common ones.

**That method is TF-IDF: Term Frequency × Inverse Document Frequency.**

#### TF — Term Frequency

Measures how often a word appears in **one specific movie's** soup.

```
TF(word, movie) = count of word in movie / total words in movie
```

We use **Sublinear TF** to prevent one very frequent word from dominating:
```
TF_sublinear = 1 + log(raw_count)
```

| Raw Count | Normal TF | Sublinear TF |
|---|---|---|
| 1 | 1.000 | 1.000 |
| 10 | 10.000 | 3.303 |
| 100 | 100.000 | 5.605 |

A word appearing 100 times is NOT 100× more important than one appearing once. Sublinear TF compresses this to a realistic 5.6× more important.

#### IDF — Inverse Document Frequency

Measures how **rare** a word is across **all 4,501 movies**.

```
IDF(word) = log(Total movies / Number of movies containing this word)
```

| Word | Movies Containing It | IDF Score | Meaning |
|---|---|---|---|
| "movie" | ~4,000 | log(4501/4000) ≈ 0.12 | Near zero → useless |
| "superhero" | ~80 | log(4501/80) ≈ 4.03 | High → informative |
| "vibranium" | ~3 | log(4501/3) ≈ 7.31 | Very high → unique |

Words that appear in every movie have low IDF. Words unique to a few movies have high IDF and strongly influence similarity.

#### Final TF-IDF Score

```
TF-IDF(word, movie) = TF(word, movie) × IDF(word)
```

#### Implementation

```python
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(
    max_features=8000,    # Top 8000 most informative terms kept
    sublinear_tf=True,    # Use 1+log(TF) to dampen frequency effect
    stop_words="english", # Remove: the, is, a, and, of, to, in ...
    ngram_range=(1, 2)    # Include single words AND two-word phrases
)

matrix = tfidf.fit_transform(df["soup"])
# Output: sparse matrix of shape (4501, 8000)
# Each row = one movie's TF-IDF vector
# Each column = one word/phrase in the vocabulary
```

**Why max_features=8000?**

The full vocabulary across all 4,501 movie soups contains 50,000+ unique words. Most are rare, misspelled, or carry no meaning. Limiting to the top 8,000 most informative terms removes noise, reduces memory usage from ~1.6 GB to ~288 MB, and speeds up similarity computation significantly.

**Why ngram_range=(1, 2)?**

Unigrams (single words) miss important meaning. "Dark Knight" means something completely different from "Dark" and "Knight" separately. Bigrams (2-word combinations) capture these phrases, so the vocabulary includes "dark", "knight", and "dark knight" as three distinct features — giving much richer content representation.

---

### Step 4 — Cosine Similarity (Why and How)

After TF-IDF, every movie is a **vector of 8,000 numbers** in a high-dimensional space. We need a way to measure how similar two of these vectors are.

**Why not Euclidean Distance?**

Euclidean distance measures the straight-line distance between two vectors. A movie with a long overview naturally has higher TF values across many dimensions — simply because there are more words, not because it's more similar. This creates a length bias where long-overview movies always appear "far" from short-overview movies even if they cover the same themes.

**Why Cosine Similarity?**

Cosine similarity measures the **angle** between two vectors, not the distance. It is completely **length-independent** — only the direction (content composition) matters.

```
cosine_similarity(A, B) = (A · B) / (‖A‖ × ‖B‖)

where:
  A · B  = dot product = sum of (A[i] × B[i]) for all 8000 dimensions
  ‖A‖    = magnitude of A = sqrt(sum of A[i]²)
  ‖B‖    = magnitude of B = sqrt(sum of B[i]²)

Result: a value between 0 and 1
```

**Intuition:**

Imagine movies as arrows pointing out from the origin in 8,000-dimensional space. Movies with similar genre/keyword/plot profiles point in roughly the same direction. The angle between them is small → cosine of a small angle is close to 1 → high similarity. Movies about completely different topics point in different directions → angle near 90° → cosine ≈ 0.

```
Angle = 0°   → cos = 1.0  → Identical content
Angle = 45°  → cos = 0.7  → Very similar
Angle = 90°  → cos = 0.0  → No content overlap
Angle = 180° → cos = -1.0 → (Impossible with TF-IDF — all values ≥ 0)
```

#### Implementation with Memory Management

```python
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

n     = len(df)   # 4,501 movies
top_k = 15        # Store only top 15 per movie
chunk = 500       # Process 500 rows at a time

sim_index = {}    # {movie_idx: [(similar_idx, score), ...]}

for start in range(0, n, chunk):
    end = min(start + chunk, n)

    # Compare rows [start:end] against ALL movies
    block = cosine_similarity(matrix[start:end], matrix)
    # block shape: (500, 4501) — 500 movies × 4501 similarity scores

    for li, gi in enumerate(range(start, end)):
        row   = block[li]                            # 4501 scores for this movie
        top_j = np.argsort(row)[::-1]               # Sort descending by score
        top_j = [j for j in top_j if j != gi][:top_k]  # Exclude self, keep top 15
        sim_index[gi] = [(int(j), round(float(row[j]), 4)) for j in top_j]
```

**Why process in chunks of 500?**

Computing the full 4,501 × 4,501 matrix at once requires storing **~162 MB** of float data simultaneously. Processing 500 rows at a time keeps peak memory usage at **~18 MB** per chunk — making this feasible on any standard laptop. The results are stored incrementally into `sim_index`.

**Why store only top-15?**

We never show more than 15 recommendations. Storing all 4,500 similar movies per movie would use unnecessary memory and disk space. Top-15 reduces the dictionary size from ~162 MB to approximately 1.5 MB.

---

### Step 5 — Pre-Computed Similarity Index

The final `sim_index` dictionary looks like this:

```python
sim_index = {
    0:    [(557, 0.4589), (1234, 0.3105), (892, 0.2870), ...],  # Movie 0's top 15
    1:    [(892, 0.4073), (445,  0.3980), (203, 0.3512), ...],  # Movie 1's top 15
    ...
    4500: [(203, 0.2910), (1876, 0.2714), (99,  0.2201), ...],  # Last movie's top 15
}
```

**Query at runtime:**

```python
def get_recommendations(title, df, sim_index, top_n=10):
    # Find the movie's row index in the DataFrame
    idx   = find_title_index(title, df)     # O(n) — one-time search

    # Retrieve pre-computed similar movies — INSTANT
    pairs = sim_index[idx][:top_n]          # O(1) dictionary lookup

    # Build result DataFrame
    return pd.DataFrame([
        {**df.iloc[j].to_dict(), "similarity": score, "rank": rank+1}
        for rank, (j, score) in enumerate(pairs)
    ])
```

**Without pre-computation:** Every search query requires computing cosine similarity against all 4,500 movies in real time → ~36 million floating point multiplications → **several seconds per query**.

**With pre-computation:** Every search query is a **single dictionary lookup** → **microseconds per query**.

---

### Step 6 — Bayesian Weighted Ranking

The similarity index tells us *which movies are most content-similar*. But for the **Popular Picks** home screen, we need to rank movies by quality — fairly.

**The Problem with Simple Averages:**

A movie with 5 votes and a 10/10 rating should NOT rank above a movie with 50,000 votes and an 8.5/10 rating. A 5-vote sample is statistically unreliable.

**Solution — IMDb's Bayesian Weighted Formula:**

```
wscore = (v / (v + m)) × R  +  (m / (v + m)) × C

where:
  v = vote_count of this movie
  m = minimum votes threshold (25th percentile of all vote counts)
  R = vote_average of this movie (its own rating)
  C = mean rating across all 4,501 movies (global average ≈ 6.4)
```

**How the math works:**

- When `v` is **small** (few votes): the weight `m/(v+m)` is large → score is pulled toward global average `C`. The movie hasn't proved itself yet.
- When `v` is **large** (many votes): the weight `v/(v+m)` dominates → score reflects the movie's actual rating `R`. The movie has earned its place.

```python
C = df["vote_average"].mean()           # Global mean ≈ 6.4
m = df["vote_count"].quantile(0.25)    # 25th percentile vote count

df["wscore"] = (
    (df["vote_count"] / (df["vote_count"] + m)) * df["vote_average"] +
    (m / (df["vote_count"] + m)) * C
)
```

This is exactly how IMDb computes its Top 250 movies list.

---

## 🤖 AI Chatbot — Logic Behind It

The chatbot understands natural language movie queries without any external AI API. It uses a structured rule-based NLP approach.

### Language Detection

```python
HINDI_MARKERS = {
    'kya', 'hai', 'ka', 'ki', 'ko', 'batao', 'bata', 'karo',
    'jaisi', 'jaisa', 'mein', 'se', 'aur', 'nahi', 'yaar',
    'dekho', 'dekhu', 'pooch', 'kaun', 'kaunsa', 'bahut', ...
}

def is_hinglish(text):
    words = set(re.sub(r"[^a-zA-Z ]", " ", text.lower()).split())
    return bool(words & HINDI_MARKERS)
```

If any Hindi marker words are detected in the query → respond in Hinglish. Otherwise → respond in English. Same data, same logic, different language in the response.

### Intent Classification

Every user message is classified into one of 6 intents:

| Intent | Trigger Words | What the Bot Returns |
|---|---|---|
| `genre` | "genre", "type", "kaunsa", "what genre" | Colored genre pills with descriptions |
| `rating` | "rating", "imdb", "score", "kitne" | Big rating number, stars, verdict |
| `recommend` | "suggest", "similar", "jaisi", "like this" | Top 6 similar movies with cards |
| `info` | "tell me", "about", "batao", "details" | Full movie overview + metadata |
| `best_in_genre` | "best" + genre name | Top-rated movies in that genre by wscore |
| `greeting` | "hi", "hello", "namaste" | Welcome message with instructions |

### Movie Name Extraction from Free Text

```python
def find_movie(text, df):
    t = text.lower().strip()
    titles_lc = [title.lower() for title in df["title"].tolist()]

    # Priority 1: Exact title match
    for i, tl in enumerate(titles_lc):
        if tl == t:
            return df["title"].iloc[i], i

    # Priority 2: Title is a substring of the query
    # Take the LONGEST match to avoid false positives
    # e.g., "Spider-Man" should win over "Man" when query is "Spider-Man jaisi movies"
    candidates = [
        (df["title"].iloc[i], i, len(tl))
        for i, tl in enumerate(titles_lc)
        if len(tl) >= 4 and tl in t
    ]
    if candidates:
        candidates.sort(key=lambda x: -x[2])
        return candidates[0][0], candidates[0][1]

    return None, None
```

### Voice Input — Web Speech API

The microphone button is injected as an HTML component via `streamlit.components.v1`:

```javascript
const recognition = new (window.SpeechRecognition ||
                         window.webkitSpeechRecognition)();
recognition.lang = "en-IN";  // Indian English + Hindi support

recognition.onresult = (event) => {
    const transcript = event.results[0][0].transcript;
    // Pass transcript back to Streamlit via URL query parameter
    const url = new URL(window.parent.location.href);
    url.searchParams.set("mic_input", transcript);
    window.parent.location.href = url.toString();
    // This triggers a Streamlit page rerun with mic_input available
};
```

Streamlit picks up the query parameter:
```python
if "mic_input" in st.query_params:
    mic_text = st.query_params["mic_input"]
    del st.query_params["mic_input"]
    # mic_text is treated exactly like typed input
```

---

## 🖼️ Movie Poster Fetching — TMDB API

The TMDB dataset already contains a TMDB `id` for every movie. This allows direct poster lookup without any searching.

```python
TMDB_API_TOKEN = "your_bearer_token"
TMDB_IMG_BASE  = "https://image.tmdb.org/t/p/w500"

@st.cache_data(ttl=86400 * 30)  # Cache poster URLs for 30 days
def fetch_poster(title: str, tmdb_id: int = 0):

    # Method 1: Direct ID lookup — fastest and most accurate
    if tmdb_id > 0:
        r = requests.get(
            f"https://api.themoviedb.org/3/movie/{tmdb_id}",
            headers={"Authorization": f"Bearer {TMDB_API_TOKEN}"},
            timeout=8,
        )
        if r.status_code == 200:
            path = r.json().get("poster_path")
            if path:
                return f"{TMDB_IMG_BASE}{path}"

    # Method 2: Title search fallback — for movies where ID fails
    r = requests.get(
        "https://api.themoviedb.org/3/search/movie",
        headers={"Authorization": f"Bearer {TMDB_API_TOKEN}"},
        params={"query": title, "language": "en-US"},
        timeout=8,
    )
    for result in r.json().get("results", [])[:3]:
        path = result.get("poster_path")
        if path:
            return f"{TMDB_IMG_BASE}{path}"

    return None  # Placeholder shown if no poster found
```

**Why Bearer Token over API Key?**
TMDB's v4 API uses Bearer token authentication. It is more reliable, not exposed in URL parameters (security), and is the current recommended approach by TMDB documentation.

**Why cache for 30 days?**
Movie posters never change. Fetching the same poster URL repeatedly wastes API calls and slows the app. `@st.cache_data(ttl=86400*30)` stores the URL in memory for 30 days — each poster is fetched exactly once per month.

---

## 💾 Caching System — Why Pickle?

Building the TF-IDF model and computing cosine similarity for 4,501 movies takes approximately **30 seconds**. This process cannot run every time the app loads.

**Solution: Serialize the processed data to disk using Python's built-in `pickle` module.**

```python
# After building the model — save to disk
with open("movies_df.pkl", "wb") as f:
    pickle.dump(df_out, f, protocol=4)  # 'wb' = write binary

with open("sim_index.pkl", "wb") as f:
    pickle.dump(sim_index, f, protocol=4)

# On every subsequent run — load instantly
if pkl_movies.exists() and pkl_sim.exists():
    with open("movies_df.pkl", "rb") as f:  # 'rb' = read binary
        df = pickle.load(f)
    with open("sim_index.pkl", "rb") as f:
        sim_index = pickle.load(f)
    return df, sim_index  # Skip all ML processing
```

| Run | Action | Time |
|---|---|---|
| First run | Build TF-IDF + compute similarity + save pkl | ~30 seconds |
| Every subsequent run | Load from pkl files | < 2 seconds |

**Why Pickle over JSON or CSV?**

Pickle preserves Python objects exactly as they are — including the nested dictionary structure of `sim_index`, NumPy float64 values, and Pandas DataFrames with their dtypes. JSON cannot serialize NumPy floats. CSV cannot represent nested dictionaries. Pickle is the natural choice for Python-to-Python serialization.

**Additional caching with `@st.cache_resource`:**

Streamlit re-runs the entire Python script on every user interaction. Without `@st.cache_resource`, even loading from pickle would happen on every button click.

```python
@st.cache_resource(show_spinner="🎬 Building recommendation model...")
def load_data():
    # This entire function runs ONCE and is cached in memory
    # Subsequent calls return the cached result instantly
    ...
```

---

## 🖥️ Web Application Features

### Recommendation Cards

Each recommended movie card displays:
- Official poster from TMDB API (fallback: gradient placeholder with initials)
- Rank badge and TMDB rating
- Release year and runtime
- Genre chips with unique colors per genre
- Plot overview (first 300 characters)
- Keyword tags
- Similarity score with colored progress bar

### Similarity Score Color Logic

```python
# Score ranges mapped to colors for instant visual understanding
bar_color = (
    "#2ecc71" if score > 0.30 else   # Green  — High similarity
    "#f5c518" if score > 0.15 else   # Yellow — Medium similarity
    "#e67e22"                        # Orange — Low similarity
)
pct = min(100, int(score / 0.55 * 100))
# 0.55 treated as 100% because movie similarity rarely exceeds 0.55
```

### Analysis Tab — 4 Interactive Plotly Charts

| Chart | X-Axis | Y-Axis | Purpose |
|---|---|---|---|
| Horizontal Bar | Cosine Similarity Score | Movie title | Compare similarity of all results |
| Histogram | TMDB Rating | Count | Distribution of recommended movie quality |
| Donut Pie | Genre | Count | Genre composition of recommendations |
| Scatter Plot | Release Year | Cosine Similarity | Explore if similar movies cluster by era |

### Fuzzy Search Autocomplete

```python
def fuzzy_suggestions(query, df, limit=8):
    q   = query.lower().strip()
    out = []
    for title in df["title"].tolist():
        tl = title.lower()
        if tl.startswith(q):       out.append((title, 3))  # Highest priority
        elif f" {q}" in tl:        out.append((title, 2))  # Word boundary match
        elif q in tl:              out.append((title, 1))  # Substring match
    out.sort(key=lambda x: -x[1])
    return [t for t, _ in out[:limit]]
```

---

## 🛠️ Tech Stack

| Category | Technology | Why This Choice |
|---|---|---|
| **Language** | Python 3.9+ | Rich ML/data science ecosystem, simple syntax |
| **Web Framework** | Streamlit | Build interactive data apps with pure Python — no HTML/JS needed |
| **Vectorization** | scikit-learn TfidfVectorizer | Battle-tested, handles sparse matrices efficiently |
| **Similarity** | scikit-learn cosine_similarity | Optimized for sparse matrix operations |
| **Data Processing** | Pandas | DataFrame operations, JSON parsing, filtering |
| **Math** | NumPy | Fast array operations, argsort for ranking |
| **Visualization** | Plotly | Interactive charts with hover, zoom, pan |
| **Posters** | TMDB REST API | Official high-quality movie posters |
| **Serialization** | Pickle | Fast Python-native object serialization |
| **UI Styling** | HTML + CSS (injected) | Custom dark theme beyond Streamlit defaults |
| **Voice** | Web Speech API | Browser-native speech recognition — no API key needed |

---

## 📁 Project Structure

```
CineMatch/
│
├── app.py                    ← Complete application (single file)
│   ├── Data loading + ML pipeline
│   ├── Recommendation engine
│   ├── TF-IDF + Cosine Similarity
│   ├── AI Chatbot (language detection + intent classification)
│   ├── TMDB API poster fetching
│   ├── Plotly chart generation
│   └── Streamlit UI (search, cards, tabs, sidebar)
│
├── tmdb_5000_movies.csv      ← Source dataset (download from Kaggle)
│
├── movies_df.pkl             ← Auto-generated: cleaned movie DataFrame
│   └── Created on first run, reloaded on subsequent runs
│
├── sim_index.pkl             ← Auto-generated: similarity dictionary
│   └── {movie_idx: [(similar_idx, score), ...]} for all 4501 movies
│
├── requirements.txt          ← Python package dependencies
│
└── README.md                 ← This documentation
```

> **Important:** Delete `movies_df.pkl` and `sim_index.pkl` whenever you change the dataset or upgrade pandas/numpy, as pickle files are version-specific.

---

## ⚙️ Installation & Setup

### Prerequisites

- Python 3.9 or higher
- pip

### Step 1 — Clone the Repository

```bash
git clone https://github.com/Rohitroy1037/CineMatch.git
cd CineMatch
```

### Step 2 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3 — Download the Dataset

1. Visit [Kaggle TMDB Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)
2. Download `tmdb_5000_movies.csv`
3. Place it in the `CineMatch/` folder

### Step 4 — Run the Application

```bash
streamlit run app.py
```

Open your browser → `http://localhost:8501`

**First run:** ~30 seconds (builds TF-IDF model + computes all similarities)
**Every run after:** < 2 seconds (loads from pickle cache)

### requirements.txt

```
streamlit>=1.28.0
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.2.0
plotly>=5.0.0
requests>=2.28.0
```

---

## 🎮 How to Use

### Finding Movie Recommendations

1. Type any movie name in the search bar
2. Select from the autocomplete dropdown
3. Click **SEARCH**
4. Browse recommendations in the **🎬 RECOMMENDATIONS** tab
5. See analytics in the **📊 ANALYSIS** tab
6. Read algorithm details in the **🔬 MODEL DETAILS** tab

### Using the AI Chatbot

Switch to the **🤖 AI CHATBOT** tab and type in English or Hinglish:

```
"What genre is Interstellar?"           → Genre: Sci-Fi, Adventure, Drama
"IMDB rating of The Dark Knight?"       → 9.0/10 ★★★★★ Outstanding!
"Suggest movies similar to Avatar"      → Top 6 with similarity scores
"Tell me about Inception"               → Full plot + genres + rating
"Best horror movies"                    → Top rated horror films
"Avengers ka genre kya hai?"            → Hinglish response
"Action movies recommend karo"          → Hinglish recommendations
```

### Voice Input

1. Click the **🎤 Speak** button in the chatbot
2. Allow microphone access when prompted
3. Speak your question naturally
4. The transcript appears and submits automatically

> Works best in **Google Chrome**. Firefox has limited Web Speech API support.

### Sidebar Controls

| Control | Function |
|---|---|
| **Top-N Slider** | Adjust number of recommendations (5–15) |
| **🔄 Reload Posters** | Clear poster cache and re-fetch fresh from TMDB |

---

## 📈 Sample Results

### Recommendation Quality

| Input Movie | #1 Recommendation | Score | Why |
|---|---|---|---|
| Spider-Man | Spider-Man 2 | 0.4589 | Same franchise, identical genre + keyword profile |
| The Dark Knight | The Dark Knight Rises | 0.4073 | Same franchise, Crime/Action/Drama overlap |
| The Avengers | Captain America: Winter Soldier | 0.4431 | Same MCU universe keywords + Action/Sci-Fi genres |
| Inception | Minority Report | 0.2350 | Sci-Fi + psychological thriller + mind-bending plot |
| Harry Potter | Chamber of Secrets | 0.4200 | Identical franchise + Fantasy/Family genre overlap |

### Why Similarity Scores are Between 0.2–0.5

A score of 0.45 is actually **very high** for movie similarity. Movies are naturally diverse — even movies in the same franchise have different subplots, supporting characters, and keywords. A score of 1.0 would mean two movies are literally identical. In practice, 0.40+ indicates a very strong content match and 0.20+ indicates meaningful thematic similarity.

---

## ⚠️ Limitations & Future Improvements

### Current Limitations

| Limitation | Explanation |
|---|---|
| Dataset ends at 2016 | TMDB 5000 dataset only covers movies up to 2016 |
| No personalization | No user login or watch history tracking |
| Rule-based chatbot | Cannot handle complex or ambiguous multi-turn conversations |
| Pickle version sensitivity | .pkl files must be rebuilt if pandas/numpy version changes |
| English-only ML model | Non-English movie content is excluded |

### Future Improvements

- **Hybrid System:** Combine content-based + collaborative filtering using Matrix Factorization (SVD) for higher accuracy
- **Live Dataset:** Connect to TMDB API directly to fetch movies released after 2016
- **User Profiles:** Allow users to rate movies and train personalized models
- **BERT Embeddings:** Replace TF-IDF with sentence transformers for semantic similarity
- **LLM Chatbot:** Replace rule-based chatbot with an actual language model
- **Cloud Deployment:** Host on Streamlit Cloud or AWS EC2 for public access

---

## 👨‍💻 Author

**Rohit Kumar Roy**
B.Tech CSE — Lovely Professional University

[![LinkedIn](https://img.shields.io/badge/LinkedIn-rohit1037-0A66C2?style=flat-square&logo=linkedin)](https://www.linkedin.com/in/rohit1037)
[![GitHub](https://img.shields.io/badge/GitHub-Rohitroy1037-181717?style=flat-square&logo=github)](https://github.com/Rohitroy1037)
[![Email](https://img.shields.io/badge/Email-rohitroy1037%40gmail.com-EA4335?style=flat-square&logo=gmail)](mailto:rohitroy1037@gmail.com)

---

## 📄 License

This project is licensed under the **MIT License** — free to use, copy, modify, and distribute with attribution.

---

<div align="center">

**⭐ If this project helped you, please give it a star on GitHub!**

*Made with ❤️ by Rohit Kumar Roy*

</div>
