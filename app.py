"""
app.py
A one-page Streamlit app. The user picks a movie and gets similar ones,
shown as a table and a bar chart.

Run with:  streamlit run app.py

Course:  COMP-212L (Programming for AI Lab)
Member:  Ali Sufian  -  Backend / Interface
"""

import os

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from data import MovieData
from recommender import Recommender

# Where the two CSV files live.
MOVIES_CSV = os.path.join("data", "tmdb_5000_movies.csv")
CREDITS_CSV = os.path.join("data", "tmdb_5000_credits.csv")

# Page setup (title shown on the browser tab + wide, centered content).
st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="centered")

# A little styling so the page looks modern. (The core project runs fine
# without this; it is purely for presentation.)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }

    .stApp {
        background:
            radial-gradient(1100px 550px at 8% -10%, #2a2a72 0%, rgba(42,42,114,0) 55%),
            radial-gradient(900px 480px at 112% 8%, rgba(255,75,110,0.22) 0%, rgba(255,75,110,0) 50%),
            linear-gradient(160deg, #0b0f1a 0%, #0e1117 100%);
    }

    .hero {
        background: linear-gradient(120deg, #ff4b6e 0%, #a239ea 50%, #4b6cff 100%);
        padding: 2.2rem 2rem;
        border-radius: 20px;
        text-align: center;
        box-shadow: 0 18px 40px rgba(162,57,234,0.35);
        margin-bottom: 1.6rem;
    }
    .hero h1 { color: #fff; font-weight: 800; font-size: 2.6rem; margin: 0; letter-spacing: -1px; }
    .hero p  { color: rgba(255,255,255,0.92); font-size: 1.05rem; margin: 0.5rem 0 0; }

    .stButton > button {
        background: linear-gradient(120deg, #ff4b6e, #a239ea);
        color: #fff; border: none; border-radius: 12px;
        padding: 0.6rem 1.8rem; font-weight: 600; font-size: 1rem;
        transition: transform .15s ease, box-shadow .15s ease;
        box-shadow: 0 8px 20px rgba(255,75,110,0.30);
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 28px rgba(162,57,234,0.45);
        color: #fff;
    }

    [data-testid="stMetric"] {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.09);
        padding: 1rem 1.1rem; border-radius: 16px;
    }
    [data-testid="stMetricValue"] { color: #ff85a1; font-weight: 700; }

    .section-title {
        font-weight: 700; font-size: 1.3rem;
        margin: 1.6rem 0 0.6rem; color: #fafafa;
    }
    .footer {
        text-align: center; color: rgba(255,255,255,0.5);
        font-size: 0.85rem; margin-top: 2.5rem; padding-top: 1rem;
        border-top: 1px solid rgba(255,255,255,0.08);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    """Load the data and build the recommender once, then reuse it.

    st.cache_resource makes Streamlit keep this heavy object in memory,
    so the model is not rebuilt every time the page updates.
    """
    data = MovieData(MOVIES_CSV, CREDITS_CSV)
    return Recommender(data.df)


# Stop early with a clear message if a data file is missing.
for path in (MOVIES_CSV, CREDITS_CSV):
    if not os.path.exists(path):
        st.error(
            "Missing data file: " + path + "\n\n"
            "Please put the TMDB CSV files inside the 'data' folder next to "
            "app.py:\n\n"
            "- data/tmdb_5000_movies.csv\n"
            "- data/tmdb_5000_credits.csv"
        )
        st.stop()

recommender = load_model()
labels = sorted(recommender.df["label"])  # all movie labels, A to Z

# 1 + 2. Title and one-line description (inside a styled hero banner).
st.markdown(
    """
    <div class="hero">
        <h1>🎬 Movie Recommender</h1>
        <p>Pick a movie you liked and get similar ones.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# 3. Searchable dropdown with nothing selected at the start.
selected = st.selectbox(
    "🎞️ Choose a movie",
    labels,
    index=None,
    placeholder="Type to search for a movie...",
)

# 4. How many recommendations to show.
n = st.slider("Number of recommendations", min_value=5, max_value=20, value=10)

# 5. The Recommend button.
if st.button("Recommend"):
    if selected is None:
        st.warning("Please select a movie first.")
    else:
        results = recommender.recommend(selected, n=n)

        # Small summary cards above the results.
        top = results.iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("🏆 Top match", top["title"])
        c2.metric("🎯 Best similarity", f"{top['score']:.3f}")
        c3.metric("🎞️ Shown", len(results))

        # 6. Results table: Rank, Title, Year, Genres, Similarity (3 decimals).
        st.markdown('<div class="section-title">Your recommendations</div>',
                    unsafe_allow_html=True)
        table = results.copy()
        table.insert(0, "Rank", range(1, len(table) + 1))
        table = table.rename(columns={
            "title": "Title",
            "year": "Year",
            "genres": "Genres",
            "score": "Similarity",
        })
        st.dataframe(
            table,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Rank": st.column_config.NumberColumn("Rank", width="small"),
                "Similarity": st.column_config.ProgressColumn(
                    "Similarity",
                    format="%.3f",
                    min_value=0.0,
                    max_value=float(table["Similarity"].max()),
                ),
            },
        )

        # 7. Horizontal bar chart with the highest score at the top.
        st.markdown('<div class="section-title">Similarity chart</div>',
                    unsafe_allow_html=True)
        titles = list(results["title"])[::-1]    # reverse so the best is on top
        scores = list(results["score"])[::-1]

        fig, ax = plt.subplots(figsize=(7, 4.2))
        fig.patch.set_alpha(0.0)
        ax.set_facecolor("none")

        colors = plt.cm.plasma(np.linspace(0.15, 0.85, len(scores)))
        bars = ax.barh(titles, scores, color=colors, edgecolor="none")

        # Write the score at the end of each bar.
        for bar, score in zip(bars, scores):
            ax.text(bar.get_width() + 0.004,
                    bar.get_y() + bar.get_height() / 2,
                    f"{score:.3f}", va="center", ha="left",
                    color="#cfd3dc", fontsize=8)

        ax.set_xlabel("Similarity", color="#cfd3dc")
        ax.set_title("Similarity scores", color="#fafafa", fontweight="bold")
        ax.tick_params(colors="#cfd3dc")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.margins(x=0.14)

        st.pyplot(fig)

# A small footer with the project details.
st.markdown(
    """
    <div class="footer">
        COMP-212L · Content-Based Movie Recommender<br>
        Ali Sufian · Muneeb Gulistan
    </div>
    """,
    unsafe_allow_html=True,
)
