"""
app.py
A one-page Streamlit app. The user picks a movie and gets similar ones,
shown as a table and a bar chart.

Run with:  streamlit run app.py

Course:  COMP-212L (Programming for AI Lab)
Member:  Ali Sufian  -  Backend / Interface
"""

import os

import matplotlib.pyplot as plt
import streamlit as st

from data import MovieData
from recommender import Recommender

# Where the two CSV files live.
MOVIES_CSV = os.path.join("data", "tmdb_5000_movies.csv")
CREDITS_CSV = os.path.join("data", "tmdb_5000_credits.csv")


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

# 1 + 2. Title and one-line description.
st.title("Movie Recommender")
st.write("Pick a movie you liked and get similar ones.")

# 3. Searchable dropdown with nothing selected at the start.
selected = st.selectbox(
    "Choose a movie",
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

        # 6. Results table: Rank, Title, Year, Genres, Similarity (3 decimals).
        table = results.copy()
        table.insert(0, "Rank", range(1, len(table) + 1))
        table["score"] = table["score"].map(lambda s: f"{s:.3f}")
        table = table.rename(columns={
            "title": "Title",
            "year": "Year",
            "genres": "Genres",
            "score": "Similarity",
        })
        st.dataframe(table, hide_index=True)

        # 7. Horizontal bar chart with the highest score at the top.
        fig, ax = plt.subplots()
        titles = list(results["title"])[::-1]   # reverse so the best is on top
        scores = list(results["score"])[::-1]
        ax.barh(titles, scores)
        ax.set_xlabel("Similarity")
        ax.set_title("Similarity scores")
        st.pyplot(fig)
