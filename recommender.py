"""
recommender.py
Turns each movie's tags into TF-IDF vectors, builds one cosine-similarity
matrix, and returns the most similar movies for any selected title.

Course:  COMP-212L (Programming for AI Lab)
Member:  Abdullah Mushtaq  -  Algorithm / Logic
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class Recommender:
    """Builds the similarity model and recommends similar movies."""

    def __init__(self, df):
        # Keep a clean copy with a fresh 0..N-1 index.
        self.df = df.reset_index(drop=True)

        # 1. Turn the tags text into TF-IDF vectors.
        #    max_features=5000 keeps the 5000 most useful words.
        #    stop_words="english" drops common words like "the" and "and".
        vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
        matrix = vectorizer.fit_transform(self.df["tags"])

        # 2. Use float32 to save memory, then build the cosine-similarity
        #    matrix. Entry [i][j] is how similar movie i is to movie j (0..1).
        matrix = matrix.astype(np.float32)
        self.similarity = cosine_similarity(matrix)

        # 3. Remember the row number of each label for a fast lookup.
        self.label_to_index = {label: i
                               for i, label in enumerate(self.df["label"])}

    def recommend(self, label, n=10):
        """Return the `n` most similar movies to the given label.

        The result is a DataFrame with columns: title, year, genres, score,
        sorted by score from highest to lowest. The selected movie itself is
        never included. An unknown label raises a ValueError.
        """
        if label not in self.label_to_index:
            raise ValueError("Unknown movie label: " + str(label))

        index = self.label_to_index[label]

        # Pair every movie with its similarity score to the selected movie.
        scores = list(enumerate(self.similarity[index]))

        # Sort so the most similar movies come first.
        scores.sort(key=lambda pair: pair[1], reverse=True)

        results = []
        for other_index, score in scores:
            if other_index == index:
                continue  # never recommend the movie the user picked
            row = self.df.iloc[other_index]
            results.append({
                "title": row["title"],
                "year": row["year"],
                "genres": row["genres_readable"],
                "score": float(score),
            })
            if len(results) == n:
                break

        return pd.DataFrame(results, columns=["title", "year", "genres", "score"])
