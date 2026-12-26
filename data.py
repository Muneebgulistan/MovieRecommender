"""
data.py
Loads and cleans the TMDB movie data, then builds one tidy DataFrame
that the recommender can use.

Course:  COMP-212L (Programming for AI Lab)
Member:  Muneeb Gulistan  -  Data / Pipeline
"""

import json
import re

import pandas as pd


def clean_name(text):
    """Lowercase a name and keep only letters and numbers.

    Example: "Tom Hanks" becomes "tomhanks".
    This keeps a person or tag as a single word so TF-IDF treats it
    as one token instead of several common words.
    """
    text = text.lower()
    return re.sub(r"[^a-z0-9]", "", text)


def parse_names(json_text, limit=None):
    """Turn a TMDB JSON string into a list of cleaned names.

    The genres, keywords and cast columns are stored as JSON text, e.g.
    '[{"id": 28, "name": "Action"}, ...]'. We read it with json.loads and
    pull out each "name". If the value is missing or malformed we simply
    return an empty list so the program never crashes.
    """
    try:
        items = json.loads(json_text)
    except (TypeError, ValueError):
        return []

    if not isinstance(items, list):
        return []

    if limit is not None:
        items = items[:limit]

    names = []
    for item in items:
        if isinstance(item, dict):
            name = item.get("name", "")
            if name:
                names.append(clean_name(name))
    return names


def readable_genres(json_text):
    """Return genres as a human-readable string, e.g. "Action, Adventure".

    This keeps the original spacing and capitalization for display,
    unlike the cleaned names used for the tags.
    """
    try:
        items = json.loads(json_text)
    except (TypeError, ValueError):
        return ""

    if not isinstance(items, list):
        return ""

    names = [item.get("name", "") for item in items
             if isinstance(item, dict) and item.get("name")]
    return ", ".join(names)


class MovieData:
    """Loads the two CSV files and builds one clean DataFrame.

    After creating the object, the cleaned table is available as `self.df`.
    """

    def __init__(self, movies_path, credits_path):
        self.movies_path = movies_path
        self.credits_path = credits_path
        self.df = self._build()

    def _get_year(self, release_date):
        """Return the 4-digit year as text, or "Unknown year" if missing."""
        if isinstance(release_date, str) and len(release_date) >= 4:
            start = release_date[:4]
            if start.isdigit():
                return start
        return "Unknown year"

    def _build(self):
        # 1. Load both CSV files with pandas.
        movies = pd.read_csv(self.movies_path)
        credits = pd.read_csv(self.credits_path)

        # 2. Merge movies.id with credits.movie_id.
        #    We only need the cast column from the credits file, and we
        #    rename movie_id to id so the two tables line up.
        credits = credits.rename(columns={"movie_id": "id"})
        df = movies.merge(credits[["id", "cast"]], on="id")

        # 3. Keep only the columns we actually need.
        df = df[["id", "title", "release_date",
                 "genres", "keywords", "overview", "cast"]]

        # 4. Parse the JSON columns into lists of cleaned names.
        df["genre_list"] = df["genres"].apply(parse_names)            # all genres
        df["keyword_list"] = df["keywords"].apply(parse_names)        # all keywords
        df["cast_list"] = df["cast"].apply(lambda t: parse_names(t, limit=3))  # first 3 cast

        # Keep a separate readable genre column just for display.
        df["genres_readable"] = df["genres"].apply(readable_genres)

        # 5. A missing overview becomes an empty string (never crash on it).
        df["overview"] = df["overview"].fillna("")

        # 6. Build the tags string: overview words + genres + keywords + cast.
        #    Everything is lowercase and joined into one string per movie.
        def make_tags(row):
            overview_words = row["overview"].lower().split()
            parts = (overview_words
                     + row["genre_list"]
                     + row["keyword_list"]
                     + row["cast_list"])
            return " ".join(parts)

        df["tags"] = df.apply(make_tags, axis=1)

        # 7. Build a display label: "Title (Year)".
        df["year"] = df["release_date"].apply(self._get_year)
        df["label"] = df["title"].astype(str) + " (" + df["year"] + ")"

        # 8. Drop rows whose tags ended up empty, then reset the index.
        df = df[df["tags"].str.strip() != ""].reset_index(drop=True)

        # 9. If two movies share the same label, add the id to tell them apart.
        counts = df["label"].value_counts()
        repeated = counts[counts > 1].index
        same = df["label"].isin(repeated)
        df.loc[same, "label"] = (df.loc[same, "label"]
                                 + " [" + df.loc[same, "id"].astype(str) + "]")

        return df
