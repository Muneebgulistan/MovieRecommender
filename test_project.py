"""
test_project.py
Simple tests that check the project works. They use plain asserts so a
second-year student can read them easily.

Run with:  python test_project.py

Course:  COMP-212L (Programming for AI Lab)
"""

import csv
import os
import tempfile

from data import MovieData
from recommender import Recommender

MOVIES_CSV = os.path.join("data", "tmdb_5000_movies.csv")
CREDITS_CSV = os.path.join("data", "tmdb_5000_credits.csv")


def test_data_loads_and_tags_not_empty(df):
    assert len(df) > 0, "No movies were loaded."
    assert (df["tags"].str.strip() != "").all(), "Some tags are empty."
    print("PASS: data loads and tags are not empty")


def test_selected_movie_not_in_results(recommender, df, label):
    results = recommender.recommend(label, n=10)
    selected = df[df["label"] == label].iloc[0]
    pairs = set(zip(results["title"], results["year"]))
    assert (selected["title"], selected["year"]) not in pairs, \
        "The selected movie appeared in its own results."
    print("PASS: the selected movie is not in its own results")


def test_result_count_equals_n(recommender, label):
    for n in (5, 10, 20):
        results = recommender.recommend(label, n=n)
        assert len(results) == n, f"Expected {n} results, got {len(results)}."
    print("PASS: the result count equals n")


def test_scores_descending(recommender, label):
    results = recommender.recommend(label, n=10)
    scores = list(results["score"])
    assert scores == sorted(scores, reverse=True), \
        "Scores are not in descending order."
    print("PASS: scores are in descending order")


def test_missing_overview_does_not_crash():
    # Build two tiny CSV files, where the second movie has no overview.
    tmpdir = tempfile.mkdtemp()
    movies_path = os.path.join(tmpdir, "movies.csv")
    credits_path = os.path.join(tmpdir, "credits.csv")

    with open(movies_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "title", "release_date",
                    "genres", "keywords", "overview"])
        w.writerow([1, "Movie One", "2001-01-01",
                    '[{"id": 1, "name": "Action"}]',
                    '[{"id": 10, "name": "hero"}]',
                    "a brave hero saves the day"])
        w.writerow([2, "Movie Two", "2002-01-01",
                    '[{"id": 2, "name": "Drama"}]',
                    '[{"id": 20, "name": "love"}]',
                    ""])  # missing / empty overview

    with open(credits_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["movie_id", "title", "cast", "crew"])
        w.writerow([1, "Movie One", '[{"name": "Alice"}]', "[]"])
        w.writerow([2, "Movie Two", '[{"name": "Bob"}]', "[]"])

    small = MovieData(movies_path, credits_path)  # must not crash
    assert len(small.df) >= 1, "Cleaning a missing overview removed everything."
    print("PASS: a missing overview does not crash the cleaning step")


def test_unknown_label_raises(recommender):
    raised = False
    try:
        recommender.recommend("This Movie Does Not Exist (1800)")
    except ValueError:
        raised = True
    assert raised, "Expected a ValueError for an unknown label."
    print("PASS: an unknown label raises ValueError")


def main():
    print("Loading data (this can take a few seconds)...")
    data = MovieData(MOVIES_CSV, CREDITS_CSV)
    df = data.df
    recommender = Recommender(df)

    # Use a well-known movie that is in the dataset.
    label = "Avatar (2009)"
    assert label in set(df["label"]), "Expected 'Avatar (2009)' in the data."

    test_data_loads_and_tags_not_empty(df)
    test_selected_movie_not_in_results(recommender, df, label)
    test_result_count_equals_n(recommender, label)
    test_scores_descending(recommender, label)
    test_missing_overview_does_not_crash()
    test_unknown_label_raises(recommender)

    print("\nAll tests passed.")


if __name__ == "__main__":
    main()
