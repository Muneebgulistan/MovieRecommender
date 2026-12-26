# Movie Recommender (Content-Based)

A content-based movie recommendation system built for **COMP-212L (Programming for AI Lab)**.
You pick a movie you liked and it shows you the most similar movies, based only on
each film's own attributes (genres, keywords, cast, and overview). There is no login,
no database, no ratings history, and no external API.

## Group

| Member | Roll / Reg # | Role |
| --- | --- | --- |
| Ali Sufian (Lead) | B25F0559AI154 | Backend / Interface |
| Muneeb Gulistan | B25F0326AI153 | Data / Pipeline |
| Abdullah Mushtaq | B25F0951AI119 | Algorithm / Logic |

## What it does

1. Loads the TMDB 5000 movie dataset (two CSV files).
2. Cleans and merges each movie's genres, keywords, cast, and overview into a
   single text field called **tags**.
3. Converts the tags into number vectors using **TF-IDF**.
4. Measures how close any two movies are using **cosine similarity**.
5. Shows the top-N most similar movies for the film you choose, in a simple
   Streamlit web page with a table and a bar chart.

## Setup

You need **Python 3.10 or newer**.

1. (Recommended) create and activate a virtual environment:

   ```bash
   python -m venv venv
   venv\Scripts\activate      # on Windows
   source venv/bin/activate   # on macOS / Linux
   ```

2. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

3. Make sure the data files are present:

   ```
   data/tmdb_5000_movies.csv
   data/tmdb_5000_credits.csv
   ```

## Run

Start the web app:

```bash
streamlit run app.py
```

Run the tests:

```bash
python test_project.py
```

## Files

| File | What it contains |
| --- | --- |
| `data/tmdb_5000_movies.csv` | Movie metadata (genres, keywords, overview, ...) |
| `data/tmdb_5000_credits.csv` | Cast and crew for each movie |
| `data.py` | `MovieData` class: loads, cleans, and merges the data |
| `recommender.py` | `Recommender` class: TF-IDF + cosine similarity |
| `app.py` | Streamlit interface (one page) |
| `test_project.py` | Simple tests (`python test_project.py`) |
| `requirements.txt` | The five libraries this project uses |
| `README.md` | This file |
| `VIVA_NOTES.md` | Plain explanations and likely viva questions |
| `.gitignore` | Ignores cache and virtual-environment folders |

## How it works

- **Data (`data.py`).** The two CSV files are loaded with pandas and merged on the
  movie id. The `genres`, `keywords`, and `cast` columns are JSON text, so they are
  parsed with `json.loads`. All genres, all keywords, and the first 3 cast members
  are taken, lowercased, and stripped down to letters and numbers (so "Tom Hanks"
  becomes "tomhanks" and stays one token). These, plus the words from the overview,
  are joined into one lowercase **tags** string per movie. A readable genre column
  (e.g. "Action, Adventure") and a display **label** ("Title (Year)") are also built.
  Missing or malformed values are treated as empty, and rows with empty tags are dropped.

- **Algorithm (`recommender.py`).** `TfidfVectorizer(max_features=5000, stop_words="english")`
  turns the tags into vectors, giving more weight to words that are rare across the
  whole dataset. The vectors are stored as float32 to save memory, and one
  `cosine_similarity` matrix is built. For a chosen movie, every other movie is
  ranked by its cosine-similarity score and the top-N are returned (the chosen movie
  itself is always excluded).

- **Interface (`app.py`).** Streamlit shows a searchable dropdown, a slider for the
  number of recommendations, and a **Recommend** button. The results appear as a
  ranked table (with similarity to 3 decimals) and a horizontal bar chart. The data
  and model are built once and cached with `st.cache_resource`.

## Limitations

- **Content-based only.** It only compares a movie to other movies by their own
  attributes. It does not learn from user ratings or from what other people liked,
  so it cannot discover tastes outside the chosen movie's own features.
- **Cold tags.** A movie with a very short overview and few genres/keywords has weak
  tags, so its recommendations are less reliable.
- **Fixed dataset.** It only knows the roughly 4,800 movies in the TMDB 5000 files;
  newer or missing films cannot be recommended.
- **Words, not meaning.** TF-IDF matches words, not their meaning, so two movies that
  use different words for the same idea may look less similar than they really are.
- **No posters, no deployment.** This is a local teaching project; it shows text and
  a simple chart only.
