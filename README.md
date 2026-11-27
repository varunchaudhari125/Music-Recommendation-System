# Music Recommendation System (Spotify audio features)

Mini project for the AIML course (B.Tech CSE, 3rd year).
Recommends songs by how they **sound**, using Spotify audio features: danceability, energy, valence (happiness), tempo, loudness, acousticness, speechiness, instrumentalness and liveness.

Dataset: "Spotify Songs" (TidyTuesday, 2020-01-21): about 32k rows, **26,159 unique songs**, 10,691 artists, 6 genres. Downloads automatically on first run.

## Features

| Tab in the app | What it does |
|---|---|
| Similar songs | Pick a song, get songs with the closest audio profile. Radar chart compares the profiles. |
| Build a playlist | Add several songs, the app averages their audio profile (your "taste") and finds more. |
| Mood search | Presets (Workout, Party, Chill, Focus, Sad, Road trip) or your own sliders, e.g. energy 0.9 and tempo 140. |
| Music map | PCA 2D map of all songs, coloured by genre or by K-Means "vibe". |
| Evaluation | Compares models against random and popularity baselines. |

## Setup

```bash
pip install -r requirements.txt
python music_recommender.py     # prints results + saves report figures to outputs/
streamlit run app.py            # web demo
```

If your network blocks the download, save the CSV from
https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2020/2020-01-21/spotify_songs.csv
as `data/spotify_songs.csv`.

## How it works

1. **Cleaning**: drop missing values, keep one row per unique (title, artist) pair (the most popular copy).
2. **Preprocessing**: speechiness, acousticness, instrumentalness and liveness are heavily right-skewed, so a square-root transform is applied, then every feature is standardised (`StandardScaler`) so that tempo (about 120) does not dominate danceability (0 to 1).
3. **Similarity**: cosine similarity between standardised feature vectors (euclidean distance is also implemented for comparison).
4. **Playlist taste**: the mean of the chosen songs' vectors, then nearest songs.
5. **Mood search**: standardise the target values and rank songs by distance to them.
6. **Diversity**: a cap on songs per artist so the list is not one artist repeated.
7. **Clustering**: K-Means (k=8, chosen with inertia and silhouette) groups songs into data-driven vibes, each named from its most extreme features.

## Evaluation (real results, 1000 query songs, 26k-song catalogue)

The dataset has no user ratings, so two proxy tests are used:

* **Genre / Subgenre P@10**: how many of the 10 recommendations share the query song's genre.
* **Playlist completion**: hide half of each real playlist, use the other half as the seed, check whether the hidden songs show up in the top 50 (Recall@50, HitRate@50).

| Metric | Random | Popularity | Audio cosine (raw) | Audio cosine (skew-fixed) | Audio euclidean |
|---|---|---|---|---|---|
| Genre P@10 | 0.165 | 0.175 | 0.367 | **0.376** | 0.372 |
| Subgenre P@10 | 0.044 | 0.042 | 0.137 | **0.145** | 0.140 |
| Playlist Recall@50 | 0.001 | 0.010 | 0.032 | **0.033** | 0.019 |
| Playlist HitRate@50 | 0.053 | 0.096 | 0.541 | **0.546** | 0.397 |

Findings you can state in the report:
* Audio-feature models are about **2x better than random at genre** and **3x at subgenre**, without ever seeing the genre label.
* Cosine and euclidean are equivalent on genre agreement, but cosine is clearly better on playlist completion (HitRate 0.55 vs 0.40; 0.54 vs 0.39 averaged over 5 seeds).
* The square-root skew fix gives at most a small gain (+0.002 Genre P@10 averaged over 5 seeds), which is within run-to-run noise (std about 0.01). It is kept because it limits the influence of extreme values, not because a clear improvement was measured.
* **Limitation**: the PCA map shows genres overlap heavily. Audio features capture how a song sounds but not language, lyrics or culture, so some "similar" songs will be from different genres.
* Match % shown in the app is a similarity score, not the probability that you will like the song.

## Project structure

```
music-recommender/
├── music_recommender.py   # data, models, clustering, evaluation, figures
├── app.py                 # Streamlit app (5 tabs)
├── requirements.txt
├── README.md
└── outputs/               # figures for the report (correlation, genre fingerprints, PCA map)
```

## Possible extensions

* Add a hybrid with lyrics (TF-IDF on lyrics) or artist/genre metadata.
* Learn feature weights, for example optimise them for playlist completion.
* Use a real user listening history (Last.fm or Spotify export) for collaborative filtering.
* Deploy on Streamlit Community Cloud.

## Viva questions to prepare

1. Why standardise features before computing similarity?
2. Why cosine similarity instead of euclidean distance? What did your results show?
3. Why the square-root transform on some features?
4. How did you choose k for K-Means? Why is the silhouette score low (about 0.14)? (Music is a continuum, not clean clusters.)
5. This is content-based filtering. What is its cold-start advantage and its main weakness? (No serendipity, "filter bubble".)
6. How can you evaluate a recommender without user ratings? What are the limits of your proxy tests?
