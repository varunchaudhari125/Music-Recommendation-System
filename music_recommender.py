"""
Music Recommendation System (Spotify audio features)
----------------------------------------------------
Dataset : "Spotify Songs" (TidyTuesday 2020-01-21), ~32k tracks with audio features
          such as danceability, energy, valence, tempo, loudness, acousticness ...

Features of this project
  1. Similar songs      : nearest neighbours in audio-feature space (cosine / euclidean)
  2. Playlist taste     : average the audio profile of a few songs -> recommend more
  3. Mood search        : "I want energy 0.9, tempo 140" -> closest songs
  4. Clustering         : K-Means groups songs into data-driven "vibes", PCA map
  5. Evaluation         : genre precision, playlist completion, artist diversity,
                          against random and popularity baselines
"""
import argparse
import os
import urllib.request

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances, silhouette_score
from sklearn.preprocessing import StandardScaler

DATA_URL = ("https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/"
            "data/2020/2020-01-21/spotify_songs.csv")
DATA_PATH = os.path.join("data", "spotify_songs.csv")

FEATURES = ["danceability", "energy", "loudness", "speechiness", "acousticness",
            "instrumentalness", "liveness", "valence", "tempo"]
# Features with a long right tail: a square-root transform spreads out the small values
SKEWED = ["speechiness", "acousticness", "instrumentalness", "liveness"]

# Mood presets used by the "mood search" (raw, un-scaled values)
MOODS = {
    "Workout":   dict(danceability=0.70, energy=0.90, valence=0.60, acousticness=0.05, instrumentalness=0.0, tempo=140),
    "Party":     dict(danceability=0.85, energy=0.80, valence=0.80, acousticness=0.10, instrumentalness=0.0, tempo=120),
    "Chill":     dict(danceability=0.55, energy=0.30, valence=0.50, acousticness=0.60, instrumentalness=0.0, tempo=95),
    "Focus":     dict(danceability=0.50, energy=0.40, valence=0.30, acousticness=0.40, instrumentalness=0.70, tempo=110),
    "Sad":       dict(danceability=0.40, energy=0.30, valence=0.15, acousticness=0.70, instrumentalness=0.0, tempo=80),
    "Road trip": dict(danceability=0.60, energy=0.75, valence=0.70, acousticness=0.10, instrumentalness=0.0, tempo=115),
}


# ---------------------------------------------------------------------- #
# Data
# ---------------------------------------------------------------------- #
def download_data(path=DATA_PATH):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    print("Downloading Spotify songs dataset (about 8 MB)...")
    try:
        urllib.request.urlretrieve(DATA_URL, path)
    except Exception as e:  # network blocked, offline, etc.
        raise SystemExit(
            f"Could not download the dataset ({e}).\n"
            f"Download it manually from:\n  {DATA_URL}\n"
            f"and save it as {path}  (or run with --data path/to/spotify_songs.csv)")


def load_data(path=None):
    """Returns (songs, membership).
    songs      : one row per unique song (title + artist), with an `label` and Spotify `link`
    membership : which playlist each song appeared in (used for evaluation)"""
    path = path or DATA_PATH
    if not os.path.exists(path):
        download_data(path)
    raw = pd.read_csv(path)
    raw = raw.dropna(subset=["track_name", "track_artist"] + FEATURES)
    raw["key"] = (raw["track_name"].str.lower().str.strip() + "||"
                  + raw["track_artist"].str.lower().str.strip())

    songs = (raw.sort_values("track_popularity", ascending=False)
             .drop_duplicates("key").reset_index(drop=True))
    songs["label"] = songs["track_name"] + " — " + songs["track_artist"]
    songs["link"] = "https://open.spotify.com/track/" + songs["track_id"]
    songs["year"] = pd.to_numeric(songs["track_album_release_date"].astype(str).str[:4],
                                  errors="coerce")

    key2idx = dict(zip(songs["key"], songs.index))
    member = raw[["playlist_id", "playlist_name", "key"]].drop_duplicates()
    member["idx"] = member["key"].map(key2idx)
    return songs, member


def unit_features(df):
    """Audio features rescaled to 0..1 (for radar charts)."""
    out = pd.DataFrame({
        "danceability": df["danceability"], "energy": df["energy"], "valence": df["valence"],
        "acousticness": df["acousticness"], "speechiness": df["speechiness"],
        "instrumentalness": df["instrumentalness"], "liveness": df["liveness"],
        "tempo": (df["tempo"] / 220).clip(0, 1),
        "loudness": ((df["loudness"] + 40) / 40).clip(0, 1),
    })
    return out


# ---------------------------------------------------------------------- #
# Recommender
# ---------------------------------------------------------------------- #
class MusicRecommender:
    def __init__(self, songs, features=None, fix_skew=True, weights=None,
                 metric="cosine", name="Audio"):
        self.name, self.metric, self.fix_skew = name, metric, fix_skew
        self.songs = songs.reset_index(drop=True)
        self.features = list(features or FEATURES)
        self.weights = np.array([(weights or {}).get(f, 1.0) for f in self.features],
                                dtype=np.float32)

        raw = self.songs[self.features].astype(float).copy()
        self._skewed = [f for f in self.features if f in SKEWED] if fix_skew else []
        for f in self._skewed:
            raw[f] = np.sqrt(raw[f].clip(lower=0))
        self.scaler = StandardScaler().fit(raw)
        self.Xs = self.scaler.transform(raw).astype(np.float32)      # standardised
        self.Xw = self.Xs * self.weights                              # feature-weighted
        self.Xn = self.Xw / np.maximum(np.linalg.norm(self.Xw, axis=1, keepdims=True), 1e-9)

        self.popularity = self.songs["track_popularity"].to_numpy()
        self.artists = self.songs["track_artist"].to_numpy(dtype=object)
        self.genres = self.songs["playlist_genre"].to_numpy(dtype=object)
        self.labels_lower = self.songs["label"].str.lower()
        self.cluster_ids, self.cluster_names = None, None

    # ---- scoring ------------------------------------------------------ #
    def _score_batch(self, Q):
        if self.metric == "cosine":
            Qn = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-9)
            return Qn @ self.Xn.T
        return -pairwise_distances(Q, self.Xw)

    def scores(self, groups):
        """One score row per group of song indices (profile = mean of the group)."""
        Q = np.vstack([self.Xw[list(g)].mean(0) for g in groups])
        return self._score_batch(Q)

    def _match_pct(self, s):
        s = np.asarray(s, dtype=float)
        return np.round((np.clip(s, 0, 1) if self.metric == "cosine" else 1 / (1 + (-s))) * 100, 1)

    # ---- helpers ------------------------------------------------------ #
    def find_song(self, query, limit=50):
        """Indices of songs whose 'title — artist' contains the query (most popular first)."""
        q = query.lower().strip()
        idx = np.flatnonzero(self.labels_lower.str.contains(q, regex=False).to_numpy())
        idx = idx[np.argsort(-self.popularity[idx])]
        return idx[:limit].tolist()

    def _rank(self, s, exclude, n, max_per_artist, min_popularity, genre=None, genre_boost=0.0):
        s = np.array(s, dtype=float)
        if genre_boost and genre is not None:
            s = s + genre_boost * (self.genres == genre)
        s[list(exclude)] = -np.inf
        if min_popularity:
            s[self.popularity < min_popularity] = -np.inf
        order = np.argsort(-s)[: max(n * 30, 300)]
        picked, per_artist = [], {}
        for i in order:
            if not np.isfinite(s[i]):
                break
            a = self.artists[i]
            if max_per_artist and per_artist.get(a, 0) >= max_per_artist:
                continue
            per_artist[a] = per_artist.get(a, 0) + 1
            picked.append(i)
            if len(picked) == n:
                break
        return picked, s[picked]

    def _table(self, idx, match):
        cols = ["track_name", "track_artist", "playlist_genre", "playlist_subgenre",
                "track_popularity", "link"]
        out = self.songs.loc[idx, cols].copy()
        out.insert(4, "match_%", match)
        out["idx"] = list(idx)          # position in the song table (handy for charts)
        return out.reset_index(drop=True)

    # ---- recommendation modes ----------------------------------------- #
    def similar_songs(self, idx, n=10, max_per_artist=2, min_popularity=0, genre_boost=0.0):
        s = self.scores([[idx]])[0]
        picked, sc = self._rank(s, [idx], n, max_per_artist, min_popularity,
                                self.genres[idx], genre_boost)
        return self._table(picked, self._match_pct(sc))

    def recommend_from_songs(self, indices, n=10, max_per_artist=2, min_popularity=0):
        """Taste profile = average audio profile of the chosen songs."""
        s = self.scores([indices])[0]
        picked, sc = self._rank(s, indices, n, max_per_artist, min_popularity)
        return self._table(picked, self._match_pct(sc))

    def _scale_value(self, f, v):
        i = self.features.index(f)
        x = np.sqrt(max(v, 0)) if f in self._skewed else v
        return (x - self.scaler.mean_[i]) / self.scaler.scale_[i]

    def recommend_by_mood(self, targets, n=10, max_per_artist=2, min_popularity=0):
        """targets: {feature: desired raw value}, e.g. {'energy': 0.9, 'tempo': 140}."""
        dims = [self.features.index(f) for f in targets]
        t = np.array([self._scale_value(f, v) for f, v in targets.items()])
        d = np.linalg.norm((self.Xs[:, dims] - t) * self.weights[dims], axis=1)
        picked, sc = self._rank(-d, [], n, max_per_artist, min_popularity)
        return self._table(picked, np.round(100 / (1 + (-sc)), 1))

    # ---- clustering / visualisation ----------------------------------- #
    def fit_clusters(self, k=8, seed=42):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(self.Xs)
        self.cluster_ids = km.labels_
        names = {}
        for c in range(k):
            z = km.cluster_centers_[c]
            top = np.argsort(-np.abs(z))[:2]
            names[c] = " + ".join(("High " if z[i] > 0 else "Low ") + self.features[i] for i in top)
        self.cluster_names = names
        return self

    def cluster_profile(self):
        df = self.songs[self.features + ["playlist_genre"]].copy()
        df["cluster"] = self.cluster_ids
        prof = df.groupby("cluster")[self.features].mean().round(2)
        prof.insert(0, "size", df.groupby("cluster").size())
        prof.insert(1, "top_genre", df.groupby("cluster")["playlist_genre"]
                    .agg(lambda x: x.value_counts().index[0]))
        prof.insert(0, "vibe", [self.cluster_names[c] for c in prof.index])
        return prof

    def silhouette_by_k(self, ks=range(2, 13), sample=6000, seed=42):
        rng = np.random.default_rng(seed)
        sub = rng.choice(len(self.Xs), min(sample, len(self.Xs)), replace=False)
        rows = []
        for k in ks:
            km = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(self.Xs)
            rows.append({"k": k, "inertia": round(km.inertia_),
                         "silhouette": round(silhouette_score(self.Xs[sub], km.labels_[sub]), 4)})
        return pd.DataFrame(rows).set_index("k")

    def pca_2d(self):
        p = PCA(2, random_state=0).fit(self.Xs)
        return p.transform(self.Xs), p.explained_variance_ratio_


# ---------------------------------------------------------------------- #
# Baselines
# ---------------------------------------------------------------------- #
class RandomRanker:
    name = "Random"

    def __init__(self, n, seed=0):
        self.n, self.rng = n, np.random.default_rng(seed)

    def scores(self, groups):
        return self.rng.random((len(groups), self.n))


class PopularityRanker:
    name = "Popularity"

    def __init__(self, songs):
        self.pop = songs["track_popularity"].values.astype(float)

    def scores(self, groups):
        return np.tile(self.pop, (len(groups), 1))


# ---------------------------------------------------------------------- #
# Evaluation
# ---------------------------------------------------------------------- #
def _top(s, exclude, k):
    s = np.array(s, dtype=float)
    s[list(exclude)] = -np.inf
    top = np.argpartition(-s, k)[:k]
    return top[np.argsort(-s[top])]


def default_rankers(songs):
    return [
        RandomRanker(len(songs)),
        PopularityRanker(songs),
        MusicRecommender(songs, fix_skew=False, name="Audio cosine (raw)"),
        MusicRecommender(songs, fix_skew=True, name="Audio cosine (skew-fixed)"),
        MusicRecommender(songs, fix_skew=True, metric="euclidean", name="Audio euclidean (skew-fixed)"),
    ]


def evaluate(songs, member, rankers=None, n_queries=1000, k=10, kp=50, seed=42, min_playlist=20):
    """
    Two proxy tests (the dataset has no user ratings):
      A. Single-song query  -> Genre P@k, Subgenre P@k, number of distinct artists in top k
      B. Playlist completion: half of each playlist is the 'seed', the model must find the
         hidden half among all songs -> Recall@kp and HitRate@kp
    """
    rankers = rankers or default_rankers(songs)
    rng = np.random.default_rng(seed)
    genre, sub, artist = (songs["playlist_genre"].to_numpy(dtype=object),
                          songs["playlist_subgenre"].to_numpy(dtype=object),
                          songs["track_artist"].to_numpy(dtype=object))
    queries = rng.choice(len(songs), min(n_queries, len(songs)), replace=False)

    tasks = []
    for _, g in member.dropna(subset=["idx"]).groupby("playlist_id"):
        idx = g["idx"].astype(int).unique()
        if len(idx) < min_playlist:
            continue
        idx = rng.permutation(idx)
        h = len(idx) // 2
        tasks.append((idx[:h], idx[h:]))

    rows = []
    for r in rankers:
        gp, sp, dv = [], [], []
        for s0 in range(0, len(queries), 250):
            chunk = queries[s0:s0 + 250]
            S = r.scores([[q] for q in chunk])
            for row, q in zip(S, chunk):
                top = _top(row, [q], k)
                gp.append(np.mean(genre[top] == genre[q]))
                sp.append(np.mean(sub[top] == sub[q]))
                dv.append(len(set(artist[top])))
        rec, hit = [], []
        for s0 in range(0, len(tasks), 100):
            chunk = tasks[s0:s0 + 100]
            S = r.scores([seed_ for seed_, _ in chunk])
            for row, (seed_, hidden) in zip(S, chunk):
                top = _top(row, seed_, kp)
                n_hit = np.isin(top, hidden).sum()
                rec.append(n_hit / len(hidden))
                hit.append(n_hit > 0)
        rows.append({"model": r.name, f"Genre P@{k}": np.mean(gp), f"Subgenre P@{k}": np.mean(sp),
                     f"Distinct artists in top {k}": np.mean(dv),
                     f"Playlist Recall@{kp}": np.mean(rec), f"Playlist HitRate@{kp}": np.mean(hit)})
    return pd.DataFrame(rows).set_index("model").round(4)


# ---------------------------------------------------------------------- #
# Figures for the report
# ---------------------------------------------------------------------- #
def save_figures(rec, outdir="outputs"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(outdir, exist_ok=True)
    paths = []
    feats = rec.features

    # 1. correlation heatmap
    corr = rec.songs[feats].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(feats)), feats, rotation=45, ha="right")
    ax.set_yticks(range(len(feats)), feats)
    for i in range(len(feats)):
        for j in range(len(feats)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, shrink=0.8)
    ax.set_title("Correlation between audio features")
    fig.tight_layout()
    p = os.path.join(outdir, "1_feature_correlation.png"); fig.savefig(p, dpi=150); plt.close(fig)
    paths.append(p)

    # 2. genre fingerprints (mean of each feature per genre, min-max scaled per feature)
    gm = rec.songs.groupby("playlist_genre")[feats].mean()
    gm = (gm - gm.min()) / (gm.max() - gm.min())
    fig, ax = plt.subplots(figsize=(8, 4.5))
    im = ax.imshow(gm, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(feats)), feats, rotation=45, ha="right")
    ax.set_yticks(range(len(gm)), gm.index)
    fig.colorbar(im, shrink=0.8, label="relative level")
    ax.set_title("Audio fingerprint of each genre")
    fig.tight_layout()
    p = os.path.join(outdir, "2_genre_fingerprints.png"); fig.savefig(p, dpi=150); plt.close(fig)
    paths.append(p)

    # 3. PCA map coloured by genre and by cluster
    xy, var = rec.pca_2d()
    sample = np.random.default_rng(0).choice(len(xy), min(6000, len(xy)), replace=False)
    fig, axes = plt.subplots(1, 2 if rec.cluster_ids is not None else 1,
                             figsize=(13 if rec.cluster_ids is not None else 7, 5.5), squeeze=False)
    groups = [("playlist_genre", rec.genres)]
    if rec.cluster_ids is not None:
        groups.append(("K-Means cluster", rec.cluster_ids))
    for ax, (title, labels) in zip(axes[0], groups):
        for lab in np.unique(labels[sample]):
            m = sample[labels[sample] == lab]
            ax.scatter(xy[m, 0], xy[m, 1], s=4, alpha=0.5, label=str(lab))
        ax.set_title(f"Music map (PCA) by {title}")
        ax.set_xlabel(f"PC1 ({var[0]:.0%} of variance)")
        ax.set_ylabel(f"PC2 ({var[1]:.0%} of variance)")
        ax.legend(markerscale=4, fontsize=7)
    fig.tight_layout()
    p = os.path.join(outdir, "3_music_map_pca.png"); fig.savefig(p, dpi=150); plt.close(fig)
    paths.append(p)
    return paths


# ---------------------------------------------------------------------- #
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="path to spotify_songs.csv")
    ap.add_argument("--no-eval", action="store_true", help="skip the (slower) evaluation")
    args = ap.parse_args()
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    songs, member = load_data(args.data)
    print(f"\n{len(songs):,} unique songs, {songs['track_artist'].nunique():,} artists, "
          f"genres: {', '.join(sorted(songs['playlist_genre'].unique()))}")

    rec = MusicRecommender(songs)

    # sample outputs
    show = ["track_name", "track_artist", "playlist_genre", "match_%"]
    seed_idx = (rec.find_song("blinding lights", 1) or [0])[0]
    print(f"\n=== Songs similar to: {songs.label[seed_idx]} ===")
    print(rec.similar_songs(seed_idx, 5)[show].to_string(index=False))

    print("\n=== Mood search: Workout ===")
    print(rec.recommend_by_mood(MOODS["Workout"], 5, min_popularity=40)[show].to_string(index=False))

    print("\n=== Clustering: choosing k (silhouette score, higher is better) ===")
    print(rec.silhouette_by_k(range(2, 11)))
    rec.fit_clusters(8)
    print("\n=== Cluster profiles (k=8) ===")
    print(rec.cluster_profile().to_string())

    if not args.no_eval:
        print("\n=== Evaluation ===")
        print(evaluate(songs, member))

    print("\nSaved figures:", *save_figures(rec), sep="\n  ")
