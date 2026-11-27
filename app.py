"""Streamlit demo for the music recommender.  Run:  streamlit run app.py"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from music_recommender import MOODS, MusicRecommender, evaluate, load_data, unit_features

st.set_page_config(page_title="Music Recommender", page_icon="🎧", layout="wide")


@st.cache_resource(show_spinner="Loading songs and training models...")
def get_model():
    songs, member = load_data()
    rec = MusicRecommender(songs).fit_clusters(8)
    return rec, member


@st.cache_data(show_spinner="Running evaluation...")
def get_metrics():
    rec, member = get_model()
    return evaluate(rec.songs, member)


@st.cache_data(show_spinner="Building the music map...")
def get_map():
    rec, _ = get_model()
    xy, var = rec.pca_2d()
    sample = np.random.default_rng(0).choice(len(xy), 6000, replace=False)
    df = rec.songs.iloc[sample][["track_name", "track_artist", "playlist_genre"]].copy()
    df["PC1"], df["PC2"] = xy[sample, 0], xy[sample, 1]
    df["vibe"] = [rec.cluster_names[c] for c in rec.cluster_ids[sample]]
    return df, var


rec, member = get_model()
songs = rec.songs

LINK = st.column_config.LinkColumn("Listen", display_text="▶ Spotify")
CONFIG = {"idx": None, "link": LINK, "track_name": "Song", "track_artist": "Artist",
          "playlist_genre": "Genre", "playlist_subgenre": "Subgenre",
          "track_popularity": "Popularity", "match_%": "Match %"}


def show(table):
    st.dataframe(table, column_config=CONFIG, hide_index=True, width="stretch")


def radar(profiles):
    """profiles: {name: DataFrame of songs}. Draws the average audio profile of each."""
    fig = go.Figure()
    for name, df in profiles.items():
        u = unit_features(df).mean()
        fig.add_trace(go.Scatterpolar(r=u.values.tolist() + [u.values[0]],
                                      theta=u.index.tolist() + [u.index[0]],
                                      fill="toself", name=name, opacity=0.6))
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 1], showticklabels=False)),
                      height=380, margin=dict(l=40, r=40, t=30, b=30),
                      legend=dict(orientation="h", y=-0.1))
    st.plotly_chart(fig, width="stretch")


def pick_song(label, key, default=""):
    q = st.text_input(label, value=default, key=f"{key}_q", placeholder="type a song or artist name")
    idx = rec.find_song(q, 40) if q else songs.sort_values("track_popularity", ascending=False).index[:40].tolist()
    if not idx:
        st.warning("No match found. Try another spelling.")
        return None
    return st.selectbox("Pick one", idx, key=f"{key}_pick", format_func=lambda i: songs.label[i])


# ------------------------------- sidebar ------------------------------- #
with st.sidebar:
    st.header("Settings")
    n = st.slider("Number of recommendations", 5, 25, 10)
    max_artist = st.slider("Max songs per artist", 1, 5, 2, help="Lower = more variety of artists")
    min_pop = st.slider("Minimum popularity", 0, 80, 20,
                        help="Hide very obscure tracks (Spotify popularity 0-100)")
    st.caption(f"{len(songs):,} songs · {songs['track_artist'].nunique():,} artists")

st.title("🎧 Music Recommendation System")
st.caption("Recommends songs by how they *sound*: danceability, energy, valence, tempo, loudness, "
           "acousticness and more (Spotify audio features).")

tabs = st.tabs(["Similar songs", "Build a playlist", "Mood search", "Music map", "Evaluation"])

# ------------------------- 1. similar songs ---------------------------- #
with tabs[0]:
    idx = pick_song("Search for a song", "sim")
    boost = st.checkbox("Prefer songs from the same genre", value=False)
    if idx is not None:
        seed = songs.loc[[idx]]
        out = rec.similar_songs(idx, n, max_artist, min_pop, genre_boost=0.15 if boost else 0.0)
        left, right = st.columns([3, 2])
        with left:
            st.subheader("Songs that sound like this")
            show(out)
        with right:
            st.subheader("Audio profile")
            radar({"Chosen song": seed, "Recommendations (average)": songs.loc[out["idx"]]})

# ------------------------- 2. playlist --------------------------------- #
with tabs[1]:
    st.write("Add a few songs you like. The app averages their audio profile and finds more songs with that taste.")
    st.session_state.setdefault("playlist", [])
    idx = pick_song("Search for a song to add", "pl")
    c1, c2 = st.columns(2)
    if c1.button("➕ Add to playlist") and idx is not None and idx not in st.session_state.playlist:
        st.session_state.playlist.append(idx)
    if c2.button("🗑 Clear playlist"):
        st.session_state.playlist = []
    pl = st.session_state.playlist
    if pl:
        st.subheader("Your playlist")
        st.dataframe(songs.loc[pl, ["track_name", "track_artist", "playlist_genre"]],
                     column_config=CONFIG, hide_index=True, width="stretch")
        out = rec.recommend_from_songs(pl, n, max_artist, min_pop)
        left, right = st.columns([3, 2])
        with left:
            st.subheader("Recommended for this taste")
            show(out)
        with right:
            radar({"Your playlist": songs.loc[pl], "Recommendations": songs.loc[out["idx"]]})
    else:
        st.info("Your playlist is empty. Search for a song and press Add.")

# ------------------------- 3. mood search ------------------------------ #
with tabs[2]:
    SL = {"danceability": (0.0, 1.0, 0.01), "energy": (0.0, 1.0, 0.01), "valence": (0.0, 1.0, 0.01),
          "acousticness": (0.0, 1.0, 0.01), "instrumentalness": (0.0, 1.0, 0.01), "tempo": (60, 200, 1)}
    HELP = {"valence": "How happy / positive the song sounds",
            "instrumentalness": "Closer to 1 = no vocals", "tempo": "Beats per minute"}

    def set_mood(name):
        for f, v in MOODS[name].items():
            st.session_state[f"mood_{f}"] = type(SL[f][2])(v) if f == "tempo" else float(v)

    for f, (lo, hi, step) in SL.items():
        st.session_state.setdefault(f"mood_{f}", MOODS["Party"][f] if f != "tempo" else 120)

    st.write("Pick a preset or move the sliders to describe what you want to hear.")
    cols = st.columns(len(MOODS))
    for col, name in zip(cols, MOODS):
        col.button(name, on_click=set_mood, args=(name,), width="stretch")

    s1, s2 = st.columns(2)
    targets = {}
    for i, (f, (lo, hi, step)) in enumerate(SL.items()):
        with (s1 if i % 2 == 0 else s2):
            targets[f] = st.slider(f.capitalize(), lo, hi, step=step, key=f"mood_{f}", help=HELP.get(f))
    out = rec.recommend_by_mood(targets, n, max_artist, min_pop)
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Songs that match this mood")
        show(out)
    with right:
        radar({"Results (average)": songs.loc[out["idx"]]})

# ------------------------- 4. music map -------------------------------- #
with tabs[3]:
    st.write("Every dot is a song, squashed to 2D with PCA. Songs that sound alike sit close together. "
             "K-Means found 8 groups (\"vibes\") without being told the genres.")
    df, var = get_map()
    color = st.radio("Colour by", ["vibe", "playlist_genre"], horizontal=True,
                     format_func={"vibe": "K-Means vibe", "playlist_genre": "Genre"}.get)
    fig = px.scatter(df, x="PC1", y="PC2", color=color, hover_data=["track_name", "track_artist"],
                     opacity=0.6, height=560)
    fig.update_traces(marker=dict(size=5))
    fig.update_layout(xaxis_title=f"PC1 ({var[0]:.0%} of variance)",
                      yaxis_title=f"PC2 ({var[1]:.0%} of variance)")
    st.plotly_chart(fig, width="stretch")
    st.subheader("What each vibe sounds like")
    st.dataframe(rec.cluster_profile(), width="stretch")

# ------------------------- 5. evaluation ------------------------------- #
with tabs[4]:
    st.write("The dataset has no user ratings, so two proxy tests are used. All models are compared "
             "with a random and a popularity baseline.")
    st.markdown("""
* **Genre / Subgenre P@10**: of the 10 recommended songs, how many share the genre of the query song.
* **Playlist Recall@50 / HitRate@50**: hide half of each real playlist, use the other half as the seed,
  and check whether the hidden songs appear in the top 50.
* **Distinct artists**: variety of artists in the top 10 (10 = all different).
""")
    if st.button("Run evaluation"):
        st.dataframe(get_metrics().T, width="stretch")
