"""Spotify artist genre predictor: interface for the best model (D3, GAT + label propagation).

Run from the project root:  streamlit run src/app/app.py
Needs the files saved in results/ by notebooks 1-3.
"""
import numpy as np
import pandas as pd
import streamlit as st

from predictor import Predictor

st.set_page_config(page_title="Spotify genre predictor", page_icon=":material/music_note:", layout="wide")

GENRE_NAMES = {"classical_jazz": "Classical / jazz", "latin": "Latin", "hip_hop": "Hip-hop", "world_regional": "World / regional",
               "rnb_soul": "R&B / soul", "country_folk": "Country / folk", "rock": "Rock", "electronic": "Electronic", "pop": "Pop"}


@st.cache_resource(show_spinner="Loading the model and predicting all 148k artists (about 30 s, only once)…")
def load_predictor():
    return Predictor()


P = load_predictor()
CLASSES = [GENRE_NAMES.get(c, c) for c in P.classes]

if "collabs" not in st.session_state:
    st.session_state.collabs = []          # indices of the collaborators chosen for a new artist
if "new_artist" not in st.session_state:
    st.session_state.new_artist = None     # inputs of the last submitted new artist


def genre_of(i):
    return CLASSES[P.y[i]] if P.y[i] >= 0 else None


def artist_label(i):
    g = genre_of(i) or "no genre label"
    return f"{P.nodes['name'].iloc[i]}  ·  {g}  ·  {int(P.deg[i])} collaborators"


def proba_table(proba, alt):
    df = pd.DataFrame({"Genre": CLASSES, "Probability": proba}).sort_values("Probability", ascending=False).head(5)
    st.dataframe(df, hide_index=True, alt=alt,
                 column_config={"Probability": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent")})


def neighbours_table(idx, alt, limit=15, height="auto"):
    idx = idx[np.argsort(-P.deg[idx])][:limit]
    df = pd.DataFrame({"Artist": P.nodes["name"].iloc[idx].values,
                       "Genre": [genre_of(i) or f"{CLASSES[P.pred[i]]} (predicted)" for i in idx],
                       "Collaborations": P.deg[idx].astype(int)})
    st.dataframe(df, hide_index=True, alt=alt, height=height)


def artist_search(key, label, placeholder):
    """One row: search box + matching artists. Returns the chosen artist index or None."""
    with st.container(horizontal=True, vertical_alignment="bottom"):
        term = st.text_input(label, key=f"{key}_term", type="search", live="300ms", placeholder=placeholder)
        matches = P.search(term) if len(term) >= 2 else np.array([], dtype=int)
        hint = ("Type at least 2 letters" if len(term) < 2 else
                "No artist found" if not len(matches) else
                "1 match" if len(matches) == 1 else f"{len(matches)} matches, most-connected first")
        return st.selectbox("Matching artists", matches, index=None, format_func=artist_label, key=f"{key}_pick",
                            placeholder=hint, disabled=not len(matches))


with st.container(horizontal=True, vertical_alignment="center"):
    st.title("Spotify artist genre predictor", icon=":material/music_note:", width="content")
    st.badge(f"Test macro-F1 {P.config['test_macroF1']:.3f}", icon=":material/verified:", color="green")
st.caption("Best model of the project: a GAT on artist attributes, graph features and node2vec, combined with label propagation "
           f"({P.w_gnn:.1f} / {1 - P.w_gnn:.1f}). It predicts one of 9 macro-genres from an artist's attributes **and** collaborations.")

tab_new, tab_existing = st.tabs([":material/person_add: Predict a new artist", ":material/search: Explore an artist"])

# ============================================================== 1. new artist
with tab_new:
    inputs_col, result_col = st.columns([3, 2], gap="large")

    with inputs_col:
        with st.container(border=True):
            st.subheader("Collaborators", icon=":material/group:")
            st.caption("Existing artists this new artist has worked with. They matter most: the graph is the model's main source of information.")
            pick = artist_search("collab", "Search an artist", "e.g. Drake, Daddy Yankee…")

            def add_collab(i):
                if i is not None and i not in st.session_state.collabs:
                    st.session_state.collabs.append(int(i))

            with st.container(horizontal=True):
                st.button("Add collaborator", key="add_collab", icon=":material/add:", on_click=add_collab, args=(pick,),
                          disabled=pick is None, type="primary")
                st.button("Clear all", key="clear_collabs", icon=":material/delete:", on_click=st.session_state.collabs.clear,
                          disabled=not st.session_state.collabs)
            if st.session_state.collabs:
                neighbours_table(np.array(st.session_state.collabs), alt="Collaborators chosen for the new artist", limit=100,
                                 height="auto" if len(st.session_state.collabs) <= 5 else 220)

        with st.form("new_artist_form"):
            st.subheader("Attributes", icon=":material/tune:")
            name = st.text_input("Artist name", value="", key="na_name", placeholder="e.g. DJ Something, Lil Example, Orquesta…")
            c1, c2 = st.columns(2)
            followers = c1.number_input("Followers", min_value=0, value=10_000, step=1_000, key="na_followers")
            popularity = c2.slider("Popularity (0–100)", 0, 100, 40, key="na_popularity")
            c3, c4 = st.columns([3, 1])
            countries = c3.multiselect("Countries where the artist charted", sorted(P.country_codes), key="na_countries",
                                       placeholder="None", help="The 30 countries that appear most often in the Spotify chart data.")
            hits = c4.number_input("Chart hits", min_value=0, value=0, step=1, key="na_hits", help="Total number of chart hits.")
            submitted = st.form_submit_button("Predict genre", key="predict", type="primary", icon=":material/auto_awesome:",
                                              width="stretch")
        if submitted:
            per_country = hits / len(countries) if countries else 0
            st.session_state.new_artist = dict(name=name, followers=followers, popularity=popularity,
                                               chart_hits={P.country_codes[c]: per_country for c in countries})

    with result_col:
        with st.container(border=True):
            st.subheader("Prediction", icon=":material/auto_awesome:")
            inputs = st.session_state.new_artist
            if inputs is None:
                st.caption("Add collaborators and fill in the attributes, then click **Predict genre**. The result appears here.")
            else:
                full, _, _ = P.predict_new(**inputs, collaborators=st.session_state.collabs)
                n = len(st.session_state.collabs)
                st.metric(inputs["name"] or "New artist", CLASSES[full.argmax()],
                          help="GAT on attributes + graph features + node2vec, combined with label propagation.")
                if n:
                    st.markdown(f"Confidence **{full.max():.0%}** · based on {n} collaborator{'' if n == 1 else 's'}")
                    proba_table(full, alt="Most likely genres for the new artist")
                    st.caption("For a new artist, the node2vec vector is the average of its collaborators' vectors, and the "
                               "global graph features (PageRank, eigenvector, betweenness, k-core) are estimated from them.")
                else:
                    st.warning("No collaborators: add at least one to get a reliable prediction. Every artist in the training "
                               "data has at least one collaborator, so only the genre is shown.", icon=":material/warning:")

# ============================================================== 2. existing artist
with tab_existing:
    i = artist_search("explore", "Search an artist in the graph", "e.g. Bad Bunny, Metallica, Daft Punk, BTS, Norah Jones…")
    if i is None:
        st.caption("Pick an artist to see its true genre, the model's prediction and its main collaborators.")
    else:
        true = genre_of(i)
        predicted = CLASSES[P.pred[i]]
        role = P.split_of(i)
        with st.grid(4):
            st.metric("True genre", true or "No label", border=True, height="stretch",
                      help="From the Spotify tags (see the genre mapping in notebook 1).")
            st.metric("Predicted genre", predicted, border=True, height="stretch",
                      delta=None if true is None else ("correct" if predicted == true else "wrong"),
                      delta_color="normal" if true is None or predicted == true else "inverse", delta_arrow="off")
            st.metric("Confidence", f"{P.proba[i].max():.0%}", border=True, height="stretch")
            st.metric("Role in the evaluation", role.capitalize(), border=True, height="stretch",
                      help="Train artists were seen with their label during training; only test results are an honest score.")
        if role == "train":
            st.caption("This artist's genre was used for training, so a correct prediction here is expected.")

        left, right = st.columns(2, gap="large")
        with left:
            with st.container(border=True, height="stretch"):
                st.markdown("**Most likely genres**")
                proba_table(P.proba[i], alt="Most likely genres for the selected artist")
                st.markdown("**Spotify tags**")
                tags = [t.replace("]", ")").replace("[", "(") for t in P.tags[i].split(", ") if t]
                st.markdown(" ".join(f":gray-badge[{t}]" for t in tags) if tags else "_No Spotify tag for this artist._")
        with right:
            with st.container(border=True, height="stretch"):
                st.markdown(f"**Main collaborators** · {int(P.deg[i])} in total")
                neighbours_table(P.neighbours(i), alt="Most-connected collaborators of the selected artist and their genre")
