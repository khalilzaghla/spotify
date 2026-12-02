"""
Step 1: Raw CSV exploration, Giant Connected Component extraction,
leakage-free feature engineering, homophily audit, and PyG Data export
for Spotify Artist Genre Classification.
"""

import ast
import json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
import torch
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data
from torch_geometric.utils import degree, homophily, remove_self_loops, to_undirected

MACRO_GENRES = {
    # ── 0 · POP ──────────────────────────────────────────────────────────────
    "pop": [
        "dance pop", "electropop", "synth pop", "synthpop", "indie pop",
        "art pop", "dream pop", "chamber pop", "hyperpop", "bedroom pop",
        "europop", "eurodance", "k-pop", "j-pop", "c-pop", "v-pop",
        "mandopop", "cantopop", "hk-pop", "taiwan pop", "thai pop",
        "turkish pop", "russian pop", "german pop", "dutch pop",
        "french pop", "spanish pop", "italian pop", "swedish pop",
        "norwegian pop", "danish pop", "polish pop", "greek pop",
        "bulgarian pop", "romanian pop", "latvian pop", "lithuanian pop",
        "hungarian pop", "czech pop", "slovak pop", "estonian pop",
        "ukrainian pop", "israeli pop", "arab pop", "nigerian pop",
        "south african pop", "malaysian pop", "indonesian pop",
        "australian pop", "canadian pop", "uk pop", "desi pop",
        "punjabi pop", "tamil pop", "pakistani pop", "vietnamese pop",
        "thai idol", "post-teen pop", "bubblegum pop", "bubblegum dance",
        "neo mellow", "mellow gold", "adult standards", "easy listening",
        "soft rock", "pop rock", "pop dance", "pop edm", "pop urbaine",
        "viral pop", "social media pop", "escape room", "alt z",
        "vapor pop", "vapor soul", "shimmer pop", "gauze pop",
        "melodipop", "scandipop", "opm", "nz pop", "irish pop",
        "austrian pop", "belgian pop", "swiss pop", "singaporean pop",
        "pacific islands pop", "ecuadorian pop", "pop venezolano",
        "dominican pop", "puerto rican pop", "pop catracho",
        "pop peruano", "pop argentino", "pop nacional", "pop romantico",
        "classic swedish pop", "classic norwegian pop", "classic danish pop",
        "classic finnish pop", "classic icelandic pop", "classic belgian pop",
        "classic uk pop", "classic latvian pop", "classic czech pop",
        "classic malaysian pop", "classic opm", "classic bollywood",
        "modern bollywood", "filmi", "tollywood", "mollywood", "kollywood",
        "sandalwood", "korean pop", "boy band", "girl group",
        "k-pop boy group", "k-pop girl group", "levenslied",
        "partyschlager", "schlager", "iskelma", "operatic pop",
        "new romantic", "brill building pop", "tin pan alley",
        "yacht rock", "lounge", "pop",
    ],
    # ── 1 · HIP-HOP ──────────────────────────────────────────────────────────
    "hip_hop": [
        "hip hop", "rap", "trap", "drill", "grime", "phonk",
        "boom bap", "gangster rap", "g funk", "crunk",
        "hyphy", "memphis hip hop", "dirty south rap", "southern hip hop",
        "east coast hip hop", "west coast rap", "atl hip hop", "atl trap",
        "chicago rap", "detroit hip hop", "houston rap", "miami hip hop",
        "new orleans rap", "nyc rap", "bronx hip hop", "queens hip hop",
        "philly rap", "dmv rap", "toronto rap", "florida rap",
        "oakland hip hop", "cali rap", "chicano rap", "west coast trap",
        "underground hip hop", "underground rap", "conscious hip hop",
        "hardcore hip hop", "abstract hip hop", "experimental hip hop",
        "alternative hip hop", "indie hip hop", "lgbtq+ hip hop",
        "christian hip hop", "christian trap",
        "emo rap", "sad rap", "melodic rap", "melodic drill",
        "viral rap", "meme rap", "aesthetic rap", "battle rap",
        "old school hip hop", "turntablism",
        "trip hop", "lo-fi beats", "chillhop", "lo-fi chill",
        "vapor trap", "dark trap", "bass trap", "electronic trap",
        "drift phonk", "plugg", "pluggnb",
        "german hip hop", "german trap", "german underground rap",
        "german drill", "german cloud rap", "oldschool deutschrap",
        "french hip hop", "rap francais", "francoton", "rap calme",
        "rap inde", "rap marseille", "rap belge", "drill francais",
        "dutch hip hop", "dutch rap pop", "dutch drill", "dutch trap",
        "polish hip hop", "polish trap", "polish old school hip hop",
        "polish alternative rap",
        "russian hip hop", "russian trap", "russian drill",
        "russian gangster rap", "russian underground rap", "russian drain",
        "swedish hip hop", "swedish trap", "swedish trap pop",
        "swedish gangsta rap", "swedish drill",
        "norwegian hip hop", "norwegian pop rap",
        "danish hip hop", "finnish hip hop", "suomirap", "finnish trap",
        "czech hip hop", "czsk hip hop", "czsk emo rap",
        "slovak hip hop", "slovak trap",
        "hungarian hip hop", "magyar trap",
        "italian hip hop", "rap napoletano", "italian underground hip hop",
        "trap italiana",
        "spanish hip hop", "rap espanol", "drill espanol",
        "rap underground espanol", "boom bap espanol",
        "greek hip hop", "greek trap", "greek underground rap", "greek drill",
        "turkish hip hop", "turkish trap", "turkish trap pop",
        "new school turkce rap", "turkce drill",
        "uk hip hop", "uk drill", "uk alternative hip hop", "london rap",
        "canadian hip hop", "australian hip hop",
        "australian underground hip hop", "aussie drill",
        "south african hip hop", "nigerian hip hop",
        "arabic hip hop", "egyptian hip hop",
        "rap maroc", "rai",
        "k-rap", "korean underground rap", "korean trap",
        "j-rap", "japanese trap",
        "chinese hip hop", "taiwan hip hop",
        "vietnamese hip hop", "vietnamese melodic rap", "vietnamese trap",
        "thai hip hop", "thai trap",
        "malay rap", "malaysian hip hop", "pinoy hip hop", "tagalog rap",
        "pinoy trap", "indonesian hip hop",
        "desi hip hop", "hindi hip hop", "punjabi hip hop",
        "south african trap",
        "latin hip hop", "trap latino", "trap argentino", "trap boricua",
        "trap chileno", "trap dominicano", "trap carioca", "trap tuga",
        "trap funk", "trap brasileiro", "trap queen", "trap triste",
        "trap mexicano", "detroit trap",
        "rap dominicano", "rap chileno", "rap latina",
        "rap cristiano", "rap conciencia",
        "rap uliczny", "rap angolano", "rap tunisien",
        "hip pop", "urban contemporary", "pop rap",
        "belgian hip hop", "bulgarian hip hop", "romanian trap", "romanian rap",
        "latvian hip hop", "lithuanian hip hop", "ukrainian hip hop",
        "israeli hip hop", "israeli trap",
        "colombian hip hop", "venezuelan hip hop", "argentine hip hop",
        "mexican hip hop", "rap underground mexicano",
        "hip hop tuga", "hip hop quebecois",
        "frauenrap", "schweizer rap", "swiss hip hop",
        "hamburg hip hop", "vlaamse rap", "basshall",
    ],
    # ── 2 · ROCK ─────────────────────────────────────────────────────────────
    "rock": [
        "rock", "metal", "punk", "grunge", "hardcore",
        "classic rock", "album rock", "hard rock",
        "modern rock", "alternative rock", "indie rock", "art rock",
        "pop rock", "dance rock", "folk rock", "country rock",
        "blues rock", "blues-rock", "electric blues",
        "piano rock", "rap rock", "symphonic rock",
        "heartland rock", "roots rock", "permanent wave",
        "modern alternative rock", "modern alternative pop",
        "j-rock", "j-poprock", "anime rock", "japanese alternative rock",
        "turkish rock", "french rock", "dutch rock", "german rock",
        "czech rock", "russian rock", "ukrainian rock", "israeli rock",
        "latin rock", "rock en espanol", "rock nacional",
        "argentine rock", "chilean rock", "mexican rock",
        "brazilian rock", "rock kapak",
        "norwegian rock", "suomi rock", "icelandic rock",
        "australian rock", "belgian rock", "hungarian rock",
        "thai rock", "thai indie rock",
        "glam rock", "britpop", "new wave", "new wave pop",
        "post-punk", "shoegaze",
        "emo", "pop punk", "hardcore punk", "metalcore",
        "nu metal", "alternative metal", "progressive rock",
        "psychedelic rock", "stoner rock",
        "doom metal", "death metal", "black metal", "thrash metal",
        "speed metal", "power metal", "gothic metal",
        "rockabilly", "rock-and-roll",
        "stomp and holler", "new americana", "modern country rock",
    ],
    # ── 3 · ELECTRONIC ───────────────────────────────────────────────────────
    "electronic": [
        "edm", "electronic", "electronica",
        "house", "deep house", "tech house", "future house",
        "progressive house", "vocal house", "funky house", "soulful house",
        "tropical house", "bass house", "disco house", "deep disco house",
        "dutch house", "german house", "uk house", "chicago house",
        "classic house", "filter house", "float house",
        "bouncy house", "fidget house", "funky tech house",
        "deep euro house", "brazilian house", "australian house",
        "south african house", "afro house", "diva house",
        "techno", "minimal techno", "dark techno", "minimal tech house",
        "melodic techno", "destroy techno", "german techno",
        "hardcore techno", "uk tech house", "italian tech house",
        "trance", "progressive trance", "uplifting trance",
        "vocal trance", "psytrance", "psychedelic trance",
        "progressive psytrance", "progressive uplifting trance",
        "deep uplifting trance", "dutch trance", "bubble trance",
        "dubstep", "melodic dubstep", "gaming dubstep", "brostep",
        "classic dubstep", "filthstep", "chillstep",
        "drum and bass", "liquid funk", "jump up",
        "neurofunk", "dancefloor dnb", "uk dnb",
        "future bass", "complextro", "big room",
        "electro house", "progressive electro house",
        "electropop", "synth pop", "indietronica", "indie electropop",
        "french indietronica", "new french touch",
        "ambient", "compositional ambient", "chillwave",
        "downtempo", "intelligent dance music",
        "breakbeat", "big beat", "new rave", "rave funk",
        "hardstyle", "euphoric hardstyle", "rawstyle", "happy hardcore",
        "uk garage", "uk bass", "uk funky", "uk dance", "bassline",
        "moombahton", "gaming edm", "brazilian edm", "dutch edm",
        "turkish edm", "russian edm", "mexican edm", "indian edm",
        "belgian edm", "canadian electronic", "australian dance",
        "aussietronica", "australian electropop", "nz electronic",
        "icelandic electronic", "danish electronic",
        "russian electronic", "russian dance", "russian dance pop",
        "chinese electropop",
        "electro", "electroclash", "electra", "electro swing",
        "deconstructed club", "dark clubbing", "circuit",
        "microhouse", "organic electronic", "organic house",
        "tribal house", "wonky", "glitchcore",
        "future garage", "post-disco", "nu disco", "disco",
        "balearic", "slap house", "proto-hyperpop", "covertronica",
        "sky room", "groove room", "wave", "solo wave",
        "hamburg electronic", "dub",
    ],
    # ── 4 · LATIN ────────────────────────────────────────────────────────────
    "latin": [
        "reggaeton", "reggaeton flow", "reggaeton colombiano",
        "reggaeton mexicano", "reggaeton chileno",
        "salsa", "salsa peruana", "salsa puertorriquena",
        "salsa international", "modern salsa",
        "cumbia", "cumbia pop", "cumbia villera", "cumbia chilena",
        "cumbia uruguaya", "cumbia paraguaya", "cumbia 420",
        "corrido", "corridos tumbados", "corridos alternativos",
        "nueva musica mexicana", "musica mexicana",
        "sertanejo", "sertanejo pop", "sertanejo universitario",
        "forro", "pagode", "pagode novo",
        "axe", "carnaval", "samba", "bossa nova", "mpb", "nova mpb",
        "funk carioca", "funk mtg", "funk ostentacao", "funk paulista",
        "funk bh", "funk mandelao", "funk 150 bpm",
        "funk viral", "funk pop", "funk consciente", "brega funk",
        "arrocha", "arrochadeira",
        "latin pop", "latin rock", "latin alternative",
        "latin arena pop", "latin viral pop", "latin christian",
        "latin jazz", "latin talent show", "latin hip hop",
        "electro latino",
        "tropical", "tropical house", "deep tropical house",
        "ranchera", "mariachi", "banda", "norteno", "sierreno",
        "vallenato", "vallenato moderno", "musica popular colombiana",
        "colombian pop",
        "bachata", "bachata dominicana", "dembow",
        "merengue", "plena uruguaya",
        "bolero", "rumba", "guaracha", "perreo",
        "nueva cancion", "trova", "folklore argentino",
        "flamenco", "pop flamenco", "flamenco urbano", "nuevo flamenco",
        "urbano espanol", "urbano chileno", "cantautor",
        "soca", "champeta", "cubaton", "rkt",
    ],
    # ── 5 · R&B / SOUL ───────────────────────────────────────────────────────
    "rnb_soul": [
        "r&b", "neo soul", "indie soul", "indie r&b", "alternative r&b",
        "contemporary r&b", "uk contemporary r&b", "canadian contemporary r&b",
        "chill r&b", "quiet storm",
        "new jack swing", "classic soul", "southern soul", "british soul",
        "swedish soul", "soul flow",
        "gospel", "christian music", "ccm", "worship", "adoracao",
        "latin worship", "brazilian gospel",
        "korean r&b", "japanese r&b", "chinese r&b",
        "r&b en espanol", "r&b brasileiro",
        "pop r&b", "pop soul", "neo r&b",
        "afro soul", "afroswing", "pluggnb", "soul", "funk",
    ],
    # ── 6 · COUNTRY / FOLK ───────────────────────────────────────────────────
    "country_folk": [
        "country", "folk", "americana", "bluegrass",
        "contemporary country", "country pop", "country rock",
        "modern country rock", "outlaw country", "country dawn",
        "country road", "folk-pop", "indie folk", "folk rock",
        "czech folk", "turkish folk",
        "new americana", "heartland rock", "roots rock",
        "singer-songwriter", "acoustic pop", "indiecoustica",
        "stomp and holler", "fado", "chanson",
        "nueva cancion", "trova",
        "norske viser", "nouvelle chanson francaise",
    ],
    # ── 7 · CLASSICAL / JAZZ ─────────────────────────────────────────────────
    "classical_jazz": [
        "classical", "orchestra", "orchestral", "chamber", "baroque",
        "opera", "operatic", "choral", "choir",
        "classical performance", "classical piano", "classical guitar",
        "classical soprano", "classical tenor", "classical mezzo-soprano",
        "classical cello", "classical organ",
        "early music", "historically informed performance",
        "post-romantic era", "late romantic era", "early modern classical",
        "neo-classical", "baroque ensemble",
        "british orchestra", "nordic orchestra",
        "japanese classical performance", "icelandic classical",
        "jazz", "vocal jazz", "jazz piano", "jazz fusion",
        "jazz saxophone", "jazz trumpet", "contemporary jazz",
        "bebop", "big band", "smooth jazz", "nu jazz",
        "latin jazz", "indonesian jazz", "turkish jazz",
        "swedish jazz", "contemporary vocal jazz", "chamber orchestra",
    ],
    # ── 8 · WORLD / REGIONAL ─────────────────────────────────────────────────
    "world_regional": [
        "afrobeats", "afropop", "amapiano", "afroswing",
        "afro house", "afro dancehall", "afro soul",
        "azontobeats", "azonto",
        "dancehall", "reggae", "modern reggae", "roots reggae",
        "reggae fusion", "reggae rock", "jamaican dancehall",
        "old school dancehall", "dancehall queen", "uk dancehall",
        "french reggae", "german reggae", "swedish reggae",
        "brazilian reggae", "reggae en espanol", "j-reggae",
        "lovers rock", "dub", "soca", "zouk riddim",
        "kizomba", "kuduro", "afrikaans", "musica angolana",
        "khaliji", "khaleeji iraqi", "mizrahi",
        "rai algerien", "mahraganat", "arabesk",
        "bhangra", "sufi", "ghazal", "indian classical",
        "dangdut", "dangdut koplo",
        "k-indie", "otacore", "anime", "shibuya-kei", "vocaloid",
        "flamenco", "nuevo flamenco",
        "arab pop", "lebanese pop",
        "egyptian pop", "egyptian hip hop", "egyptian trap",
        "blues", "samba", "mpb", "fado", "tango",
        "celtic", "russelater",
    ],
}


def parse_list_col(val) -> list:
    if pd.isna(val) or str(val).strip() in ("", "[]", "nan", "None"):
        return []
    try:
        parsed = ast.literal_eval(str(val))
        return [str(x).lower().strip() for x in parsed] if isinstance(parsed, list) else []
    except Exception:
        return []


def map_macro_genre(genre_list: list) -> int:
    if not genre_list:
        return -1
    joined = " | ".join(genre_list)
    for idx, (_, keywords) in enumerate(MACRO_GENRES.items()):
        if any(kw in joined for kw in keywords):
            return idx
    return -1


def create_stratified_splits(y: torch.Tensor, train_ratio=0.6, val_ratio=0.2, seed=42):
    g = torch.Generator().manual_seed(seed)
    n = y.size(0)
    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask = torch.zeros(n, dtype=torch.bool)
    test_mask = torch.zeros(n, dtype=torch.bool)

    for c in [c.item() for c in torch.unique(y) if c.item() >= 0]:
        idx = (y == c).nonzero(as_tuple=True)[0]
        perm = idx[torch.randperm(idx.size(0), generator=g)]
        n_tr = int(len(perm) * train_ratio)
        n_va = int(len(perm) * val_ratio)
        train_mask[perm[:n_tr]] = True
        val_mask[perm[n_tr : n_tr + n_va]] = True
        test_mask[perm[n_tr + n_va :]] = True

    return train_mask, val_mask, test_mask


def explore_and_build(
    raw_dir: str = "data/raw",
    processed_dir: str = "early_experiments/processed",
    audit_path: str = "early_experiments/results/dataset_audits/01_spotify_genre_exploration.json",
    split_seed: int = 42,
):
    nodes_path = Path(raw_dir) / "nodes.csv"
    edges_path = Path(raw_dir) / "edges.csv"

    nodes_df = pd.read_csv(nodes_path)
    edges_df = pd.read_csv(edges_path)

    raw_stats = {
        "raw_nodes_rows": int(len(nodes_df)),
        "raw_unique_spotify_ids": int(nodes_df["spotify_id"].nunique()),
        "raw_edges_rows": int(len(edges_df)),
        "columns_nodes": list(nodes_df.columns),
        "columns_edges": list(edges_df.columns),
        "null_counts_nodes": nodes_df.isna().sum().to_dict(),
    }

    # 1. Deduplicate nodes & map IDs
    nodes_df = nodes_df.drop_duplicates(subset=["spotify_id"]).reset_index(drop=True)
    id_to_idx = {sid: i for i, sid in enumerate(nodes_df["spotify_id"])}

    src = edges_df["id_0"].map(id_to_idx)
    dst = edges_df["id_1"].map(id_to_idx)
    valid = src.notna() & dst.notna()
    edge_index = torch.tensor(
        np.vstack([src[valid].astype(int), dst[valid].astype(int)]), dtype=torch.long
    )
    edge_index, _ = remove_self_loops(edge_index)
    edge_index = to_undirected(edge_index, num_nodes=len(nodes_df))

    # 2. Connected components audit & LCC extraction
    row, col = edge_index.numpy()
    adj = sp.csr_matrix((np.ones(len(row)), (row, col)), shape=(len(nodes_df), len(nodes_df)))
    n_components, comp_labels = connected_components(adj, directed=False)
    comp_sizes = np.bincount(comp_labels)
    lcc_id = int(comp_sizes.argmax())
    keep_mask = comp_labels == lcc_id

    nodes_lcc = nodes_df[keep_mask].reset_index(drop=True)
    old_to_new = {old_i: new_i for new_i, old_i in enumerate(np.where(keep_mask)[0])}
    edge_keep = np.isin(row, list(old_to_new.keys())) & np.isin(col, list(old_to_new.keys()))
    lcc_edge_index = to_undirected(
        torch.tensor(
            np.vstack([
                [old_to_new[r] for r in row[edge_keep]],
                [old_to_new[c] for c in col[edge_keep]],
            ]),
            dtype=torch.long,
        )
    )

    num_nodes = len(nodes_lcc)
    deg = degree(lcc_edge_index[0], num_nodes=num_nodes).numpy()

    # 3. Genre exploration & macro-genre label construction
    parsed_genres = [parse_list_col(g) for g in nodes_lcc["genres"]]
    raw_tag_counter = Counter(tag for tags in parsed_genres for tag in tags)
    y_genre = torch.tensor([map_macro_genre(g) for g in parsed_genres], dtype=torch.long)

    # 4. Leakage-free node feature matrix X (strictly excludes `genres`)
    parsed_charts = [parse_list_col(c) for c in nodes_lcc["chart_hits"]]
    followers_log = np.log1p(nodes_lcc["followers"].fillna(0).clip(lower=0).values)
    popularity = nodes_lcc["popularity"].fillna(0).values
    chart_count = np.array([len(c) for c in parsed_charts], dtype=float)
    has_chart = (chart_count > 0).astype(float)
    deg_log = np.log1p(deg)

    x_raw = np.column_stack([followers_log, popularity, chart_count, has_chart, deg_log])
    x_scaled = torch.tensor(StandardScaler().fit_transform(x_raw), dtype=torch.float)

    # 5. Deterministic splits & homophily calculation
    tr_mask, va_mask, te_mask = create_stratified_splits(y_genre, seed=split_seed)
    labeled_mask = y_genre >= 0
    labeled_edges = labeled_mask[lcc_edge_index[0]] & labeled_mask[lcc_edge_index[1]]
    edge_hom = homophily(lcc_edge_index[:, labeled_edges], y_genre, method="edge")
    node_hom = homophily(lcc_edge_index[:, labeled_edges], y_genre, method="node")

    data = Data(
        x=x_scaled,
        edge_index=lcc_edge_index,
        y=y_genre,
        train_mask=tr_mask,
        val_mask=va_mask,
        test_mask=te_mask,
    )

    Path(processed_dir).mkdir(parents=True, exist_ok=True)
    torch.save(data, Path(processed_dir) / "spotify_genre_lcc.pt")

    class_names = list(MACRO_GENRES.keys())
    class_counts = {
        class_names[i]: int((y_genre == i).sum().item()) for i in range(len(class_names))
    }

    report = {
        "raw_audit": raw_stats,
        "graph_topology_lcc": {
            "total_connected_components": int(n_components),
            "lcc_nodes": int(num_nodes),
            "lcc_node_coverage_pct": round(100.0 * num_nodes / len(nodes_df), 2),
            "lcc_undirected_edge_entries": int(lcc_edge_index.size(1)),
            "degree_min": int(deg.min()),
            "degree_median": float(np.median(deg)),
            "degree_mean": round(float(deg.mean()), 2),
            "degree_max": int(deg.max()),
        },
        "genre_label_audit": {
            "top_15_raw_genre_tags": dict(raw_tag_counter.most_common(15)),
            "labeled_nodes_count": int(labeled_mask.sum().item()),
            "unlabeled_context_nodes_count": int((~labeled_mask).sum().item()),
            "macro_class_distribution": class_counts,
            "edge_homophily_labeled_subgraph": round(float(edge_hom), 4),
            "node_homophily_labeled_subgraph": round(float(node_hom), 4),
        },
        "features_and_splits": {
            "feature_names": ["log1p_followers", "popularity", "chart_count", "has_chart", "log1p_degree"],
            "feature_dim": int(x_scaled.size(1)),
            "split_seed": split_seed,
            "train_nodes": int(tr_mask.sum().item()),
            "val_nodes": int(va_mask.sum().item()),
            "test_nodes": int(te_mask.sum().item()),
        },
    }

    Path(audit_path).parent.mkdir(parents=True, exist_ok=True)
    with open(audit_path, "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    return data, report


if __name__ == "__main__":
    explore_and_build()