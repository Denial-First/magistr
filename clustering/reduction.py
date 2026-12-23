def make_umap(random_state=42):
    from umap import UMAP

    return UMAP(
        n_neighbors=10,
        n_components=5,
        min_dist=0.0,
        metric="cosine",
        random_state=random_state,
        init="random",
        n_jobs=1,
    )
