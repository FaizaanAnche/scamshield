"""Step 6: dimensionality reduction (PCA, t-SNE) and K-Means clustering of scam messages.

TF-IDF -> TruncatedSVD (50 dims) -> PCA / t-SNE for 2-D maps, and K-Means (with silhouette scores)
to look for scam families without using the scam_type labels. Cluster purity against the real
scam types tells you how much structure the unsupervised view recovers.

Usage: python scripts/06_explore_clusters.py [--max-points 3000]
Outputs: reports/figures/pca.png, tsne.png, kmeans_silhouette.png, reports/cluster_report.md
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.decomposition import PCA, TruncatedSVD  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.metrics import silhouette_score  # noqa: E402
from sklearn.preprocessing import normalize  # noqa: E402

from scamshield import config as C  # noqa: E402
from scamshield import models as M  # noqa: E402

COLORS = {"safe": "#4c9f70", "spam": "#e0a030", "scam": "#d64550"}


def scatter(ax, emb, labels, title):
    for lab in C.CLASSES:
        m = labels == lab
        ax.scatter(emb[m, 0], emb[m, 1], s=8, alpha=0.6, c=COLORS[lab], label=lab)
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-points", type=int, default=3000)
    args = ap.parse_args()
    C.ensure_dirs()
    df = pd.read_csv(C.PROCESSED_DIR / "all.csv", keep_default_na=False)
    # keep every custom (Hinglish/English scam) message, subsample the large public set
    custom, public = df[df.source != "uci"], df[df.source == "uci"]
    public = public.sample(n=max(0, min(len(public), args.max_points - len(custom))), random_state=C.RANDOM_STATE)
    df = pd.concat([custom, public]).reset_index(drop=True)

    tfidf = M.tfidf_full(10000, 15000)
    Xs = tfidf.fit_transform(df.text)
    Z = normalize(TruncatedSVD(n_components=50, random_state=C.RANDOM_STATE).fit_transform(Xs))
    labels = df.label.values

    pca = PCA(n_components=2, random_state=C.RANDOM_STATE)
    P = pca.fit_transform(Z)
    fig, ax = plt.subplots(figsize=(6, 5)); scatter(ax, P, labels, f"PCA (2 components explain {pca.explained_variance_ratio_.sum():.0%} of the 50-d variance)")
    ax.legend(); fig.tight_layout(); fig.savefig(C.FIGURES_DIR / "pca.png", dpi=150); plt.close(fig)

    T = TSNE(n_components=2, perplexity=30, init="pca", random_state=C.RANDOM_STATE).fit_transform(Z)
    fig, ax = plt.subplots(figsize=(6, 5)); scatter(ax, T, labels, "t-SNE")
    ax.legend(); fig.tight_layout(); fig.savefig(C.FIGURES_DIR / "tsne.png", dpi=150); plt.close(fig)

    # K-Means on scam messages only: can we rediscover the scam families?
    scam = df[df.label == "scam"].reset_index(drop=True)
    report = ["# Clustering report", "", f"Messages used for the maps: {len(df)}. K-Means is run on the {len(scam)} scam messages only.", ""]
    if len(scam) >= 30:
        Zs = normalize(TruncatedSVD(n_components=min(30, len(scam) - 1), random_state=C.RANDOM_STATE).fit_transform(
            M.tfidf_full(5000, 8000).fit_transform(scam.text)))
        ks = list(range(2, min(13, len(scam) // 5)))
        sil = []
        for k in ks:
            km = KMeans(n_clusters=k, n_init=10, random_state=C.RANDOM_STATE).fit(Zs)
            sil.append(silhouette_score(Zs, km.labels_))
        fig, ax = plt.subplots(figsize=(5, 3.2)); ax.plot(ks, sil, marker="o")
        ax.set_xlabel("k"); ax.set_ylabel("silhouette"); ax.set_title("K-Means on scam messages")
        fig.tight_layout(); fig.savefig(C.FIGURES_DIR / "kmeans_silhouette.png", dpi=150); plt.close(fig)

        n_types = scam[scam.scam_type != "none"].scam_type.nunique()
        k = n_types if n_types >= 2 else ks[int(np.argmax(sil))]
        km = KMeans(n_clusters=k, n_init=10, random_state=C.RANDOM_STATE).fit(Zs)
        scam["cluster"] = km.labels_
        report += [f"Best silhouette at k={ks[int(np.argmax(sil))]} ({max(sil):.3f}); k={k} used below (= number of labeled scam types).", ""]
        vec = M.tfidf_small(2000)
        Xw = vec.fit_transform(scam.text)
        terms = np.array(vec.get_feature_names_out())
        for c in range(k):
            idx = np.where(scam.cluster == c)[0]
            top = terms[np.asarray(Xw[idx].mean(axis=0)).ravel().argsort()[::-1][:8]]
            types = scam.iloc[idx].scam_type.value_counts().head(3).to_dict()
            report.append(f"- **Cluster {c}** ({len(idx)} messages): top terms `{', '.join(top)}`; most common true scam types {types}")
        typed = scam[scam.scam_type != "none"]
        if len(typed):
            purity = typed.groupby("cluster").scam_type.agg(lambda s: s.value_counts().iloc[0]).sum() / len(typed)
            report += ["", f"Cluster purity against labeled scam types: **{purity:.2f}** (1.0 = every cluster is one scam type)."]
    else:
        report.append("Not enough scam messages for K-Means yet (need at least 30).")
    (C.REPORTS_DIR / "cluster_report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    print(f"\nFigures saved to {C.FIGURES_DIR}")


if __name__ == "__main__":
    main()
