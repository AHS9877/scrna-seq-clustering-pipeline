"""Real-data PBMC scRNA-seq analysis using the public 10x PBMC 3k dataset.

Dataset: 3k PBMCs from a healthy donor, 10x Genomics filtered
gene-barcode matrix (hg19). The archive is downloaded from 10x Genomics and
cached under data/pbmc3k/; it is not redistributed with this repository.

Workflow: QC -> filtering -> CP10k/log1p normalisation -> HVG selection ->
PCA -> kNN/SNN graph -> Louvain-style modularity clustering -> marker genes
-> cautious canonical-marker annotation.

Only NumPy, pandas, SciPy and Matplotlib are required. The 2-D figure is PCA,
not UMAP, and is labelled as such.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.io import mmread
from scipy.spatial.distance import cdist
from scipy.sparse.linalg import svds

ROOT = Path(__file__).resolve().parent.parent
DATA_URL = (
    "https://cf.10xgenomics.com/samples/cell/pbmc3k/"
    "pbmc3k_filtered_gene_bc_matrices.tar.gz"
)
DEFAULT_DATA_DIR = ROOT / "data" / "pbmc3k"
DEFAULT_RESULTS_DIR = ROOT / "results" / "real_pbmc3k"

CANONICAL_MARKERS = {
    "CD4 T cells": ["IL7R", "CCR7", "CD3D", "CD4", "LTB"],
    "CD8 T cells": ["CD8A", "CD8B", "CD3D", "GZMK", "CCL5"],
    "B cells": ["MS4A1", "CD79A", "CD74", "HLA-DRA"],
    "NK cells": ["GNLY", "NKG7", "KLRD1", "PRF1"],
    "CD14+ monocytes": ["CD14", "LYZ", "S100A8", "S100A9"],
    "FCGR3A+ monocytes": ["FCGR3A", "MS4A7", "LYZ"],
    "Dendritic cells": ["FCER1A", "CST3", "HLA-DPA1"],
    "Platelets": ["PPBP", "PF4", "GP9"],
}


def download_dataset(data_dir: Path) -> Path:
    """Download and safely extract the 10x PBMC 3k archive if needed."""
    matrix_dir = data_dir / "filtered_gene_bc_matrices" / "hg19"
    if (matrix_dir / "matrix.mtx").exists():
        return matrix_dir

    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "pbmc3k_filtered_gene_bc_matrices.tar.gz"
    if not archive.exists():
        request = urllib.request.Request(
            DATA_URL, headers={"User-Agent": "Mozilla/5.0 (compatible; research-script/1.0)"}
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            archive.write_bytes(response.read())

    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            target = (data_dir / member.name).resolve()
            if not str(target).startswith(str(data_dir.resolve())):
                raise ValueError(f"Unsafe archive member: {member.name}")
        tar.extractall(data_dir)

    if not (matrix_dir / "matrix.mtx").exists():
        raise FileNotFoundError(f"Expected matrix not found in {matrix_dir}")
    return matrix_dir


def load_10x_matrix(matrix_dir: Path):
    """Load cells x genes counts, aggregating duplicate gene symbols."""
    matrix = mmread(matrix_dir / "matrix.mtx").tocsr()  # genes x cells
    genes = pd.read_csv(
        matrix_dir / "genes.tsv", sep="\t", header=None, names=["ensembl_id", "symbol"]
    )
    barcodes = pd.read_csv(matrix_dir / "barcodes.tsv", sep="\t", header=None)[0].tolist()
    counts = matrix.T.tocsr().astype(np.float64)  # cells x genes

    symbols = genes["symbol"].astype(str).to_numpy()
    unique_symbols, inverse = np.unique(symbols, return_inverse=True)
    if len(unique_symbols) != len(symbols):
        grouping = sparse.csr_matrix(
            (np.ones(len(symbols)), (np.arange(len(symbols)), inverse)),
            shape=(len(symbols), len(unique_symbols)),
        )
        counts = (counts @ grouping).tocsr()
        symbols = unique_symbols
    return counts, barcodes, symbols


def compute_qc(counts: sparse.csr_matrix, symbols: np.ndarray) -> pd.DataFrame:
    total_counts = np.asarray(counts.sum(axis=1)).ravel()
    n_genes = np.asarray((counts > 0).sum(axis=1)).ravel()
    mt_mask = np.char.startswith(np.char.upper(symbols.astype(str)), "MT-")
    mt_counts = (
        np.asarray(counts[:, mt_mask].sum(axis=1)).ravel()
        if mt_mask.any()
        else np.zeros(counts.shape[0])
    )
    return pd.DataFrame(
        {
            "n_counts": total_counts,
            "n_genes": n_genes,
            "percent_mt": np.where(total_counts > 0, 100 * mt_counts / total_counts, 0),
        }
    )


def filter_cells_and_genes(counts, symbols, qc):
    """Seurat-tutorial-style cell thresholds; genes detected in >=3 cells."""
    keep_cells = (
        (qc["n_genes"] > 200) & (qc["n_genes"] < 2500) & (qc["percent_mt"] < 5)
    ).to_numpy()
    counts = counts[keep_cells]
    cells_per_gene = np.asarray((counts > 0).sum(axis=0)).ravel()
    keep_genes = cells_per_gene >= 3
    return counts[:, keep_genes].tocsr(), symbols[keep_genes], keep_cells, keep_genes


def normalize_log1p(counts: sparse.csr_matrix, target_sum: float = 10_000):
    library = np.asarray(counts.sum(axis=1)).ravel()
    scale = target_sum / library
    normalized = sparse.diags(scale) @ counts
    normalized.data = np.log1p(normalized.data)
    return normalized.tocsr()


def select_hvgs(normalized, symbols, n_top: int = 2000):
    """Dispersion HVGs, mean-binned z-scores; mitochondrial genes excluded."""
    mean = np.asarray(normalized.mean(axis=0)).ravel()
    mean_sq = np.asarray(normalized.multiply(normalized).mean(axis=0)).ravel()
    variance = np.maximum(mean_sq - mean**2, 0)
    dispersion = variance / (mean + 1e-12)

    eligible = ~np.char.startswith(np.char.upper(symbols.astype(str)), "MT-")
    ranks = pd.Series(mean).rank(method="first").to_numpy()
    bins = pd.qcut(ranks, q=20, labels=False)
    z = np.full(len(symbols), -np.inf)
    for b in np.unique(bins):
        idx = (bins == b) & eligible
        if idx.sum() > 1:
            z[idx] = (dispersion[idx] - dispersion[idx].mean()) / (
                dispersion[idx].std() + 1e-12
            )
    order = np.argsort(-z)
    selected = np.sort(order[: min(n_top, int(eligible.sum()))])
    table = pd.DataFrame(
        {
            "gene": symbols[selected],
            "mean_log_expression": mean[selected],
            "dispersion": dispersion[selected],
            "dispersion_z": z[selected],
        }
    ).sort_values("dispersion_z", ascending=False)
    return selected, table


def run_pca(normalized, hvg_idx, n_components: int = 50):
    X = normalized[:, hvg_idx].toarray().astype(np.float64)
    centre = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale == 0] = 1
    X = np.clip((X - centre) / scale, -10, 10)
    # Deterministic starting vector for reproducibility.
    v0 = np.linspace(1.0, 2.0, min(X.shape))
    v0 /= np.linalg.norm(v0)
    u, singular, vt = svds(X, k=n_components, v0=v0)
    order = np.argsort(-singular)
    singular, u, vt = singular[order], u[:, order], vt[order]
    pcs = u * singular
    variance = singular**2 / (X.shape[0] - 1)
    total_variance = float(np.sum(np.var(X, axis=0, ddof=1)))
    explained = variance / total_variance
    return pcs, explained, vt


def build_snn_graph(pcs: np.ndarray, k: int = 15) -> sparse.csr_matrix:
    distances = cdist(pcs, pcs)
    neighbours = np.argpartition(distances, kth=k, axis=1)[:, : k + 1]
    # Sort each row and drop self.
    rows, cols = [], []
    neighbour_sets = []
    for i in range(pcs.shape[0]):
        ordered = neighbours[i][np.argsort(distances[i, neighbours[i]])]
        ordered = ordered[ordered != i][:k]
        neighbour_sets.append(set(ordered.tolist()))
        rows.extend([i] * len(ordered))
        cols.extend(ordered.tolist())
    knn = sparse.csr_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(pcs.shape[0], pcs.shape[0])
    )
    knn = knn.maximum(knn.T)

    # SNN Jaccard weights from shared neighbours.
    shared = (knn @ knn).tocoo()
    degrees = np.asarray(knn.sum(axis=1)).ravel()
    keep = (shared.row < shared.col) & (shared.data > 0)
    r, c, overlap = shared.row[keep], shared.col[keep], shared.data[keep]
    weights = overlap / (degrees[r] + degrees[c] - overlap)
    graph = sparse.csr_matrix(
        (np.concatenate([weights, weights]),
         (np.concatenate([r, c]), np.concatenate([c, r]))),
        shape=knn.shape,
    )
    return graph


def _louvain_local_moving(graph: sparse.csr_matrix, resolution: float,
                          seed: int, max_passes: int = 50) -> np.ndarray:
    """One Louvain local-moving phase on a weighted graph."""
    graph = graph.tocsr()
    n = graph.shape[0]
    labels = np.arange(n)
    degree = np.asarray(graph.sum(axis=1)).ravel()
    total_weight = degree.sum()
    community_degree = degree.copy()
    rng = np.random.default_rng(seed)

    for _ in range(max_passes):
        moved = 0
        for node in rng.permutation(n):
            current = labels[node]
            start, end = graph.indptr[node], graph.indptr[node + 1]
            neighbour_weights: dict[int, float] = {}
            for neighbour, weight in zip(graph.indices[start:end], graph.data[start:end]):
                if neighbour == node:
                    continue
                community = labels[neighbour]
                neighbour_weights[community] = (
                    neighbour_weights.get(community, 0.0) + float(weight)
                )

            community_degree[current] -= degree[node]
            best_community, best_gain = current, 0.0
            # Gain proportional to modularity change; constant terms omitted.
            current_gain = neighbour_weights.get(current, 0.0) - resolution * (
                degree[node] * community_degree[current] / total_weight
            )
            best_gain = current_gain
            for community, weight in neighbour_weights.items():
                gain = weight - resolution * (
                    degree[node] * community_degree[community] / total_weight
                )
                if gain > best_gain + 1e-12:
                    best_community, best_gain = community, gain
            labels[node] = best_community
            community_degree[best_community] += degree[node]
            moved += int(best_community != current)
        if moved == 0:
            break

    _, labels = np.unique(labels, return_inverse=True)
    return labels


def louvain_clustering(graph: sparse.csr_matrix, resolution: float = 0.8,
                       seed: int = 42, max_levels: int = 10) -> np.ndarray:
    """Multi-level Louvain clustering: local moving plus graph aggregation."""
    current_graph = graph.tocsr().astype(float)
    overall_labels = np.arange(graph.shape[0])

    for level in range(max_levels):
        level_labels = _louvain_local_moving(
            current_graph, resolution=resolution, seed=seed + level
        )
        overall_labels = level_labels[overall_labels]
        n_communities = len(np.unique(level_labels))
        if n_communities == current_graph.shape[0] or n_communities == 1:
            break

        membership = sparse.csr_matrix(
            (
                np.ones(current_graph.shape[0]),
                (np.arange(current_graph.shape[0]), level_labels),
            ),
            shape=(current_graph.shape[0], n_communities),
        )
        current_graph = (membership.T @ current_graph @ membership).tocsr()

    _, overall_labels = np.unique(overall_labels, return_inverse=True)
    return overall_labels


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    adjusted = ranked * len(p) / (np.arange(len(p)) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    out = np.empty_like(adjusted)
    out[order] = np.clip(adjusted, 0, 1)
    return out


def find_markers(normalized, symbols, labels, top_n: int = 15) -> pd.DataFrame:
    """Welch t-test markers per cluster versus all other cells."""
    X = normalized.toarray().astype(np.float64)
    detected = X > 0
    records = []
    for cluster in np.unique(labels):
        inside = labels == cluster
        outside = ~inside
        mean_in, mean_out = X[inside].mean(axis=0), X[outside].mean(axis=0)
        var_in = X[inside].var(axis=0, ddof=1)
        var_out = X[outside].var(axis=0, ddof=1)
        se = np.sqrt(var_in / inside.sum() + var_out / outside.sum())
        t_stat = np.divide(mean_in - mean_out, se, out=np.zeros_like(se), where=se > 0)
        # Normal approximation is adequate for ranking in this portfolio workflow;
        # exact Welch df would not materially change top markers at this n.
        p_values = 2 * stats.norm.sf(np.abs(t_stat))
        frame = pd.DataFrame(
            {
                "cluster": int(cluster),
                "gene": symbols,
                "mean_log_expression_in": mean_in,
                "mean_log_expression_out": mean_out,
                "log_expression_difference": mean_in - mean_out,
                "pct_detected_in": detected[inside].mean(axis=0),
                "pct_detected_out": detected[outside].mean(axis=0),
                "p_value": p_values,
                "p_adj_bh": benjamini_hochberg(p_values),
            }
        )
        frame = frame[
            (frame["p_adj_bh"] < 0.05)
            & (frame["log_expression_difference"] > 0.25)
            & (frame["pct_detected_in"] >= 0.10)
        ].sort_values(
            ["log_expression_difference", "p_adj_bh"], ascending=[False, True]
        ).head(top_n)
        records.append(frame)
    return pd.concat(records, ignore_index=True)


def annotation_scores(normalized, symbols, labels):
    symbol_to_idx = {gene: i for i, gene in enumerate(symbols)}
    X = normalized
    rows = []
    for cluster in np.unique(labels):
        mask = labels == cluster
        row = {"cluster": int(cluster), "n_cells": int(mask.sum())}
        for cell_type, markers in CANONICAL_MARKERS.items():
            present = [symbol_to_idx[g] for g in markers if g in symbol_to_idx]
            if not present:
                row[cell_type] = np.nan
                continue
            sub = X[mask][:, present]
            mean_expr = float(np.asarray(sub.mean(axis=0)).mean())
            pct = float(np.asarray((sub > 0).mean(axis=0)).mean())
            # Transparent score combining abundance and detection.
            row[cell_type] = mean_expr * pct
        rows.append(row)
    scores = pd.DataFrame(rows)
    score_cols = [c for c in scores.columns if c not in ("cluster", "n_cells")]
    scores["putative_annotation"] = scores[score_cols].idxmax(axis=1)
    sorted_scores = np.sort(scores[score_cols].to_numpy(), axis=1)
    scores["top_score"] = sorted_scores[:, -1]
    scores["second_score"] = sorted_scores[:, -2]
    scores["score_margin"] = scores["top_score"] - scores["second_score"]
    return scores


def make_figures(qc_before, qc_after, pcs, labels, annotations, results_dir):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, column, title in zip(
        axes,
        ["n_genes", "n_counts", "percent_mt"],
        ["Genes per cell", "UMI counts per cell", "Mitochondrial counts (%)"],
    ):
        bins = np.histogram_bin_edges(qc_before[column], bins=50)
        ax.hist(qc_before[column], bins=bins, alpha=0.55, label="Before filtering")
        ax.hist(qc_after[column], bins=bins, alpha=0.75, label="After filtering")
        ax.set_xlabel(title)
        ax.set_ylabel("Cells")
        ax.set_title(title)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(results_dir / "pbmc3k_qc.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for cluster in np.unique(labels):
        mask = labels == cluster
        axes[0].scatter(pcs[mask, 0], pcs[mask, 1], s=7, alpha=0.75,
                        label=str(cluster))
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].set_title("PBMC 3k clusters (PCA)")
    axes[0].legend(title="Cluster", markerscale=2, fontsize=8, frameon=False)

    label_map = dict(zip(annotations["cluster"], annotations["putative_annotation"]))
    cell_labels = np.array([label_map[c] for c in labels])
    for cell_type in sorted(set(cell_labels)):
        mask = cell_labels == cell_type
        axes[1].scatter(pcs[mask, 0], pcs[mask, 1], s=7, alpha=0.75,
                        label=cell_type)
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].set_title("Putative canonical-marker annotation (PCA)")
    axes[1].legend(markerscale=2, fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(results_dir / "pbmc3k_pca_clusters.png", dpi=200)
    plt.close(fig)


def marker_dotplot(normalized, symbols, labels, annotations, results_dir):
    genes = []
    for markers in CANONICAL_MARKERS.values():
        genes.extend([g for g in markers if g in symbols and g not in genes])
    idx = [int(np.where(symbols == g)[0][0]) for g in genes]
    clusters = sorted(np.unique(labels))
    mean_expr = np.zeros((len(clusters), len(genes)))
    pct = np.zeros_like(mean_expr)
    for i, cluster in enumerate(clusters):
        sub = normalized[labels == cluster][:, idx]
        mean_expr[i] = np.asarray(sub.mean(axis=0)).ravel()
        pct[i] = np.asarray((sub > 0).mean(axis=0)).ravel()

    fig, ax = plt.subplots(figsize=(12, 5.5))
    for i in range(len(clusters)):
        ax.scatter(
            np.arange(len(genes)), np.full(len(genes), i),
            s=20 + 220 * pct[i], c=mean_expr[i], cmap="viridis",
            vmin=0, vmax=max(mean_expr.max(), 0.1), edgecolors="grey", linewidths=0.3,
        )
    ax.set_xticks(np.arange(len(genes)), genes, rotation=60, ha="right")
    ylabels = [
        f"{c}: {annotations.loc[annotations.cluster == c, 'putative_annotation'].iloc[0]}"
        for c in clusters
    ]
    ax.set_yticks(np.arange(len(clusters)), ylabels)
    ax.set_xlabel("Canonical marker gene")
    ax.set_ylabel("Cluster")
    ax.set_title("Canonical marker expression by cluster")
    colour = plt.cm.ScalarMappable(cmap="viridis")
    colour.set_array(mean_expr)
    fig.colorbar(colour, ax=ax, label="Mean log-normalised expression")
    fig.tight_layout()
    fig.savefig(results_dir / "pbmc3k_canonical_marker_dotplot.png", dpi=200)
    plt.close(fig)


def analyse(data_dir: Path, results_dir: Path) -> dict:
    matrix_dir = download_dataset(data_dir)
    archive = data_dir / "pbmc3k_filtered_gene_bc_matrices.tar.gz"
    counts, barcodes, symbols = load_10x_matrix(matrix_dir)
    qc_before = compute_qc(counts, symbols)
    qc_before.insert(0, "barcode", barcodes)

    counts_qc, symbols_qc, keep_cells, keep_genes = filter_cells_and_genes(
        counts, symbols, qc_before
    )
    kept_barcodes = [b for b, keep in zip(barcodes, keep_cells) if keep]
    qc_after = qc_before.loc[keep_cells].reset_index(drop=True)

    normalized = normalize_log1p(counts_qc)
    hvg_idx, hvg_table = select_hvgs(normalized, symbols_qc, n_top=2000)
    pcs_all, explained, _ = run_pca(normalized, hvg_idx, n_components=50)
    pcs = pcs_all[:, :30]
    graph = build_snn_graph(pcs, k=15)
    labels = louvain_clustering(graph, resolution=1.5, seed=42)
    markers = find_markers(normalized, symbols_qc, labels, top_n=15)
    annotations = annotation_scores(normalized, symbols_qc, labels)

    results_dir.mkdir(parents=True, exist_ok=True)
    qc_before.to_csv(results_dir / "qc_metrics_before_filtering.csv", index=False)
    hvg_table.to_csv(results_dir / "highly_variable_genes.csv", index=False)
    markers.to_csv(results_dir / "marker_genes_per_cluster.csv", index=False)
    annotations.to_csv(results_dir / "cluster_annotation_scores.csv", index=False)

    annotation_map = dict(
        zip(annotations["cluster"], annotations["putative_annotation"])
    )
    metadata = qc_after.copy()
    metadata["cluster"] = labels
    metadata["putative_annotation"] = [annotation_map[c] for c in labels]
    metadata["PC1"] = pcs_all[:, 0]
    metadata["PC2"] = pcs_all[:, 1]
    metadata.to_csv(results_dir / "cell_metadata_and_clusters.csv", index=False)

    make_figures(qc_before, qc_after, pcs_all, labels, annotations, results_dir)
    marker_dotplot(normalized, symbols_qc, labels, annotations, results_dir)

    cluster_sizes = {
        str(int(cluster)): int((labels == cluster).sum())
        for cluster in np.unique(labels)
    }
    top_markers = {
        str(int(cluster)): markers[markers.cluster == cluster]["gene"].head(5).tolist()
        for cluster in np.unique(labels)
    }
    summary = {
        "dataset": {
            "name": "10x Genomics PBMC 3k, healthy donor, filtered gene-barcode matrix (hg19)",
            "source_url": DATA_URL,
            "archive_sha256": (
                hashlib.sha256(archive.read_bytes()).hexdigest()
                if archive.exists() else None
            ),
            "cells_before_filtering": int(counts.shape[0]),
            "gene_symbols_before_filtering": int(counts.shape[1]),
        },
        "filtering": {
            "cell_rule": "200 < n_genes < 2500 and percent_mt < 5",
            "gene_rule": "detected in at least 3 retained cells",
            "cells_after_filtering": int(counts_qc.shape[0]),
            "genes_after_filtering": int(counts_qc.shape[1]),
            "median_counts_per_cell_after": float(qc_after["n_counts"].median()),
            "median_genes_per_cell_after": float(qc_after["n_genes"].median()),
            "median_percent_mt_after": float(qc_after["percent_mt"].median()),
        },
        "analysis": {
            "normalisation": "CP10k + log1p",
            "highly_variable_genes": int(len(hvg_idx)),
            "pcs_computed": 50,
            "pcs_used_for_graph": 30,
            "variance_explained_pc1_pc30": float(explained[:30].sum()),
            "knn_k": 15,
            "graph": "shared-nearest-neighbour Jaccard graph",
            "clustering": "Multi-level Louvain modularity, resolution 1.5, seed 42",
            "clusters_found": int(len(np.unique(labels))),
            "cluster_sizes": cluster_sizes,
        },
        "putative_annotations": {
            str(int(row.cluster)): row.putative_annotation
            for row in annotations.itertuples()
        },
        "top_marker_genes": top_markers,
        "limitations": [
            "Single healthy donor and single library; no biological replication or batch modelling.",
            "Canonical-marker labels are putative cluster annotations, not reference-mapped or experimentally validated cell identities.",
            "Doublets and ambient RNA were not explicitly modelled.",
            "Marker p-values use a Welch-statistic normal approximation and are for ranking, not confirmatory inference.",
            "PCA is used for visualisation; distances in PC1-PC2 should not be interpreted as a UMAP embedding.",
        ],
    }
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()
    summary = analyse(args.data_dir, args.results_dir)
    print(json.dumps(summary, indent=2))
    print(f"\nResults written to {args.results_dir}")


if __name__ == "__main__":
    main()
