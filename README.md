# scRNA-seq Clustering Pipeline

![CI](https://github.com/AHS9877/scrna-seq-clustering-pipeline/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A transparent single-cell RNA-seq workflow implemented with NumPy, pandas,
SciPy and Matplotlib. The flagship analysis uses the **real public 10x
Genomics PBMC 3k dataset**; a synthetic dataset is retained only as a
controlled sanity check.

## Real-data analysis: 10x PBMC 3k

Dataset: peripheral blood mononuclear cells from one healthy donor, 10x
Genomics filtered gene–barcode matrix (hg19), downloaded from
<https://cf.10xgenomics.com/samples/cell/pbmc3k/pbmc3k_filtered_gene_bc_matrices.tar.gz>.
The archive SHA-256 recorded for the run below is
`847d6ebd9a1ec9a768f2be7e40ca42cbfe75ebeb6d76a4c24167041699dc28b5`.
Downloaded data are cached under `data/pbmc3k/` and are not redistributed.

### Workflow

1. Aggregate duplicate gene symbols and compute QC: UMI counts/cell,
   genes/cell and mitochondrial percentage.
2. Retain cells with `200 < n_genes < 2500` and `percent_mt < 5`; retain genes
   detected in at least three cells.
3. Normalise to 10,000 counts per cell and apply `log1p`.
4. Select 2,000 highly variable genes by mean-binned dispersion z-score,
   excluding mitochondrial genes from HVG selection.
5. Scale/clip HVG expression and compute 50 PCs; use PC1–PC30 for a
   15-nearest-neighbour graph, convert it to a shared-nearest-neighbour
   Jaccard graph, and cluster with Louvain local-moving modularity
   (resolution 1.5, seed 42).
6. Detect cluster markers versus all other cells and assign **putative**
   labels from transparent canonical-marker scores.

The two-dimensional plots are **PCA**, not UMAP.

### Results

| Quantity | Result |
|---|---:|
| Cells before filtering | 2,700 |
| Gene symbols before filtering | 32,643 |
| Cells after filtering | 2,638 |
| Genes after filtering | 13,652 |
| Median UMI counts/cell after filtering | 2,214 |
| Median genes/cell after filtering | 820 |
| Median mitochondrial counts after filtering | 2.01% |
| Highly variable genes | 2,000 |
| Variance explained by PC1–PC30 | 12.84% |
| Clusters found | 10 |

Putative annotations recover the expected major PBMC compartments:

| Cluster | Cells | Putative annotation | Representative markers |
|---:|---:|---|---|
| 0 | 537 | CD4 T cells | CD3D, LTB, IL7R |
| 1 | 346 | B cells | CD79A, CD79B, HLA-DRA |
| 2 | 171 | CD8 T cells | CD8B, CD8A, CD3D |
| 3 | 288 | CD8 T cells | CCL5, NKG7, CST7, GZMA |
| 4 | 15 | Platelets | PPBP, PF4, GNG11 |
| 5 | 440 | CD14+ monocytes | S100A9, LYZ, S100A8 |
| 6 | 455 | CD4 T cells | IL32, LTB, CD3D, IL7R |
| 7 | 156 | NK cells | GNLY, NKG7, GZMB |
| 8 | 199 | FCGR3A+ monocytes | FCGR3A, LST1, AIF1 |
| 9 | 31 | Dendritic cells | FCER1A, CST3, HLA-DPA1 |

![PBMC 3k QC](results/real_pbmc3k/pbmc3k_qc.png)

![PBMC 3k PCA clusters and putative annotation](results/real_pbmc3k/pbmc3k_pca_clusters.png)

![Canonical marker dot plot](results/real_pbmc3k/pbmc3k_canonical_marker_dotplot.png)

Machine-readable outputs:

- [`results/real_pbmc3k/summary.json`](results/real_pbmc3k/summary.json)
- [`results/real_pbmc3k/cell_metadata_and_clusters.csv`](results/real_pbmc3k/cell_metadata_and_clusters.csv)
- [`results/real_pbmc3k/marker_genes_per_cluster.csv`](results/real_pbmc3k/marker_genes_per_cluster.csv)
- [`results/real_pbmc3k/cluster_annotation_scores.csv`](results/real_pbmc3k/cluster_annotation_scores.csv)
- [`results/real_pbmc3k/highly_variable_genes.csv`](results/real_pbmc3k/highly_variable_genes.csv)
- [`results/real_pbmc3k/qc_metrics_before_filtering.csv`](results/real_pbmc3k/qc_metrics_before_filtering.csv)

### Limitations

- One healthy donor and one library: no biological replication, condition
  comparison or batch modelling.
- Canonical-marker labels are putative cluster annotations, not
  reference-mapped or experimentally validated identities. Closely related
  T-cell states remain uncertain.
- Doublets and ambient RNA were not explicitly modelled.
- Marker p-values use a Welch-statistic normal approximation with
  Benjamini–Hochberg correction and are intended for ranking.
- PCA is a linear visualisation; PC1–PC2 distances should not be interpreted
  as UMAP distances.

## Synthetic sanity check

`src/simulate_data.py` and `src/pipeline.py` retain the original controlled
simulation with five ground-truth populations. Perfect recovery there
validates implementation behaviour on separable synthetic data; it is **not**
presented as real-data performance. The PBMC analysis above is the real-data
demonstration.

## Usage

```bash
pip install -r requirements.txt

# Real 10x PBMC 3k analysis (downloads and caches the public archive)
python src/analyze_real_pbmc.py

# Unit tests
python -m unittest discover -s tests -v

# Synthetic sanity check
python src/simulate_data.py
python src/pipeline.py
```

## Repository structure

```text
├── src/
│   ├── analyze_real_pbmc.py  # Real 10x PBMC 3k workflow
│   ├── simulate_data.py      # Synthetic data generator
│   └── pipeline.py           # Synthetic-data pipeline
├── tests/
│   └── test_analyze_real_pbmc.py
├── results/
│   └── real_pbmc3k/          # Real-data figures, tables and summary
├── CITATION.cff
└── requirements.txt
```

## Author

**Amirhossein Soltani** — computational biologist / bioinformatician.  
MSc Bioinformatics, University of Leicester. Research interests: genomics,
single-cell analysis, structural bioinformatics and machine learning.
