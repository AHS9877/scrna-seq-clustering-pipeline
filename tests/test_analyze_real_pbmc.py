import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from analyze_real_pbmc import (  # noqa: E402
    benjamini_hochberg,
    build_snn_graph,
    compute_qc,
    louvain_clustering,
    normalize_log1p,
    select_hvgs,
)


class TestRealPBMCAnalysis(unittest.TestCase):
    def test_qc_metrics_include_mitochondrial_fraction(self):
        counts = sparse.csr_matrix(
            np.array([[10.0, 0.0, 5.0], [0.0, 4.0, 1.0]])
        )
        qc = compute_qc(counts, np.array(["MT-ND1", "CD3D", "LYZ"]))
        self.assertEqual(qc.loc[0, "n_counts"], 15)
        self.assertEqual(qc.loc[0, "n_genes"], 2)
        self.assertAlmostEqual(qc.loc[0, "percent_mt"], 100 * 10 / 15)

    def test_normalisation_scales_before_log(self):
        counts = sparse.csr_matrix(np.array([[1.0, 3.0], [2.0, 2.0]]))
        normalized = normalize_log1p(counts, target_sum=100).toarray()
        expected = np.log1p(np.array([[25.0, 75.0], [50.0, 50.0]]))
        np.testing.assert_allclose(normalized, expected)

    def test_hvg_selection_excludes_mitochondrial_genes(self):
        rng = np.random.default_rng(0)
        X = sparse.csr_matrix(rng.poisson(1.0, size=(100, 30)).astype(float))
        symbols = np.array(["MT-ND1"] + [f"GENE{i}" for i in range(29)])
        selected, table = select_hvgs(X, symbols, n_top=10)
        self.assertEqual(len(selected), 10)
        self.assertNotIn("MT-ND1", table["gene"].tolist())

    def test_benjamini_hochberg_is_monotone_after_sorting(self):
        p = np.array([0.001, 0.02, 0.5, 0.9])
        adjusted = benjamini_hochberg(p)
        self.assertTrue(np.all(np.diff(adjusted) >= 0))
        self.assertTrue(np.all((adjusted >= p) & (adjusted <= 1)))

    def test_louvain_recovers_two_separated_groups(self):
        rng = np.random.default_rng(1)
        pcs = np.vstack(
            [rng.normal(0, 0.1, size=(30, 5)), rng.normal(10, 0.1, size=(30, 5))]
        )
        graph = build_snn_graph(pcs, k=5)
        labels = louvain_clustering(graph, resolution=0.8, seed=42)
        self.assertEqual(len(np.unique(labels)), 2)
        self.assertEqual(len(np.unique(labels[:30])), 1)
        self.assertEqual(len(np.unique(labels[30:])), 1)


if __name__ == "__main__":
    unittest.main()
