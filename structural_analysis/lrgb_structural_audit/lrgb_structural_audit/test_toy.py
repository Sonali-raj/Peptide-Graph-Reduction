#!/usr/bin/env python3
"""Independent invariant tests plus a miniature saved-experiment integration test."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import networkx as nx
import numpy as np

from metrics import DEFAULTS, graph_metrics, pair_metrics, validate_membership


def raw_graph(G, sid="Fold1/0"):
    edges = [(u, v) for u, v in G.edges() for u, v in ((u, v), (v, u))]
    x = np.zeros((len(G), 9), np.int64)
    x[:, 0] = np.arange(len(G)) % 2
    return dict(node_feats=x, edge_index=np.array(edges, np.int64).T.reshape(2, -1),
                edge_attr=np.zeros((len(edges), 3), np.int64), labels=np.zeros(10),
                sample_id=sid, sequence="AA", hash="toy-"+sid)


def reduced(fine, a, loops=False):
    a = np.array(a, np.int64)
    k = int(a.max())+1
    edges = sorted(set((int(a[u]), int(a[v])) for u, v in fine["edge_index"].T
                       if loops or a[u] != a[v]))
    return dict(node_feats=np.zeros((k, 9)),
                edge_index=np.array(edges, np.int64).T.reshape(2, -1),
                assignments=a, node_mass=np.bincount(a), labels=fine["labels"].copy(),
                hash=fine["hash"])


class MetricTests(unittest.TestCase):
    def test_identity_preservation(self):
        fine = raw_graph(nx.path_graph(4))
        coarse = reduced(fine, np.arange(4))
        fm, _, fa = graph_metrics(fine, DEFAULTS)
        cm, _, ca = graph_metrics(coarse, DEFAULTS)
        p = pair_metrics(fine, coarse, validate_membership(fine, coarse), fa, ca, DEFAULTS)
        self.assertEqual(fm["edges"], 3)
        self.assertEqual(fm["bridges"], 3)
        self.assertEqual(fm["articulation_points"], 2)
        self.assertEqual(fm["cycle_rank"], 0)
        self.assertAlmostEqual(fm["mean_reachable_path_length"], 5/3)
        for key in ("degree_TVD", "degree_Wasserstein", "normalized_laplacian_spectrum_Wasserstein", "projected_normalized_laplacian_relative_Frobenius", "rwse_lifted_MAE_step20", "mapped_hop_distance_MAE", "pagerank_mass_distributed_MAE"):
            self.assertAlmostEqual(p[key], 0., places=10, msg=key)
        self.assertIsNone(p["original_basis_cycles_fully_contracted_fraction"])

    def test_path_pairing_and_mass(self):
        fine = raw_graph(nx.path_graph(4))
        coarse = reduced(fine, [0, 0, 1, 1])
        _, _, f = graph_metrics(fine, DEFAULTS)
        cm, _, c = graph_metrics(coarse, DEFAULTS)
        p = pair_metrics(fine, coarse, validate_membership(fine, coarse), f, c, DEFAULTS)
        self.assertEqual(cm["nodes"], 2)
        self.assertEqual(p["node_retention"], .5)
        self.assertAlmostEqual(p["degree_TVD"], .5)
        self.assertEqual(p["missing_original_intercluster_edges"], 0)
        self.assertEqual(p["coarse_edges_without_original_support"], 0)
        self.assertEqual(p["disconnected_cluster_fraction"], 0)
        self.assertEqual(p["mapped_distance_pairs_sampled"], 6)
        self.assertAlmostEqual(p["original_edges_internal_fraction"], 2/3)

    def test_disconnected_clusters(self):
        fine = raw_graph(nx.path_graph(4))
        coarse = reduced(fine, [0, 1, 0, 1])
        _, _, f = graph_metrics(fine, DEFAULTS)
        _, _, c = graph_metrics(coarse, DEFAULTS)
        p = pair_metrics(fine, coarse, validate_membership(fine, coarse), f, c, DEFAULTS)
        self.assertEqual(p["disconnected_cluster_fraction"], 1.)

    def test_cycles_and_loops(self):
        fine = raw_graph(nx.cycle_graph(3))
        coarse = reduced(fine, [0, 0, 0], loops=True)
        fm, _, f = graph_metrics(fine, DEFAULTS)
        cm, _, c = graph_metrics(coarse, DEFAULTS)
        p = pair_metrics(fine, coarse, validate_membership(fine, coarse), f, c, DEFAULTS)
        self.assertEqual(fm["triangles"], 1)
        self.assertEqual(fm["cycle_rank"], 1)
        self.assertEqual(cm["edges"], 0)
        self.assertEqual(cm["distinct_self_loops"], 1)
        self.assertEqual(p["original_basis_cycles_fully_contracted_fraction"], 1.)
        self.assertAlmostEqual(cm["rwse_mean_step1"], 1.)
        self.assertAlmostEqual(fm["rwse_mean_step2"], .5)
        self.assertAlmostEqual(p["rwse_lifted_MAE_step1"], 1.)
        cfg = dict(DEFAULTS, extended=True)
        m, _, _ = graph_metrics(raw_graph(nx.complete_graph(4)), cfg)
        self.assertEqual(m["triangles"], 4)
        self.assertEqual(m["four_cycles"], 3)
        self.assertEqual(m["maximum_edge_truss"], 4)

    def test_disconnected_and_undefined(self):
        G = nx.Graph()
        G.add_nodes_from(range(5))
        G.add_edges_from([(0, 1), (2, 3)])
        m, _, _ = graph_metrics(raw_graph(G), DEFAULTS)
        self.assertEqual(m["connected_components"], 3)
        self.assertEqual(m["isolated_nodes"], 1)
        self.assertAlmostEqual(m["global_efficiency"], .2)
        self.assertIsNone(m["degree_assortativity"])
        cap = dict(DEFAULTS, spectral_max_nodes=2)
        m, _, _ = graph_metrics(raw_graph(G), cap)
        self.assertIsNone(m["normalized_laplacian_lambda2"])
        self.assertEqual(m["full_spectrum_computed"], 0)

    def test_invalid_membership(self):
        fine = raw_graph(nx.path_graph(4))
        coarse = reduced(fine, [0, 0, 1, 1])
        coarse["node_mass"] = [1, 3]
        with self.assertRaises(ValueError):
            validate_membership(fine, coarse)


class IntegrationTests(unittest.TestCase):
    def test_saved_pipeline_full_smoke_resume_and_digest(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch is required for the saved-cache integration test")
        with tempfile.TemporaryDirectory(prefix="lrgb-audit-toy-") as tmp:
            root = Path(tmp)
            project = root/"lrgb_coarse_best"
            main = project/"runs/coarse_best_seed42"
            ugc = project/"runs/ugc_r0p5_best_seed42"
            baseline = root/"original_baselines/runs/original_seed42"
            (baseline/"prepared").mkdir(parents=True)
            fine = [raw_graph(nx.path_graph(4), "Fold1/0"), raw_graph(nx.cycle_graph(4), "Fold1/1")]
            from audit import original_cache_digest
            raw = {"train": fine, "val": [], "test": []}
            original_digest = original_cache_digest(raw)
            torch.save(dict(raw=raw, digest=original_digest, audit={}), baseline/"prepared/LRGB.pt")
            main.mkdir(parents=True)
            ugc.mkdir(parents=True)
            (main/"experiment.json").write_text(json.dumps(dict(baseline=str(baseline))))
            mapping = {}
            from audit import METHODS
            for method in METHODS:
                folder = root/(method+"-saved-graphs")
                folder.mkdir()
                for i, g in enumerate(fine):
                    torch.save(reduced(g, [0, 0, 1, 1]), folder/f"Fold1_{i:06d}.pt")
                mapping[method] = str(folder)
                run = ugc if method == "UGC" else main
                prepared = run/method/"prepared"
                prepared.mkdir(parents=True)
                h = hashlib.sha256(("coarse-best-v1/"+original_digest+"/"+str(folder)).encode())
                for i in range(2):
                    h.update((folder/f"Fold1_{i:06d}.pt").read_bytes())
                torch.save(dict(raw={"train": fine}, digest=h.hexdigest(), audit=dict(train_node_retention_ratio=.5)), prepared/"LRGB.pt")
            (ugc/"ugc_r05_paths.json").write_text(json.dumps({"UGC": mapping["UGC"]}))
            bad = dict(mapping, UGC=str(root/"wrong-old-UGC-r01"))
            (main/"selected_paths.json").write_text(json.dumps(bad))
            cli = [sys.executable, str(Path(__file__).with_name("audit.py")), "--project", str(project)]

            def run(extra, success=True):
                r = subprocess.run(cli+extra, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                if success and r.returncode:
                    self.fail(r.stdout)
                if not success:
                    self.assertNotEqual(r.returncode, 0, r.stdout)
                return r.stdout

            run(["--preflight-only"])
            smoke = root/"smoke"
            run(["--out", str(smoke), "--limit", "1", "--workers", "1"])
            sm = json.loads((smoke/"manifest.json").read_text())
            self.assertEqual(sm["status"], "sample_complete")
            self.assertFalse(sm["source_verification"]["UGC"]["training_digest_verified"])
            full = root/"full"
            run(["--out", str(full), "--workers", "2", "--extended"])
            manifest = json.loads((full/"manifest.json").read_text())
            self.assertEqual(manifest["status"], "complete")
            self.assertTrue(all(s["training_digest_verified"] for s in manifest["source_verification"].values()))
            self.assertTrue((full/"comparison_table.csv").exists())
            self.assertTrue((full/"figures/degree_distribution.png").exists())
            import csv
            with (full/"summary_properties.csv").open() as f:
                rows = list(csv.DictReader(f))
            undefined = next(r for r in rows if r["method"] == "Original" and r["metric"] == "saved_out_strength_mean")
            self.assertEqual(undefined["valid_graphs"], "0")
            self.assertEqual(undefined["mean"], "")
            run(["--out", str(full), "--workers", "2", "--extended", "--resume"])
            # A changed source must not silently reuse an old audit record.
            path = Path(mapping["NOPE"])/"Fold1_000000.pt"
            changed = torch.load(path, weights_only=False)
            changed["node_feats"][0, 0] = 3.
            torch.save(changed, path)
            output = run(["--out", str(full), "--workers", "2", "--extended", "--resume"], success=False)
            self.assertIn("Graph changed since prior audit", output)


if __name__ == "__main__":
    unittest.main(verbosity=2)
