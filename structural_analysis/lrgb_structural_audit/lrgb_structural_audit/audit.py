#!/usr/bin/env python3
"""Audit the saved LRGB training graphs used by the Table 1 experiment."""
from __future__ import annotations

# Avoid multiplying BLAS threads by the worker count. No CUDA is used.
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import deque
import hashlib
import io
import json
import multiprocessing
import platform
from pathlib import Path
import sys
import time

import numpy as np
from metrics import VERSION, DEFAULTS, array, graph_metrics, pair_metrics, validate_membership

METHODS = ("UGC", "SCAL", "NOPE", "GW-KGC", "GB-CGNN")


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False))
    temporary.replace(path)


def load_pt(path_or_bytes):
    import torch
    torch.set_num_threads(1)
    source = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, bytes) else path_or_bytes
    return torch.load(source, map_location="cpu", weights_only=False)


def fingerprint_graph(raw):
    h = hashlib.sha256()
    for name in ("node_feats", "edge_index", "edge_attr", "labels"):
        if raw.get(name) is not None:
            v = np.ascontiguousarray(array(raw[name]))
            h.update((name + str(v.shape) + str(v.dtype)).encode())
            h.update(v.tobytes())
    h.update(str(raw.get("sample_id", "")).encode())
    h.update(str(raw.get("sequence", "")).encode())
    return h.hexdigest()


def original_cache_digest(raw):
    """Reproduce original_baselines' recorded input digest, including split order."""
    h = hashlib.sha256(b"original-baselines-v1")
    for split, graphs in raw.items():
        for g in graphs:
            h.update(f"{split}/{g['sample_id']}/{g['sequence']}".encode())
            for key in ("node_feats", "edge_index", "edge_attr", "labels"):
                v = array(g[key])
                h.update(str((v.shape, str(v.dtype))).encode())
                h.update(v.tobytes())
    return h.hexdigest()


def record_path(out, method, sample_id):
    fold, index = sample_id.split("/")
    if fold != "Fold1" or not index.isdigit():
        raise ValueError(f"Unexpected original training sample ID: {sample_id}")
    return out / "records" / method / f"{fold}_{int(index):06d}.json"


def resolve(args):
    project = args.project.expanduser().resolve()
    main = (args.coarse_run or project / "runs/coarse_best_seed42").expanduser().resolve()
    ugc = (args.ugc_run or project / "runs/ugc_r0p5_best_seed42").expanduser().resolve()
    plan_path = main / "experiment.json"
    if not plan_path.is_file():
        raise FileNotFoundError(f"Required recorded experiment missing: {plan_path}")
    plan = json.loads(plan_path.read_text())
    baseline = Path(args.baseline or plan["baseline"]).expanduser().resolve()
    original = baseline / "prepared/LRGB.pt"
    mapping_path = main / "selected_paths.json"
    mapping = json.loads(mapping_path.read_text())
    ugc_path = ugc / "ugc_r05_paths.json"
    if "UGC" in args.methods:
        # Never substitute the old UGC selection from coarse_best_seed42.
        mapping["UGC"] = json.loads(ugc_path.read_text())["UGC"]
    settings = {}
    for method in args.methods:
        directory = Path(mapping[method]).expanduser().resolve()
        run = ugc if method == "UGC" else main
        prepared = run / method / "prepared"
        stamp = json.loads((prepared / "ready.json").read_text()) if (prepared / "ready.json").exists() else {}
        if stamp.get("coarse_path") and Path(stamp["coarse_path"]).resolve() != directory:
            raise ValueError(f"Recorded graph directory differs from prepared cache: {method}")
        # Loading one cache at a time avoids holding all five copies of raw data.
        cache_path = prepared / "LRGB.pt"
        cached = load_pt(cache_path)
        expected_digest = cached["digest"]
        audit = cached["audit"]
        ids = [g["sample_id"] for g in cached["raw"]["train"]]
        del cached
        settings[method] = dict(directory=str(directory), run=str(run),
                                prepared_cache=str(cache_path), expected_digest=expected_digest,
                                cached_train_ids=ids,
                                expected_retention=audit.get("train_node_retention_ratio"))
    return original, plan_path, settings


def process_graph(task):
    fine, sample_id, original_hash, blobs, cfg, need_original = task
    fm, fp, fa = graph_metrics(fine, cfg)
    records = []
    if need_original:
        records.append(dict(sample_id=sample_id, method="Original", source_hash=original_hash,
                            original_hash=original_hash, metrics=fm, profiles=fp, pair={}))
    for method, blob, digest in blobs:
        coarse = load_pt(blob)
        a = validate_membership(fine, coarse)
        cm, cp, ca = graph_metrics(coarse, cfg)
        paired = pair_metrics(fine, coarse, a, fa, ca, cfg)
        records.append(dict(sample_id=sample_id, method=method, source_hash=digest,
                            original_hash=original_hash, metrics=cm, profiles=cp, pair=paired))
    return records


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=Path("/home/sonali/my_conda_project/Application/Coarsening/lrgb_coarse_best"))
    p.add_argument("--coarse-run", type=Path)
    p.add_argument("--ugc-run", type=Path)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--out", type=Path, default=Path("runs/lrgb_structural_audit"))
    p.add_argument("--limit", type=int, help="Deterministic prefix of the recorded training IDs, for smoke tests")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--preflight-only", action="store_true")
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--extended", action="store_true", help="Also compute Louvain community diagnostics")
    p.add_argument("--exact-paths", action="store_true", help="Use all BFS sources instead of at most --path-sources")
    p.add_argument("--path-sources", type=int, default=64)
    p.add_argument("--betweenness-samples", type=int, default=32)
    p.add_argument("--spectral-max-nodes", type=int, default=512, help="Larger graphs get explicit missing spectral/RWSE values")
    p.add_argument("--distance-pairs", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if len(a.methods) != len(set(a.methods)):
        p.error("Duplicate methods")
    if min(a.workers, a.path_sources, a.betweenness_samples, a.spectral_max_nodes, a.distance_pairs) < 1:
        p.error("Worker counts and computation limits must be positive")
    if a.limit is not None and a.limit < 1:
        p.error("--limit must be positive")
    return a


def main():
    a = parse()
    out = a.out.expanduser().resolve()
    if a.summarize_only:
        from report import summarize
        summarize(out)
        return
    cfg = dict(DEFAULTS)
    for key in ("seed", "path_sources", "exact_paths", "betweenness_samples", "spectral_max_nodes", "distance_pairs", "extended"):
        cfg[key] = getattr(a, key)
    original_path, experiment_path, settings = resolve(a)
    saved = load_pt(original_path)
    if original_cache_digest(saved["raw"]) != saved["digest"]:
        raise ValueError("Original cache content does not match its recorded digest, or is a smoke/unsupported-version cache. Use the full cache from the recorded original_baselines run.")
    train = saved["raw"]["train"]
    all_ids = [g["sample_id"] for g in train]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Duplicate original training sample IDs")
    for method, setting in settings.items():
        if setting["cached_train_ids"] != all_ids:
            raise ValueError(f"Prepared original/coarse training ID order mismatch: {method}")
        for sid in all_ids:
            fold, index = sid.split("/")
            path = Path(setting["directory"]) / f"{fold}_{int(index):06d}.pt"
            if not path.is_file():
                raise FileNotFoundError(path)
    chosen = train[:a.limit] if a.limit is not None else train
    full = len(chosen) == len(train)
    import networkx, scipy, torch
    versions = dict(python=platform.python_version(), numpy=np.__version__,
                    scipy=scipy.__version__, networkx=networkx.__version__, torch=torch.__version__)
    clean_settings = {m: {k: v for k, v in v.items() if k != "cached_train_ids"} for m, v in settings.items()}
    signature = dict(version=VERSION, dependencies=versions, cfg=cfg, original=str(original_path),
                     original_digest=saved["digest"], methods=clean_settings,
                     selected_sample_ids=[g["sample_id"] for g in chosen])
    print(f"Original cache: {original_path}", flush=True)
    print(f"Training graphs: {len(chosen)}/{len(train)}; validation/test excluded", flush=True)
    for method, setting in settings.items():
        print(f"{method}: {setting['directory']} (recorded retention={setting['expected_retention']})", flush=True)
        for fine in chosen[:min(3, len(chosen))]:
            sid = fine["sample_id"]
            fold, index = sid.split("/")
            coarse = load_pt(Path(setting["directory"])/f"{fold}_{int(index):06d}.pt")
            validate_membership(fine, coarse)
    if a.preflight_only:
        print("PREFLIGHT OK: recorded paths, complete file coverage, matching training IDs and sample schemas. Full byte-digest verification occurs during the full audit.", flush=True)
        return
    existing = out / "manifest.json"
    if existing.exists():
        previous = json.loads(existing.read_text())
        if not a.resume:
            raise ValueError("Output exists. Use --resume for the same inputs/settings, or choose another --out.")
        if previous["signature"] != signature:
            raise ValueError("Audit inputs/settings differ from the existing output; choose another --out")
    elif out.exists() and any(out.iterdir()):
        raise ValueError("Nonempty output without an audit manifest")
    out.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (out/"audit.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("An audit already owns this output directory")
    manifest = dict(signature=signature, status="running", full_training_set=full,
                    training_graphs=len(chosen), original_training_graphs=len(train),
                    experiment=str(experiment_path), workers=a.workers,
                    topology_view="simple undirected, unweighted, loops excluded; stored-edge bookkeeping and RWSE retain the saved edge representation")
    atomic_json(existing, manifest)
    digests = {m: hashlib.sha256(("coarse-best-v1/"+saved["digest"]+"/"+s["directory"]).encode()) for m, s in settings.items()}
    done = 0
    started = time.monotonic()

    def read_task(fine):
        sid = fine["sample_id"]
        oh = fingerprint_graph(fine)
        source = record_path(out, "Original", sid)
        need_original = not source.exists()
        if source.exists() and json.loads(source.read_text())["source_hash"] != oh:
            raise ValueError(f"Original graph changed since prior audit: {sid}")
        blobs = []
        fold, index = sid.split("/")
        for method, setting in settings.items():
            path = Path(setting["directory"])/f"{fold}_{int(index):06d}.pt"
            blob = path.read_bytes()
            digests[method].update(blob)
            bh = hashlib.sha256(blob).hexdigest()
            record = record_path(out, method, sid)
            if record.exists():
                prior = json.loads(record.read_text())
                if prior["source_hash"] != bh or prior["original_hash"] != oh:
                    raise ValueError(f"Graph changed since prior audit: {method}/{sid}")
            else:
                blobs.append((method, blob, bh))
        if not need_original and not blobs:
            return None
        return fine, sid, oh, blobs, cfg, need_original

    def accept(records):
        for record in records:
            atomic_json(record_path(out, record["method"], record["sample_id"]), record)

    def progress():
        if done % 20 == 0 or done == len(chosen):
            print(f"AUDITED {done}/{len(chosen)} graph IDs across Original + {len(settings)} methods; {(time.monotonic()-started)/60:.1f} min", flush=True)

    try:
        if a.workers == 1:
            for fine in chosen:
                task = read_task(fine)
                if task is not None:
                    accept(process_graph(task))
                done += 1
                progress()
        else:
            # At most 2*workers graph IDs are queued, rather than all 10k graphs.
            with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context("spawn")) as executor:
                pending = deque()
                for fine in chosen:
                    task = read_task(fine)
                    if task is None:
                        done += 1
                        progress()
                        continue
                    pending.append(executor.submit(process_graph, task))
                    if len(pending) >= 2*a.workers:
                        accept(pending.popleft().result())
                        done += 1
                        progress()
                while pending:
                    accept(pending.popleft().result())
                    done += 1
                    progress()
        verified = {}
        for method, digest in digests.items():
            actual = digest.hexdigest()
            if full and actual != settings[method]["expected_digest"]:
                raise ValueError(f"{method}: saved source-file digest differs from the training cache. Sources may have changed since training; do not attribute this audit to Table 1.")
            verified[method] = dict(actual_digest=actual, training_digest_verified=full)
        manifest.update(status="complete" if full else "sample_complete", source_verification=verified,
                        audit_minutes=(time.monotonic()-started)/60)
        atomic_json(existing, manifest)
    except Exception as exc:
        manifest.update(status="failed", error=str(exc))
        atomic_json(existing, manifest)
        raise
    from report import summarize
    summarize(out)
    print("FULL AUDIT COMPLETE" if full else "SMOKE AUDIT COMPLETE (subset only)", flush=True)


if __name__ == "__main__":
    main()
