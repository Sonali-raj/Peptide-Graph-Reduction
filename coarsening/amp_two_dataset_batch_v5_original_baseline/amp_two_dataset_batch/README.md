# CAMP + YADAMP: four-method first batch

This bundle runs SCAL-VN, GW-KGC, NOPE, and GB-CGNN on **CAMP** and then
**YADAMP**. One detached process per physical GPU; each process coarsens the
training and validation graphs, trains a **common, lightweight 3-layer GINE**,
and tests the selected checkpoint on **original** test graphs. It writes one
`result.json`, `best.pt`, and `history.json` per method/dataset. A failed dataset
writes `error.txt`, then that worker tries the next dataset.

**Dataset protocol:** Reads the existing `sAMPpred-GAT/datasets` FASTA train,
validation, and independent-test files. This is *not* the fingerprint paper's
leave-one-dataset-out protocol and these scores must not be described as a
reproduction of its Table 3. The 406/648 published figures refer to test
sets, not the number of training peptides. Exact train/validation/test
sequence overlap across splits is removed before graph conversion: independent
test has priority, and exact train/validation overlap is removed from validation.
Every removal is counted and hashed in the manifest. Identical positive and negative
sequences within **train/validation** are excluded and counted in the manifest;
contradictory **test** labels abort rather than changing the test set. Non-standard
sequences and graph conversion failures are also documented in
`input/<dataset>/manifest.json`.

**Model:** This short first batch trains one identical GINE model on all
methods. It does **not** train frozen ProtT5+GINE or the earlier GCN+RWSE.
Training finishes at 100 epochs or after 15 epochs without validation AP gain.
Do not compare its scores directly to those other architectures. All four
methods receive the same OGB atom/bond encoding and the same classifier;
node/bond attributes are aggregated using each method's actual assignment.

## Workstation prerequisites

- Activate the existing `prott5-gine` environment, with `torch`, `torch_geometric`,
  `rdkit`, `ogb`, `scikit-learn`, `numpy`, `scipy`, `pygsp`, `pymetis`, and the
  dependencies of the original three coarsening repositories installed.
- The official SCAL and GW-KGC source trees must exist. Pass their paths with
  `--scal-root` and `--gw-root` if the defaults do not match your workstation.
- NOPE must contain `lrgb_integration/coarsen_lrgb_nope.py` **and** `model/merge.py`.
  Pass that source tree via `--nope-root`.
- The local FASTA files must be under
  `/home/sonali/coarsening_application/data/sAMPpred-GAT/datasets`, or pass
  `--data-root`.
- All four selected physical GPUs must be usable and have enough free memory.

## Single launch

Unzip `amp_two_dataset_batch_v5_original_baseline.zip` inside
`/home/sonali/my_conda_project/Application/Coarsening/molecular_benchmark`.
From that directory, run:

```bash
conda activate prott5-gine
nohup python -u amp_two_dataset_batch/run_amp_batch.py \
  --nope-root /home/sonali/my_conda_project/Application/Coarsening/repositories/NOPE-main \
  --gpu-map 0,1,2,3 \
  > amp_two_dataset_master.log 2>&1 &
```

The launcher checks split files, converts sequences, and loads all four method
implementations **before** starting GPU workers. If a repository path is wrong,
the master log explains it and no worker starts. To check later:

```bash
tail -n 25 amp_two_dataset_master.log
for m in scal_vn gw_kgc nope gb_cgnn; do
  echo "$m"
  tail -n 8 "runs/amp_two_dataset_methods/$m.log"
done
find runs/amp_two_dataset_methods -name result.json -o -name error.txt
```

Each method runs CAMP then YADAMP. Re-running the launcher skips a completed
`result.json`; cached training/validation coarsening is also reused. The
launcher does not guarantee completion in one hour: GW-KGC and SCAL can spend
significant time coarsening, and test-set size alone does not predict training
time. The job continues after you close the shell.

## Original-graph control (can run while methods are coarsening)

After the master has created `runs/amp_two_dataset_methods/input/CAMP` and
`input/YADAMP`, launch the matched 3-layer GINE on original train, validation,
and test graphs using one free GPU (here physical GPU 0):

```bash
nohup env CUDA_VISIBLE_DEVICES=0 python -u amp_two_dataset_batch/run_original_baseline.py \
  > runs/amp_two_dataset_methods/original.log 2>&1 < /dev/null &
```

Outputs appear in `runs/amp_two_dataset_methods/original/{CAMP,YADAMP}/result.json`.
The four existing method workers are unaffected; each still trains only after
its own train/validation coarsening completes. Re-running the control skips
completed results. Do not compare these baseline scores to previous ProtT5
experiments as though they used the same architecture.

## Implementation provenance

The `adapters/` copies are the previously supplied LRGB SCAL-VN, GW-KGC,
and GB-CGNN implementations. This runner calls only their per-graph coarsening
functions. NOPE is imported from your installed `NOPE-main` source. Their
original LRGB files remain untouched. Output JSON records the representation
used at each split, so results can be audited later.
