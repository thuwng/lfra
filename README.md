# LFRA: Local-Frame Rotary Attention

LFRA predicts antibody-specific epitopes on antigen surfaces using protein language
model features and residue geometry. It takes AsEP's precomputed AntiBERTy features
(via IgFold) for heavy- and light-chain CDRs, ESM-2 features for antigen surface
residues, and their backbone N/CA/C coordinates.

## Model

LFRA expresses each pair displacement in the query residue's local backbone frame:

```text
u_ij = R_i^T (x_j - x_i)
```

These local coordinates determine the rotary phases in self-attention. For valid
backbone frames, the representation is invariant to SE(3) rotations and translations
by construction.

Separate antibody and antigen encoders feed two cross-attention layers and a
per-residue epitope classifier. Cross-attention uses antigen queries and antibody
keys/values, without explicit cross-partner geometry. The default model has one
encoder layer per partner, hidden width 256, eight heads, and five fixed frequencies
per axis spanning 0.015–0.8 rad/Å (30 rotary and two non-rotary channels per head).
See [the model](baselines/LFRA/model.py) and [configuration](baselines/configs/LFRA.yaml).

## Setup and training

Run commands from the repository root with a CUDA GPU. Prepare AsEP v1.2.0 with
`asepv1-AbDb-IDs.txt`, `asepv1_interim_graphs/`, `structures/`, and `split_dict.pt`
under the data root.

```bash
pip install -r requirements.txt
cp machine.local.json.example machine.local.json
# Edit data_root, cache_root and runs_root in machine.local.json.

bash scripts/run_local.sh train LFRA ratio 42
bash scripts/run_local.sh train LFRA group 42
```

The [example configuration](machine.local.json.example) defines the three storage
paths; relative paths are resolved from the repository root. Environment variables
`EPITOPE_DATA_ROOT`, `EPITOPE_CACHE_ROOT` and `EPITOPE_RUNS_ROOT` override the file.

`ratio` and `group` select the official `epitope_ratio` and `epitope_group` splits.
Repeat with seeds 43–46 for five training runs per split. Each run saves its
checkpoint, resolved configuration, metrics and test predictions under `runs_root`.

PLM features stay fixed. Training uses weighted BCE + 0.1 soft Dice and AdamW.
Validation average precision selects the checkpoint; validation MCC selects the
classification threshold, which is fixed for testing. Metrics pool antigen
surface residues across the evaluation set.

## Geometry-method comparisons

Compare LFRA with the following encoders using the shared prediction head and
training/evaluation pipeline:

| Method | Encoding or control |
| --- | --- |
| SpaceFormer | Global-frame 3D rotary attention; the direct frame-choice comparison |
| RoFormer | Sequential 1D rotary attention |
| DistanceRBF | Distance-RBF attention bias |
| LFGB | Distance, local direction and relative-frame attention bias |
| IPA | Invariant Point Attention |
| GVP | Geometric Vector Perceptron |
| Geformer | Equivariant attention on a radius graph |
| DeepInteract | GeoT with full-chain structural context |
| NoGeometry | Input projections feed cross-attention directly; no chain encoders |

GVP, Geformer and DeepInteract retain their own encoder structures. Encoder
capacity and structural inputs therefore vary across comparisons.

```bash
bash scripts/run_local.sh train SpaceFormer ratio 42
```

Replace the method, split and seed as needed; settings are in
[`baselines/configs/`](baselines/configs/).

## Rigid transformations

These inference experiments reuse trained checkpoints and validation-selected
thresholds. Translation, SO(3) rotation and SE(3) transformation are applied either
to the whole complex or independently to each partner.

| Protocol | Test subset per split | Transformation seeds |
| --- | --- | --- |
| `whole_rigid` | 50 complexes, sampled with seed 42 | 42 |
| `independent_rigid` | 50 complexes per sampling seed | 42, 43 |

```bash
bash scripts/run_local.sh perturb whole_rigid --method LFRA SpaceFormer
bash scripts/run_local.sh perturb independent_rigid --method LFRA SpaceFormer
```

Train the selected methods first. Subsets and transformations are shared across
methods and training seeds. Use `--split ratio` or `--split group` to narrow the
evaluation. For a custom `runs_root`, also export `EPITOPE_RUNS_ROOT` to the same
absolute path before running perturbations; the directory must be named `runs`.

## Residue-level noise

Each selected residue receives one Gaussian displacement applied jointly to its
N, CA and C atoms, preserving within-residue backbone geometry and local-frame
orientation while changing inter-residue geometry. Evaluate the whole test split
at σ ∈ {0.05, 0.1, 0.25, 0.5, 1.0, 2.0} Å with perturbation seed 42.

```bash
bash scripts/run_local.sh perturb coordinate_noise_residue --method LFRA SpaceFormer
```

## Antibody conditioning

Test whether predictions depend on antibody identity through two experiments:

- **Inference interventions:** replace the antibody with a fixed zero/mean input,
  swap in another complex's antibody, or measure prediction variation across donors.
- **Antigen-only retraining:** train LFRA with a fixed antibody placeholder while
  retaining its architecture and training settings.

```bash
bash scripts/run_local.sh blind-train ratio 42
bash scripts/run_local.sh blind-train group 42
bash scripts/run_local.sh blind-eval \
    --checkpoints-root /path/to/full_lfra_runs --output blind_inference.json
bash scripts/run_local.sh table \
    --full-root /path/to/full_lfra_runs --blind-train-root /path/to/blind_train_runs \
    --blind-inference blind_inference.json
```

Repeat retraining with seeds 43–46. The full-reference directory must contain only
completed full LFRA runs, one subdirectory per split/seed, each with
`best_model.pt`, `config.resolved.json` and `final_metrics.json`.

## License

[GPL-3.0](LICENSE). Adapted components retain their license notices, including
[DeepInteract](baselines/DeepInteract/LICENSE).
