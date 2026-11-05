# LFRA

Ten antibody epitope predictors that share one network and differ in exactly one
place: the geometry module inside the antibody and antigen chain encoders. The
input projections, the encoder shell, the two cross-attention layers, the
prediction head, the loss, the optimizer, the splits and the evaluation are the
same code for all ten, so a difference in score is attributable to the geometry
mechanism and to nothing else.

```
baselines/     the ten methods, one shared shell, one config each
ablations/     the four coordinate-perturbation protocols
scripts/       run_local.sh
```

## Dataset

ASEP v1.2.0, antibody–antigen complexes with per-antigen-residue epitope labels.
Point `data_root` at a directory holding:

```
asepv1-AbDb-IDs.txt        the complex list
asepv1_interim_graphs/     precomputed per-complex graphs and PLM embeddings
structures/                <abdbid>.pdb
split_dict.pt              the train / validation / test assignment
```

Sequence features are protein-language-model embeddings only, from a fixed pair the
loader enforces and will not let a config contradict: **IgFold** for the antibody
chain and **ESM-2** for the antigen chain. Input widths are read off the embeddings
rather than configured. From each complex the loader selects the antibody CDR
residues and the antigen surface residues, together with their backbone N, CA and C
coordinates and an intra-chain edge index.

Two evaluation splits are used throughout, chosen by `dataset.split_method`:

| split | `split_method` | what it holds out |
| --- | --- | --- |
| `ratio` | `epitope_ratio` | complexes by ratio |
| `group` | `epitope_group` | complexes by group |

Storage is resolved by `baselines/runtime.py` in this order: environment variable,
then `machine.local.json` at the repository root, then a repository-relative
default. Copy `machine.local.json.example` to `machine.local.json` and edit it; that
file is not versioned, and only these three keys are accepted.

| key | environment variable | default |
| --- | --- | --- |
| `data_root` | `EPITOPE_DATA_ROOT` | `dataset/asepv1.2.0` |
| `cache_root` | `EPITOPE_CACHE_ROOT` | `.local/cache` |
| `runs_root` | `EPITOPE_RUNS_ROOT` | `.local/runs` |

## Our model: LFRA

**LFRA** — local-frame rotary attention. The rotary factor consumes the pair
displacement expressed in the *query residue's own* N–CA–C frame,

```
R_i^T (x_j - x_i)
```

where `R_i` is assembled from normalized backbone directions and a cross product.
Under any rigid motion `x ↦ Qx + t` the frame rotates with the molecule,
`R_i ↦ Q R_i`, so the quantity entering every attention logit is unchanged
identically — for every band and every displacement, with nothing learned and
nothing approximated. Rotation and translation invariance is a property of the
representation, not a behaviour training has to discover.

The frame is built per residue from its own three backbone atoms, so the lever arm
is short: the CA–N and CA–C bonds are about 1.46 and 1.52 Å. That is what makes the
invariance exact, and it is also what makes the encoding sensitive to perturbations
that jitter a residue's internal geometry rather than its position — see the two
noise protocols below.

At `d_model=256`, `n_heads=8` the head dimension is 32 and one band costs 3 axes × 2
phases, so the cap is 5 bands. LFRA sits exactly at it:

```
bands          5 of a maximum 5     rope_dim 30, rest_dim 2   (93.75% / 6.25%)
omega          0.015  0.040536  0.109545  0.296033  0.8   rad/A   (1.727 decades)
lambda         418.88  155.00  57.36  21.22  7.85   A
adjacent ratio 2.7024
```

2,562,561 parameters.

## The variants

`bash scripts/run_local.sh methods` lists them. Each is the same shell with a
different geometry module; the parameter counts show how much each mechanism costs.

| method | geometry module | params |
| --- | --- | --- |
| **LFRA** | local-frame 3D RoPE: the rotary factor consumes `R_i^T (x_j - x_i)` in the query's N–CA–C frame. Exactly invariant to rigid motion of the complex | 2,562,561 |
| SpaceFormer | the same rotary mechanism in the **global** frame: consumes `x_j - x_i`. Translation invariant, rotation sensitive. The single-factor contrast against LFRA — same shell, same ladder, same parameter count | 2,562,561 |
| RoFormer | standard sequential 1D RoPE over residue order. Receives the same coordinate tensors and ignores them: the control for "geometry versus token order" | 2,562,561 |
| DIstanceRBF | additive head bias from a 16-centre Gaussian RBF over Euclidean pair distance, 0–30 Å, trainable width. Invariant by construction; cannot express direction | 2,562,819 |
| LFGB | distance, local-frame displacement components and relative frame rotation concatenated into a pair MLP (28 → 32 → n_heads) added as an attention bias | 2,564,931 |
| IPA | Invariant Point Attention: 4 query and 4 value points per head in the local frame, with the head output projection widened to absorb them | 2,776,145 |
| GVP | Geometric Vector Perceptron layers over the dataset's own edge index, 16 RBF distance channels and 16 vector channels | 2,100,067 |
| Geformer | edge-equivariant attention with 64 RBF channels over a 5 Å radius graph recomputed from the coordinates | 3,122,177 |
| DeepInteract | GeoT encoder over a k=20 kNN graph rebuilt from full-chain N/CA/C/CB coordinates, 18 RBF channels, backbone torsions and a learned residue-position embedding | 7,176,609 |
| NoGeometry | no chain encoder at all. The projections feed the two cross-attention layers directly, so no coordinate reaches any computation. The negative control | 1,508,353 |

Three baselines are kept faithful to their published form rather than refactored
into the shared shell, because refactoring them would replace the method being
compared against:

- **GVP** — its encoder does not use the shared residual attention block, ignores
  `n_heads` and `dim_ff`, and supports batch size one only.
- **Geformer** — replaces the shared pre-norm softmax residual block with its own
  post-norm SiLU block without softmax, and recomputes a 5 Å radius graph instead of
  using the dataset's edge index.
- **DeepInteract** — reads the whole SEQRES chain rather than only the selected CDR
  and surface residues. Permitted, because those chains are part of the dataset; its
  ~590k-parameter position embedding and its single hardcoded GeoT layer are why it
  is 2.8× the size of the rotary family.

LFGB needs LAPACK at runtime for a frame decomposition and DeepInteract for an
orthogonal initialization. Standard pip wheels of PyTorch include it; some CPU-only
conda builds do not.

## Ablations

`bash scripts/run_local.sh protocols` lists the four. All of them are inference
only: each loads the trained checkpoints and the threshold each one deployed, and
perturbs the coordinates underneath.

| protocol | points | seeds | complexes | what it tests |
| --- | --- | --- | --- | --- |
| `whole_rigid` | 3 | 42 | 50 per split | translation, SO(3) and SE(3) applied to the whole complex. Exact invariance is the prediction |
| `independent_rigid` | 6 | 42, 43 | 50 each, drawn per seed | the antigen and the antibody moved independently, destroying the relative pose. Detects any model that reads across the interface |
| `coordinate_noise` | 6 | 42 | whole test split | isotropic Gaussian noise drawn independently per atom (N, CA, C) |
| `coordinate_noise_residue` | 6 | 42 | whole test split | one rigid jitter per residue, applied to N, CA and C together |

The noise ladder is σ ∈ {0.05, 0.1, 0.25, 0.5, 1.0, 2.0} Å.

The two noise protocols are not interchangeable, and it matters which one is quoted.
Per-atom noise is the literal reading of "add noise to the coordinates", but the
difference of two independent draws perturbs every bond vector by `N(0, 2σ²)` per
component, so it changes bond lengths and spins the N–CA–C frame that LFRA's rotary
factor is built on — at σ = 0.5 Å a 1.46 Å CA–N bond is displaced by about 1.8 Å and
the frame rotates by tens of degrees. Per-residue jitter translates a residue's three
backbone atoms together: bond lengths and frame orientation are preserved to float
round-off and only the residue position moves, which is how coordinate error actually
appears in an experimental structure. The first measures how much a method depends on
frame orientation; the second measures how robust it is to coordinate error.

A perturbation is a pure function of `(protocol, seed, complex)`, so every method sees
byte-identical perturbed coordinates, and the diagnostic rotations are Haar-uniform
over SO(3).

Each run writes a per-run report, a summary and final metrics below `runs_root`.

## Training

```bash
pip install -r requirements.txt
cp machine.local.json.example machine.local.json   # then edit the paths

bash scripts/run_local.sh train LFRA ratio 42
bash scripts/run_local.sh train LFRA group 42
bash scripts/run_local.sh train SpaceFormer ratio 42 --set hparams.max_epochs=50
```

`train <method> <split> <seed>` writes one directory below `runs_root` containing the
checkpoint, the resolved config, final metrics, test predictions and an artifact
manifest. Repeat with seeds 42–46 and both splits for a five-seed result.

The launcher applies the one override any method needs: `NoGeometry` rejects encoder
layers, so its layer count is set to zero. Every other method runs from its template
unmodified. Anything else goes through `--set`:

```bash
python -m baselines.run --method LFRA --split ratio --set seed=42 \
       --set hparams.geometry.n_rope_freqs=3
```

`--dry-run` prints the fully resolved config without touching the dataset or the GPU.
`--build-cache-only` builds the feature caches and stops; `--eval-only` reloads a
checkpoint and rewrites its metrics.

## Running an ablation

Train the references first, then:

```bash
bash scripts/run_local.sh protocols                     # what is available
bash scripts/run_local.sh perturb whole_rigid
bash scripts/run_local.sh perturb coordinate_noise_residue
bash scripts/run_local.sh perturb coordinate_noise --method LFRA SpaceFormer
bash scripts/run_local.sh perturb independent_rigid --split ratio --run-name '*_s4[2-6]'
```

A protocol scores one reference checkpoint per method, split and seed, so the
selection has to be exact. `--method`, `--split` and `--run-name` (shell globs) narrow
it; the per-method counts are printed before the job starts, and that printout is what
to check. Every checkpoint scored must have been trained by this tree: the driver
refuses a checkpoint whose recorded implementation fingerprint differs, rather than
silently loading weights into a different model.

## Antibody-specificity ablation

A separate experiment asks whether the model predicts the epitope of *this antibody's*
target or merely where any antibody tends to bind on the antigen surface. It removes
or replaces the antibody input and measures the effect, in two complementary parts,
each run on a single local GPU.

**Blind inference** (`ablations/blind_eval.py`) re-scores already-trained LFRA
checkpoints with the antibody intervened on at test time, in four variants: `zero`
and `mean` replace the antibody bundle with one fixed placeholder (the zero vector, or
the mean training-set antibody embedding); `mismatched` attaches a different complex's
real antibody, so the input is in distribution and only the pairing is wrong;
`dispersion` attaches several donor antibodies and reports how far the prediction
moves across them (a threshold-free measure of antibody conditioning). A clean forward
is run alongside and is the reference every variant is compared against.

**Blind-trained reference** (`ablations/blind_train.py`) retrains LFRA from scratch
with the antibody removed, so the epitope is predicted from the antigen alone. It is
the capacity-matched control: same architecture, hyperparameters, splits and seeds,
minus the antibody.

Both parts need the dataset set up as described in [Dataset](#dataset), and assume you
have already trained the full LFRA reference (`train LFRA ...`).

```bash
# 1. Retrain the antigen-only reference, one run per split and seed:
bash scripts/run_local.sh blind-train ratio 42
bash scripts/run_local.sh blind-train group 42
#    ... repeat for seeds 43-46 (runs are written below the runs root)

# 2. Blind inference on your trained LFRA checkpoints (every split/seed found there):
bash scripts/run_local.sh blind-eval \
    --checkpoints-root /path/to/trained_lfra_checkpoints \
    --output /path/to/blind_inference_results.json

# 3. Assemble the LaTeX result table:
bash scripts/run_local.sh table \
    --full-root /path/to/trained_lfra_checkpoints \
    --blind-train-root /path/to/blind_train_runs \
    --blind-inference /path/to/blind_inference_results.json
```

`--checkpoints-root` / `--full-root` is a directory holding one completed LFRA run per
subdirectory (each with `best_model.pt`, `config.resolved.json` and
`final_metrics.json`); `--blind-train-root` is the runs root that `blind-train` wrote
to. `blind-eval` discovers runs from their `final_metrics.json`, so the run-name
pattern does not matter. `table` prints the LaTeX table — full LFRA, the retrained
antigen-only model, and the four inference-time variants — followed by the
threshold-free dispersion spread.

## Licensing

GPL-3.0; see `LICENSE`. `baselines/DeepInteract/layers.py` is adapted from
DeepInteract, which is GPL-3.0, and its terms are kept at
`baselines/DeepInteract/LICENSE`. The remaining directories carry MIT notices,
retained as required — `baselines/LICENSE` and the per-method `LICENSE` files
(`Geformer` is © Microsoft Corporation, the others © better-fcl).
