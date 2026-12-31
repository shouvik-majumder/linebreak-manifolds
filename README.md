# Line-break counting manifolds

A reproduction, on two open-weight language models and one 24 GB GPU, of the line-break analysis of

> W. Gurnee, E. Ameisen, I. Kauvar, J. Tarng, A. Pearce, C. Olah, and J. Batson, *When Models
> Manipulate Manifolds: The Geometry of a Counting Task*, Transformer Circuits Thread, 2025
> ([arXiv:2601.04480](https://arxiv.org/abs/2601.04480),
> [transformer-circuits.pub/2025/linebreaks](https://transformer-circuits.pub/2025/linebreaks/index.html)).

The original analysis used Claude 3.5 Haiku, whose weights are not public. The reference for open
models is the replication

> V. Sinii and N. Balagansky, *Chasing the Counting Manifold in Open LLMs*, Hugging Face Space
> t-tech/manifolds, 19 February 2026. Code:
> [corl-team/counting_manifolds](https://github.com/corl-team/counting_manifolds) (Apache-2.0).

The code in this repository is a reimplementation written from the paper and from a reading of
the replication code. The definition of the character count and the lookup of the newline tokens
follow two functions of the replication, and the docstrings that use them name them. The PCA,
null-distribution, and rotation utilities are adapted from
[circular-features](https://github.com/shouvik-majumder/circular-features) (MIT), and each
adapted function names its source. This repository is not affiliated with the authors of the
paper or of the replication.

## Overview

Gurnee et al. study text that is wrapped at a fixed line width k, so that every line ends at the
last word boundary at or before k characters. A model that continues such text has to predict a
newline when the next word does not fit on the line. The prediction requires the character count
i, which is the number of characters since the last newline, and the line width k. A break point
is a token whose next token in the wrapped text is the newline. The count means μ_i are the mean
residual-stream activations of the tokens with count i at one layer.

The paper reports three findings on Claude 3.5 Haiku.

1. The count is represented on a curved manifold of low dimension. The count means μ_1 … μ_150
   lie in a subspace of about 6 dimensions, and the cosine similarity between two count means
   oscillates with the distance between the counts (ringing).
2. The model uses this subspace. Ablating the subspace raises the loss at break points, and
   moving an activation from the mean of its own count to the mean of another count changes the
   predicted probability of a newline.
3. Attention heads compare the count with the line width. The query-key map of such a boundary
   head aligns the count manifold at the current token with the width manifold at earlier
   newline tokens, so that the head attends to the newline when the count approaches the width.

Sinii and Balagansky repeat the linear probe and the PCA on open models at one line width
(k = 150). Their replication contains no test of the attention heads and no intervention on the
activations.

This repository tests the three findings on Qwen2.5-1.5B and Qwen3-1.7B-Base at 14 line widths.
The probes are scored on held-out documents, the shape statistics are compared with null
distributions, and every intervention is compared with a random control of the same size.

## Claims tested

A claim that meets some of its criteria is reported as partly reproduced, with the failing
measurement named. The terms and the reason for each criterion are in
[docs/reference.md](docs/reference.md).

| # | Claim | Paper value | Reproduced if |
|---|---|---|---|
| C1 | At an early-to-middle layer, the count means form a curved low-dimensional manifold with ringing, and the manifold keeps its shape across line widths | probe R² 0.985 after layer 1 (§2) · top 6 PCs 95% of the variance (§2.2) · ringing (Fig. 10) | held-out ridge R² ≥ 0.90 at the best layer · top 6 PCs ≥ 90% · the offset profile of the cosine matrix has a minimum below 0 and below the 2.5th percentile of a covariance-matched Gaussian null, and a rise after the minimum of at least 0.1 and above the 97.5th percentile of a smooth monotone null (200 draws each) · median of the first 6 principal angles between the count subspaces at k = 40, 80, and 120 below 30° |
| C2 | Ablating the count subspace raises the loss only at break points, and mean patching a count into the rank-6 count subspace moves P("\n") in the direction that the patched count predicts | figures only (Figs. 7, 8) | ΔNLL at break points above the 95th percentile of 50 random 6-dimensional subspaces, with ΔNLL at other tokens inside the range of the random subspaces · Spearman ρ between the patched shift and P("\n") ≥ 0.8 averaged over prompts, with shifts to lower counts lowering and shifts to higher counts raising P("\n") on ≥ 70% of prompts |
| C3 | A small set of attention heads compares the count at the current token with the width carried by previous newline tokens | residual-stream maximum cosine ≈ 0.25, after the QK map ≈ 1 (Figs. 14, 15) | for at least one head, on the rows 20 ≤ i < 150 of the QK cosine matrix with rotary rotation: the row argmax lies at k > i on ≥ 70% of rows, the Spearman correlation between count and argmax width is ≥ 0.8, and the maximum QK cosine is at least twice the residual-stream maximum · mean-ablating the candidate heads lowers P("\n") at break points by more than the 95th percentile of ablating the same number of random heads of the same layer |

## Results

Each model was run once with the default arguments of every stage, on one data seed and on the
same documents: 2,000 FineWeb documents (1,000 for fitting and 1,000 for evaluation) at 14 line
widths, and 200 further documents for the behaviour measurements. The best layer is the layer
with the highest held-out R² of the count probe, layer 6 of Qwen2.5-1.5B and layer 4 of
Qwen3-1.7B-Base. Depending on the line width, the newline is the top-1 prediction at 69.1% to
84.6% of the break points for Qwen2.5-1.5B, and at 71.9% to 87.2% for Qwen3-1.7B-Base.

| Claim | Criterion | Reference value | Qwen2.5-1.5B, layer 6 | Qwen3-1.7B-Base, layer 4 |
|---|---|---|---|---|
| C1 | Held-out ridge R² of the count probe ≥ 0.90 | 0.985 (paper, layer 1) · 0.852 in sample (replication, Qwen3-8B, layer 5) | 0.836, not met | 0.878, not met |
| C1 | Variance in the top 6 PCs of the count means ≥ 90% | 95% (paper, layer 2) | 97.7%, met | 97.3%, met |
| C1 | Offset profile rings, with the minimum below the Gaussian null and the rise above the monotone null | Fig. 10 of the paper | minimum −0.843, rise 0.137, met | minimum −0.694, rise 0.074, not met |
| C1 | Median principal angle between the count subspaces at k = 40, 80, and 120 below 30° | none | 16.7°, 23.8°, 8.7°, met | 11.8°, 17.3°, 8.7°, met |
| C2 | ΔNLL at break points after ablation of the top 6 count PCs above the random 95th percentile | Fig. 7 of the paper | 0.668 nats against 0.0153, met | 0.983 nats against 0.0121, met |
| C2 | ΔNLL at other tokens inside the range of the random subspaces | Fig. 7 of the paper | 0.244 nats against a range of −0.0008 to 0.0035, not met | 0.190 nats against a range of −0.0001 to 0.0042, not met |
| C2 | Mean Spearman ρ between the patched shift and P("\n") ≥ 0.8 | Fig. 8 of the paper | 0.575, not met | 0.587, not met |
| C2 | P("\n") lowered by negative shifts and raised by positive shifts on ≥ 70% of prompts | Fig. 8 of the paper | 56.3%, not met | 52.3%, not met |
| C3 | Row argmax, Spearman ρ, and ratio criteria of the QK cosine matrix for at least one head | cosine ≈ 0.25 in the residual stream, ≈ 1 after the QK map | L17 H6 and L19 H7, maximum QK cosine 0.41 and 0.33, met | L1 H5 and L8 H15, maximum QK cosine 0.27 and 0.40, met |
| C3 | Reduction of P("\n") at break points after ablation of a candidate head above the 95th percentile of random heads of its layer | none | L17 H6: 0.0001 against 0.0194 · L19 H7: 0.0007 against 0.0033, not met | L8 H15: 0.0017 against 0.0007, met · L1 H5: 0.0002 against 0.0348 |

| Claim | Qwen2.5-1.5B | Qwen3-1.7B-Base |
|---|---|---|
| C1 | partly reproduced, 3 of 4 criteria | partly reproduced, 2 of 4 criteria |
| C2 | partly reproduced, 1 of 4 criteria | partly reproduced, 1 of 4 criteria |
| C3 | partly reproduced, 1 of 2 criteria | reproduced, 2 of 2 criteria, through one head |

On both models the count means lie in a subspace of 6 dimensions, and the count subspaces fitted
at single widths agree within the threshold on the principal angles. The held-out R² of the count
probe stays below 0.90 on both models, and the offset profile rings at the best layer of
Qwen2.5-1.5B only. The variance in the top 6 PCs lies inside the range of the covariance-matched
Gaussian null on both models (97.4% to 98.1%, and 97.0% to 97.8%).

Ablation of the top 6 count PCs raises the NLL at break points above the 95th percentile of the
random subspaces, and it raises the NLL at other tokens above the random range as well. Patching toward lower counts
lowers P("\n") on 99.0% and 99.5% of the prompts. Patching toward higher counts raises the mean
P("\n") up to a shift of +10 characters (from 0.650 to 0.781, and from 0.654 to 0.742) and
lowers it again at a shift of +30 (0.545 and 0.623).

Two heads per model meet the three QK criteria. Their maximum QK cosine lies between 0.27 and
0.41, and their mean attention to the previous newline is at most 0.006 for three of them and
about 0.03 for L1 H5. The ablation criterion is met by one head, L8 H15 of Qwen3-1.7B-Base. Its
ablation lowers the mean P("\n") at break points by 0.0017, which is 0.25% of the value without
ablation and more than the reduction of each of the 50 random heads of layer 8.

![Count means of Qwen2.5-1.5B at layer 6](results/qwen2.5-1.5b/figures/manifold_L6.png)

The figure shows the count means of Qwen2.5-1.5B at layer 6: the fraction of variance per
principal component, the cosine similarity between the centred count means, and the offset
profile on the offsets 0 to 120.

The full tables of both runs are in [docs/reference.md](docs/reference.md), the summary files in
`results/<model>/`, and the figures in `results/<model>/figures/`.

## Differences from the paper and the replication

| Item | Paper | Replication | This repository |
|---|---|---|---|
| Model | Claude 3.5 Haiku | GPT-2, Pythia, Gemma-2, Gemma-3, Qwen3, Llama-3.1 | Qwen2.5-1.5B and Qwen3-1.7B-Base |
| Features | crosscoder of 10 million features | public SAEs | no dictionary features. Probes, PCA, and means only |
| Line widths | k = 15, 20, …, 150 (set unverified) | 150 only | k = 20, 30, …, 150 (14 widths) |
| Wrapping | last word boundary at or before k | `textwrap` defaults (long words broken, breaks at hyphens) | `textwrap` without breaking long words or hyphens. Documents with a word longer than k are dropped at that k |
| Corpus | not named | FineWeb, first 1,000 documents without newlines | FineWeb, first 10,000 documents without newlines and with more than 1,500 characters, before filtering by line count. The wikitext-2 test split and local text files are alternative sources |
| Probe score | R² (fit and test sets not stated) | in-sample OLS R² | held-out ridge R² under grouped 5-fold cross-validation by document, and in-sample OLS R² on the same tokens |
| Position encoding | not described | not analysed | rotary. QK maps are computed without rotation and with the rotation at the median distance from a break point to its previous newline |
| Query and key normalisation | not described | not analysed | the QK map applies the gain of the input normalisation, W_Q and W_K, and, for Qwen3, the gains of the per-head RMSNorm of queries and keys |
| First token of a document | not described | included in the count means, and counts below 20 omitted from the PCA | excluded from the count means, the head means, the token subsamples of the probes, and every edit, because it is an attention sink |
| Causal tests | ablation and patching | none | subspace ablation, mean patching, rotation in the PC1–PC2 plane, head ablation |
| Characters-remaining analysis (§3.2) and decision geometry (§4) | reported | not analysed | not reproduced |

## Installation

```
pip install -r requirements.txt
```

The runs and the tests used Python 3.12 with numpy 2.5.3, scipy 1.18.1, torch 2.11.0 (CUDA 12.8),
transformers 5.17.0, pyarrow 25.0.1, matplotlib 3.11.2, datasets 5.0.1, and pytest 9.2.0.

The models and tokenizers are loaded with `local_files_only=True`, so they have to be in the
local Hugging Face cache before a run:

```
hf download Qwen/Qwen2.5-1.5B
hf download Qwen/Qwen3-1.7B-Base
```

The dataset stage reads the FineWeb shard `data/fineweb/sample/10BT/000_00000.parquet` when the
file exists, and streams `HuggingFaceFW/fineweb` from the Hugging Face Hub otherwise.

## Usage

```
python run.py --stage dataset   --model Qwen/Qwen2.5-1.5B    # wrap and label the documents (CPU)
python run.py --stage collect   --model Qwen/Qwen2.5-1.5B    # forward passes, sums by count and width (GPU)
python run.py --stage manifold  --model Qwen/Qwen2.5-1.5B    # layer sweep and count manifold, C1 (CPU)
python run.py --stage intervene --model Qwen/Qwen2.5-1.5B    # subspace ablation and mean patching, C2 (GPU)
python run.py --stage heads     --model Qwen/Qwen2.5-1.5B    # QK maps, attention, head ablation, C3 (GPU)
python run.py --stage figures   --model Qwen/Qwen2.5-1.5B    # figures of every result that exists (CPU)
```

`--stage all` runs the six stages in order with their defaults. Arguments after `--stage` and
`--model` are passed to the stage script in `scripts/`, and each script also runs on its own
(`python scripts/03_manifold.py --help`). The wrapped and labelled documents are written to
`data/<model>/`, and the activations and results to `results/<model>/`. The options of every
stage are listed in [docs/reference.md](docs/reference.md#stages-and-options).

## Compute

Wall-clock times of the reported runs on one RTX 3090 in bfloat16, with the default arguments.

| Stage | Device | Qwen2.5-1.5B | Qwen3-1.7B-Base |
|---|---|---|---|
| dataset | CPU | 3 min 33 s | not recorded |
| collect | GPU | 1 h 49 min | 1 h 37 min |
| manifold | CPU | 44 min | 44 min |
| intervene | GPU | 12 min 49 s | 17 min |
| heads | GPU | 4 min 23 s | 7 min 30 s |
| figures | CPU | 10 s | 11 s |

The activations and intermediate arrays of one model take 6.2 GB (Qwen2.5-1.5B) and 8.2 GB
(Qwen3-1.7B-Base) under `results/<model>/`. The FineWeb shard takes 2.1 GB.

## Layout

```
run.py                     entry point
lbm/
  config.py                default parameters
  data.py                  corpus loaders, wrapping, per-token labels, splits
  model.py                 model loading, forward hooks on blocks and on head outputs
  collect.py               chunked collection, running sums by (count, width)
  probes.py                ridge with grouped cross-validation, in-sample OLS, one-vs-rest probes
  geometry.py              PCA, cosine matrices, ringing index, Fourier fit, helix phase fit, angles
  nulls.py                 covariance-matched Gaussian, smooth monotone curve, random subspaces and heads
  intervene.py             subspace ablation, mean patching, rotation, head ablation, displacement
  heads.py                 QK cosine with and without rotary rotation, twist, attention to newline
  behavior.py              newline accuracy and probability at break points
  stats.py                 Wilson intervals, bootstrap over documents
scripts/                   one script per stage
tests/                     CPU tests on synthetic data, tiny random models, and the GPT-2 tokenizer
docs/reference.md          terms, criteria, procedures, options, and the result tables of both runs
results/<model>/           summary JSON files and figures (activations are not tracked)
```

## Tests

```
python -m pytest
```

The 63 tests run on the CPU without network access. `tests/conftest.py` hides the GPU and sets
the Hugging Face libraries to offline mode. The tests of the labels and of the pipeline use the
GPT-2 tokenizer from the local cache and are skipped when it is absent. The tested properties are
listed in [docs/reference.md](docs/reference.md#tests).

## Limitations

- Each model has one run on one data seed. No number has an interval over data seeds.
- The Wilson intervals of the newline accuracy treat break points as independent, although
  break points are grouped in documents.
- The ridge penalty of the count probe is chosen by the pooled held-out R² over the outer folds,
  which makes the reported R² slightly optimistic. The largest penalty of the grid (1,000) is
  selected at most layers.
- The ablation effect that meets the second criterion of C3 is 0.25% of the mean P("\n") at
  break points, on one head of one model.
- The QK map of Qwen2.5 omits the biases of the query and key projections.
- The helix phase fit is written from the report of the replication, and its correspondence
  with the numbers of that report is unverified.
- The rotation in the PC1–PC2 plane (option `--rotation` of the intervene stage) is implemented
  and covered by the tests, and has no reported run.
- The characters-remaining analysis and the decision geometry of the paper are not implemented.
  Qwen2.5-7B is configured in `lbm/config.py` and has not been run.

## References

- Gurnee, Ameisen, Kauvar, Tarng, Pearce, Olah, and Batson, *When Models Manipulate Manifolds: The Geometry of a Counting Task*, Transformer Circuits Thread (2025), [arXiv:2601.04480](https://arxiv.org/abs/2601.04480)
- Sinii and Balagansky, *Chasing the Counting Manifold in Open LLMs*, Hugging Face Space t-tech/manifolds (2026), code at [corl-team/counting_manifolds](https://github.com/corl-team/counting_manifolds)
- Penedo et al., *The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale* (2024), [arXiv:2406.17557](https://arxiv.org/abs/2406.17557)
- Qwen Team, *Qwen2.5 Technical Report* (2024), [arXiv:2412.15115](https://arxiv.org/abs/2412.15115)
- Qwen Team, *Qwen3 Technical Report* (2025), [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)

## License

MIT License, see [LICENSE](LICENSE).
