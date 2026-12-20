# Graph Structure Matters: MLP vs. GCN

Final Project — AI Through the Lens of Mathematics.

## Research Question

When does graph structure add predictive information beyond node features?

## Methodology

- Synthetic 4-regular graphs with 1,000 nodes.
- Binary node classification with controlled neighborhood dependence.
- MLP and GCN with 49 trainable parameters each.
- Five random seeds and a 60/20/20 train-validation-test split.
- Edge ablation and permutation equivariance experiments.

## Results

The parameter alpha controls the contribution of
neighbor information to the target:

- alpha = 0: individual node features only
- alpha = 0.5: individual features and neighborhood information
- alpha = 1: neighborhood information only

### MLP vs. GCN

| Alpha | MLP accuracy | GCN accuracy |
|-------|--------------|--------------|
| 0.0   | 99.9%        | 72.6%        |
| 0.5   | 74.5%        | 83.7%        |
| 1.0   | 52.0%        | 69.5%        |

![Model comparison](figures/mlp_vs_gcn.png)

### Theoretical node-only benchmark

The population-optimal accuracy for a classifier that sees only the
node's own feature is `1 - atan2(alpha, 1-alpha) / pi`.

| Alpha | Bayes accuracy | MLP accuracy |
|-------|----------------|--------------|
| 0.0   | 100%           | 99.9%        |
| 0.5   | 75%            | 74.5%        |
| 1.0   | 50%            | 52.0%        |

The theoretical derivation is included in the report. The finite-sample
test accuracy can exceed the population benchmark by chance.

### Edge Ablation

| Graph structure | GCN accuracy |
|-----------------|--------------|
| Original        | 69.5%        |
| 50% removed     | 63.5%        |
| No edges        | 52.0%        |
| Rewired         | 54.4%        |

![Edge ablation](figures/edge_ablation.png)

### Permutation Equivariance

All 150 numerical checks passed across both architectures,
with a maximum absolute error of approximately 1.91e-6.

### Key Finding

GCN benefits from informative graph structure when node
labels depend on the neighborhood. When only individual
features matter, MLP performs better.

## Reproducibility

The notebook was executed end to end using Python 3.13.5 and
PyTorch 2.10.0+cpu, with the package versions in `requirements.txt`.
No GPU is required. All 30 main-comparison and 20 ablation accuracies
matched the original saved results; all 150 equivariance checks passed.
Small floating-point differences in maximum error are expected across
environments. Installation into a fresh environment was not independently
tested.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Open `experiment.ipynb` in VS Code, select the virtual
environment as the kernel, and run all cells from the project directory.
Alternatively, install JupyterLab (`python -m pip install jupyterlab`),
start it with `jupyter lab`, open the notebook, and select Run All Cells.
On Windows, activate the virtual environment using
`.venv\\Scripts\\activate` instead of `source .venv/bin/activate`.

The notebook regenerates the PNG figures and CSV result files.
The execution used one CPU thread (OMP_NUM_THREADS=1, MKL_NUM_THREADS=1);
execution time varies by machine.

## Project Structure

- `experiment.ipynb` — implementation and experiments
- `figures/` — generated visualizations
- `results/` — experimental results in CSV format
- `requirements.txt` — project dependencies
- `results/bayes_benchmark.csv` — population benchmark and observed MLP results
- `results/main_comparison*.csv` — 30 runs and grouped statistics
- `results/edge_ablation*.csv` — 20 runs and grouped statistics
- `results/permutation_*.csv` — 150 checks and grouped errors
- `Report.pdf`, `Presentation.pdf` — report and defense slides
- `Report_LaTeX.zip`, `Presentation_Beamer.zip` — editable LaTeX source bundles
