# Tabular Reinforcement Learning in a Gridworld

Python implementation of a custom gridworld and tabular reinforcement learning algorithms. This README covers repository setup, execution and output management. The academic report is provided separately in the Jupyter notebook.

## Repository structure

```text
tabular-rl-gridworld/
├── README.md
├── LICENSE
├── requirements.txt
├── AI_USAGE_DECLARATION.md
├── Presentation/
│   ├── build.py
│   ├── presentation.tex
│   ├── presentation.pdf
│   ├── theme.tex
│   ├── data_access.tex
│   ├── data_access.lua
│   └── model_references.py
├── notebooks/
│   └── tabular-rl-gridworld_Report.ipynb
└── src/
    ├── environment.py
    ├── algorithms.py
    ├── experiments.py
    ├── validation.py
    ├── evaluation.py
    ├── robustness.py
    ├── plotting.py
    ├── visualization.py
    ├── run_starter_experiment.py
    ├── run_all_experiments.py
    └── results/
        ├── tables/
        ├── plots/
        ├── policies/
        └── visuals/
```

| File | Responsibility |
| --- | --- |
| `environment.py` | Grid layout, environment configuration, states, actions, transitions and rewards. |
| `algorithms.py` | Value Iteration, SARSA, Q-Learning, SARSA(λ) and policy utilities. |
| `experiments.py` | Core experiments and parameter-sensitivity runs. |
| `validation.py` | Hyperparameter grid search and configuration selection. |
| `evaluation.py` | Training and greedy evaluation of selected policies. |
| `robustness.py` | Seed-subset and training-checkpoint aggregation. |
| `plotting.py` | Generation of experiment plots and text policy maps. |
| `visualization.py` | Generation of grid, value-function, policy and trajectory images. |
| `run_starter_experiment.py` | Standalone terminal-based experiment. |
| `run_all_experiments.py` | Complete experiment pipeline and output generation. |
| `requirements.txt` | Python package dependencies. |
| `Presentation/` | Beamer presentation, LaTeX source files and reproducible build scripts. |
| `AI_USAGE_DECLARATION.md` | Detailed declaration of AI contributions throughout the project. |
Local virtual environments, IDE settings, Git metadata and cache files are omitted from this tree.

## Installation

The archived development environment uses Python 3.14. Other Python versions have not been verified. The project requires NumPy, pandas and Matplotlib; MiniGrid and Gymnasium are not required.

Open a terminal in the repository root (the directory containing `requirements.txt`). Create a fresh virtual environment; do not reuse a `.venv` copied from another computer.

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If a copied `.venv` already exists, rename or remove that environment before creating a new one. Package versions are not pinned in `requirements.txt`.

To run the Jupyter notebook, install the additional dependency in the active environment:

```bash
python -m pip install notebook
```

## Opening the notebook

From the repository root:

```bash
python -m notebook notebooks/tabular-rl-gridworld_Report.ipynb
```

Select the Python kernel associated with the installed environment and run the cells in order (`Run All`).

The notebook imports modules from `src/` and loads existing CSV files and PNG images from `src/results/`. It also performs model-based Value Iteration calculations and creates figures inline. It does not launch the training pipeline, delete saved results or rewrite the experiment output files.

The supplied results are sufficient to run the notebook. Keep the existing directory structure intact. If required files in `src/results/` are missing, restore them or regenerate them using the full experiment runner.


## Building the presentation

The academic presentation is available as a compiled PDF in `Presentation/presentation.pdf`, together with its LaTeX Beamer source files.

To rebuild the presentation, a LaTeX distribution with Beamer, LuaLaTeX and Latexmk is required, in addition to the Python dependencies installed previously.

From the repository root, with the virtual environment active:

```bash
python Presentation/build.py
```

The build script calculates the analytical reference values, reads the existing experiment results and compiles the presentation using LuaLaTeX.

The generated PDF is saved as `Presentation/presentation.pdf`. The build process does not retrain the algorithms or modify the original experiment results.


## Running experiments

All commands in this section assume the repository root is the current working directory and the virtual environment is active.

### 1. Starter experiment

```bash
python src/run_starter_experiment.py
```

Runs Value Iteration and trains the three model-free algorithms with 3,000 episodes each. Prints the grid, policies and metrics to the terminal. It does not generate or delete files in `src/results/`.

### 2. Reduced-budget run

```bash
python src/run_all_experiments.py --episodes 500 --seeds 2 --validation-episodes 300 --validation-seeds 2 --eval-episodes 50 --out results_quick_check
```

Runs the complete pipeline with a smaller training and evaluation budget, writing files to `results_quick_check/`. Use a new output directory to avoid affecting previous runs. This command is intended for a functional check, not for regenerating the submitted dataset.

### 3. Full experiment run

> **WARNING: destructive output cleanup.** The following command removes all existing files and nested directories inside `src/results/tables/`, `plots/`, `policies/` and `visuals/` before starting the experiments. Back up `src/results/` first if you need to preserve the supplied results.

```bash
python src/run_all_experiments.py --out src/results
```

Executes the entire pipeline using the default training, validation and evaluation configuration. Results are generated progressively; interrupting the process may leave an incomplete output directory. The full run is computationally more demanding than the reduced-budget run.

To run the full pipeline without replacing the supplied results, use a new directory instead:

```bash
python src/run_all_experiments.py --out results_reproduced
```

The notebook continues to read `src/results/` and will not automatically use this alternative output directory.

## Command-line options

Display the complete command-line interface:

```bash
python src/run_all_experiments.py --help
```

| Option | Default | Description |
| --- | --- | --- |
| `--episodes` | `10000` | Main training episodes per seed. |
| `--seeds` | `10` | Number of main training seeds. |
| `--validation-episodes` | `3000` | Training episodes during validation. |
| `--validation-seeds` | `3` | Number of validation seeds. |
| `--eval-episodes` | `200` | Greedy evaluation episodes per policy. |
| `--alpha` | `0.1` | Learning rate. |
| `--gamma` | `0.95` | Discount factor. |
| `--lambda_` | `0.7` | Eligibility trace parameter. |
| `--eps-start` | `1.0` | Initial exploration rate. |
| `--eps-end` | `0.05` | Final exploration rate. |
| `--validation-alphas` | `0.05 0.1 0.2` | Learning-rate search values. |
| `--validation-eps-ends` | `0.01 0.05 0.1` | Final exploration-rate search values. |
| `--validation-lambdas` | `0.0 0.3 0.7 0.9` | Eligibility trace search values. |
| `--visual-seed` | `0` | Seed used for representative visualizations. |
| `--out` | `results` | Output directory, relative to the current working directory unless an absolute path is given. |
| `--no-clean` | Disabled | Skip initial output cleanup. |

## Output files and cleanup

The full runner creates four subdirectories under the selected output directory:

| Directory | Contents |
| --- | --- |
| `tables/` | CSV files containing experiment data, learning curves and aggregated metrics. |
| `plots/` | PNG plots generated by the experiment pipeline. |
| `policies/` | TXT files containing policy maps. |
| `visuals/` | PNG images of the grid, value functions, policies and trajectories. |

Important execution behavior:

- Without `--out`, the runner writes to `results/` relative to the current working directory. From the repository root this is **not** `src/results/`.
- By default, all contents of the four output subdirectories are deleted before execution, including manually added files and nested folders. The output directories themselves are retained.
- `--no-clean` skips this deletion but does **not** prevent files with matching names from being overwritten. Old files not generated by the new run may remain.
- To retain existing outputs, select a new, unused output directory with `--out`. Do not store source files or unrelated documents in generated-output directories.

## AI use and license

ChatGPT assisted with this README. The project-wide AI-use declaration is provided in [AI_USAGE_DECLARATION.md](AI_USAGE_DECLARATION.md).

See [LICENSE](LICENSE) for licensing information (CC0 1.0 Universal).
