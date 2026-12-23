# Basic Deep Learning EMNIST

From-scratch NumPy neural network for EMNIST balanced character classification, plus Black, Ruff, and MyPy for code quality.

## Tooling

This boilerplate uses the following tools to maintain code quality:

### Black

[Black](https://github.com/psf/black) is the uncompromising Python code formatter. It enforces a strict and consistent code style, which helps to eliminate debates over formatting and makes code review faster. By using Black, you ensure that the code looks the same regardless of who wrote it.

### Ruff

[Ruff](https://github.com/astral-sh/ruff) is an extremely fast Python linter, written in Rust. It can check for a wide range of errors and style issues, from simple syntax mistakes to complex bugs. It also includes a code formatter. In this boilerplate, it is used for linting and fixing common issues automatically.

### MyPy

[MyPy](http://mypy-lang.org/) is a static type checker for Python. It helps you write cleaner, more robust code by adding type hints to your functions and variables. MyPy can catch type-related errors before you even run your code, which can save you a lot of time debugging.

## Automation

This project uses `make` and `invoke` to automate common development tasks.

### Makefile

A `Makefile` is included to provide a simple and familiar interface for common commands. You can see the available commands by running `make help`.

### Invoke & tasks.py

[Invoke](https://www.pyinvoke.org/) is a Python task execution tool. The `tasks.py` file defines a set of tasks that can be run from the command line. This allows for more complex logic than a `Makefile` and is written in Python. You can see the available tasks by running `invoke --list`.

## Train the neural network

Install dependencies first (`invoke install` or `make install`). Run every command from the project root. The package lives under `src/`, so Python needs `PYTHONPATH=src` (the Invoke and Make targets set this for you).

All of the commands below run `python -m mnistnn`, which calls `train_ensemble()`. Each member is a `MemberNeuralNetwork` built from a recipe in `src/mnistnn/member_nn_config.py` (`ENSEMBLE_MEMBERS`). Recipes differ on purpose so soft voting gains from diversity:

| Member | Hidden sizes | Dropout | LR / WD / epochs / smooth | Aug (shift / rot / p) | Seed |
|--------|--------------|---------|---------------------------|------------------------|------|
| 1 | 1024, 512, 256 | 0.15, 0.25, 0.25 | 0.03 / 1e-4 / 100 / 0 | 2 / 8° / 0.5 | 0 |
| 2 | 1536, 768, 256 | 0.1, 0.2, 0.3 | 0.025 / 3e-4 / 100 / 0.05 | 3 / 12° / 0.6 | 1 |
| 3 | 768, 768, 384 | 0.2, 0.3, 0.3 | 0.035 / 5e-5 / 120 / 0 | 1 / 5° / 0.4 | 2 |
| 4 | 1280, 640, 320 | 0.15, 0.25, 0.35 | 0.02 / 2e-4 / 100 / 0.05 | 2 / 10° / 0.5 | 3 |
| 5 | 1024, 1024, 512 | 0.1, 0.2, 0.25 | 0.03 / 1e-4 / 110 / 0 | 3 / 8° / 0.7 | 4 |

Shared training defaults: batch size 64, SGD momentum 0.9, cosine LR down to `1e-4`, pixels in `[-0.5, 0.5]`. Every image is **deskewed** after normalization (train and eval). Training also applies **elastic distortion** (Simard-style) before shift/rotate; strength differs per member via `elastic_alpha` / `elastic_sigma` / `elastic_probability`. Sample plots run for the first member trained in a session (`visualize=True`).

Retrain after this preprocessing change (`make clean-models` then `make train`); older weights were fit without deskew/elastic.

Weights are saved under `models/member_1.npz` … `models/member_5.npz`. During each member’s training:

- `member_N_checkpoint.npz` is overwritten after every completed epoch (weights, SGD momentum, epoch count, best stats, RNG) so a stopped run can continue later.
- `member_N_best.npz` is overwritten whenever test accuracy improves.
- When that member finishes, the best weights are restored into the network, written as final `member_N.npz`, and both the checkpoint and best temp files are deleted.

If you interrupt mid-member (Ctrl+C), re-run `make train` / `invoke train`; training resumes from the last completed epoch for that member. If a final `member_N.npz` already exists, that member is skipped. When all five finals are present, the same command only re-evaluates the ensemble.

Evaluation soft-votes with:

- **Validation-weighted votes:** each member’s weight comes from accuracy on a fixed 5000-example slice of the training set (seed 0), not the official test set.
- **Stronger TTA:** 13 shift views (3×3 neighborhood plus cardinal ±2 px) and 4 unshifted rotations (±4°, ±8°), 17 views total.

Training progress is written to `log/mnist-training.log`.

### Invoke

Works the same in bash, PowerShell, and cmd:

```text
invoke train
```

### Make

Use this in bash, Git Bash, or WSL. The Makefile uses Unix `PYTHONPATH=src python -m mnistnn`, so it is not for stock Windows cmd or PowerShell unless `make` is installed.

```bash
make train
```

### Python interpreter

Set `PYTHONPATH` in the current shell, then run the module.

bash, Git Bash, or WSL:

```bash
export PYTHONPATH=src
python -m mnistnn
```

PowerShell:

```powershell
$env:PYTHONPATH = "src"
python -m mnistnn
```

cmd:

```bat
set PYTHONPATH=src
python -m mnistnn
```

To train without plot windows, set `PYTHONPATH` as above, then:

```text
python -c "from mnistnn.train_mnist import train_mnist; train_mnist(visualize=False)"
```

## Available Commands

You can use either `make` or `invoke` to run the following commands:

| Command | Makefile | Invoke | Description |
|---|---|---|---|
| **Train Network** | `make train` | `invoke train` | Trains the EMNIST MLP ensemble (`python -m mnistnn`). |
| **Clean Models** | `make clean-models` | `invoke clean-models` | Deletes `models/member_*.npz` (finals, leftover `*_best.npz`, and `*_checkpoint.npz`); keeps `.gitkeep`. |
| **Format Code** | `make format` | `invoke format` | Formats the code using Black. |
| **Check Formatting** | `make format-check` | `invoke format-check` | Checks if the code is formatted correctly without making changes. |
| **Lint Code** | `make lint` | `invoke lint` | Lints the code with Ruff to find potential issues. |
| **Lint and Fix** | `make lint-fix` | `invoke lint-fix` | Lints the code with Ruff and automatically fixes any issues it can. |
| **Type Check** | `make typecheck` | `invoke typecheck` | Runs MyPy to check for type errors. |
| **Quality Assurance** | `make qa` | `invoke qa` | Runs all the quality checks: format, lint-fix, and typecheck. |
| **Install Dependencies**| `make install` | `invoke install` | Installs the required Python packages from `requirements.txt`. |
| **Clean Project** | `make clean` | `invoke clean` | Removes cache directories and temporary files. |
| **Help** | `make help` | `invoke help` | Shows the list of available commands. |
