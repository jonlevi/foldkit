# foldkit

foldkit is a Python toolkit for working with and efficiently storing AlphaFold3 (AF3) co-folding results.

It provides:

🐍 A Python API for easily accessing AF3 confidence metrics and structural ensembles

🧬 Convenient access to ensemble-level metrics across seeds and samples

📦 An efficient storage format that substantially reduces the size of AF3 output directories

🖥️ A command-line interface (CLI) for converting raw AF3 results into the compressed FoldKit format


foldkit is particularly useful for large-scale protein–protein and protein–peptide modeling campaigns where hundreds or thousands of AF3 predictions need to be stored and analyzed.

You can find the full documentation here: https://jonlevi.github.io/foldkit/index.html 

## Storage Efficiency

The primary motivation for FoldKit's storage format is the substantial amount of disk space consumed by AF3 confidence JSON files.

As an initial benchmark, a single AF3 output directory for a four-chain complex occupies approximately:

| Format | Storage |
|---|---:|
| Raw AF3 | ~7.8 MB |
| FoldKit | ~1.9 MB |

This corresponds to approximately a **4× reduction in storage** for a single prediction.

The savings become much more substantial for large co-folding campaigns.

For example, consider a dataset containing:

- ~1,000 complexes
- 4 seeds per complex
- 5 samples per seed
- 20,000 total predictions

The total storage requirement is approximately:

```text
Raw AF3       157 GB
FoldKit        38 GB
              ───────
Savings       119 GB
```

The storage advantage becomes increasingly important as both **ensemble size** and **dataset size** increase.

## Installation
`pip install foldkit`

### Bash autocompletion
FoldKit's CLI supports Bash autocompletion through `argcomplete`.

To enable it:

`activate-global-python-argcomplete`

On shared systems where you do not have permission to modify the system-wide configuration:

`activate-global-python-argcomplete --user` 

You may need to restart your shell after enabling autocompletion.

## Tutorial

### Export AlphaFold3 results (CLI)

FoldKit has one CLI command, `foldkit export`. It infers the AF3 output type
(local package version or webserver) automatically.

```console
$ foldkit export -h
usage: foldkit export [-h] -i INPUT_DIRECTORY -o OUTPUT_DIRECTORY
                      [--overwrite] [--verify] [--delete]
```

| Flag | Description |
| --- | --- |
| `-i`, `--input-directory` | AF3 result directory (or `.zip`) with the seed/sample subdirectories, or the webserver output files |
| `-o`, `--output-directory` | Where to write the compressed result (created if missing) |
| `--overwrite` | Overwrite existing output |
| `--verify` | Verify the compressed output against the original files |
| `--delete` | Delete the original files after a successful export |

```console
$ foldkit export -i tutorial_example/ensemble_result -o tutorial_example/ensemble_result_h5
$ foldkit export -i tutorial_example/ensemble_result -o tutorial_example/ensemble_result_h5 --verify
$ foldkit export -i tutorial_example/ensemble_result -o tutorial_example/ensemble_result_h5 --verify --delete
```

> **Warning:** `--delete` permanently removes the original files. Use it with
> `--verify`, and avoid it on the first run over a new dataset.

#### Batch export

The CLI exports one result at a time. To export many, run it once per directory
from a job array. Example Slurm script (`export.sh`):

```bash
#!/bin/bash
#SBATCH --job-name=export-parallel
#SBATCH --partition=<partition>
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=18G
#SBATCH --output=logs/%x_%A_%a.out

top_dir=/path/to/results      # directory containing one subdirectory per result
out_dir=/path/to/output       # where the compressed results will be written

# Pick the Nth subdirectory for this array task
input_directory=$(ls -1 "${top_dir}" | sed -n "${SLURM_ARRAY_TASK_ID}p")

foldkit export \
    -i "${top_dir}/${input_directory}" \
    -o "${out_dir}/${input_directory}" \
    --verify --delete --overwrite
```

Edit `<partition>`, `top_dir` and `out_dir`, then submit one task per result:

```console
$ mkdir -p logs
$ sbatch --array=1-$(ls -1 /path/to/results | wc -l) export.sh
```

Add `%20` to the range (e.g. `--array=1-100%20`) to limit concurrent tasks, and
set `--mem` from the peak memory of a test export. The same pattern works with
other schedulers, GNU `parallel`, or a shell loop: call `foldkit export` once
per input directory.

### Analyze results (Python API)

A TCR complex with chains `["A", "B", "M", "P"]` (TCR alpha, TCR beta, MHC
alpha, peptide) is included in `tutorial_example/ensemble_result_h5`.

```python
import foldkit

result_obj = foldkit.load("tutorial_example/ensemble_result_h5")
```

For each metric there are two methods:

- `get_all_<metric>`: one value per ensemble member (seed/sample pair)
- `get_ensemble_<metric>`: a single value aggregated across members

```pycon
>>> result_obj.chains
['A', 'B', 'M', 'P']

>>> result_obj.members  # (seed, sample) pairs
[(1, 0), (1, 1), (1, 2), (1, 3), ...]

>>> result_obj.get_top_ranked_member()
(1, 0)

>>> result_obj.get_all_ptm()  # global pTM for each member
{'seed-1_sample-0': np.float32(0.81), 'seed-1_sample-1': np.float32(0.8), ...}

>>> result_obj.get_all_plddt("P")  # mean peptide pLDDT, per member
{'seed-1_sample-0': np.float32(95.34653), 'seed-1_sample-1': np.float32(95.32768), ...}

>>> result_obj.get_ensemble_plddt("P")  # mean over the ensemble
np.float32(95.310776)

>>> result_obj.get_ensemble_plddt("P", ensemble_agg=max)  # best member
np.float32(95.4584)

>>> result_obj.get_ensemble_ipae(chain1="B", chain2="P", agg=min, ensemble_agg=max)
np.float32(1.4)

>>> result_obj.get_ensemble_ipsae(chain1="B", chain2="P", ensemble_agg=max)
np.float64(0.3052008280575055)
```

`ipsae` follows the definition from [IPSAE](https://github.com/DunbrackLab/IPSAE).

#### Choosing aggregations

- `agg`: how to aggregate values *within* one member (e.g. a chain-pair PAE submatrix)
- `ensemble_agg`: how to aggregate *across* members (seeds and samples)

Both default to the mean.

#### Available metrics

Each is available as `get_all_<metric>` and `get_ensemble_<metric>`:

| Metric | Description |
| --- | --- |
| `plddt` | Per-atom pLDDT, optionally restricted to a chain or atoms |
| `pae` | Predicted aligned error, optionally restricted to a chain or tokens |
| `ipae` | Interface PAE between two chains (or two token lists) |
| `ptm` | Global or per-chain pTM |
| `iptm` | Global or per-chain-pair ipTM |
| `contact_probs` | Contact probabilities between two chains (or two token lists) |
| `ipsae` | ipSAE (see [IPSAE](https://github.com/DunbrackLab/IPSAE)) |


---

# Contributing

Always contribute on a feature branch with a clean pull from the main branch:
```bash
git checkout -b <descriptive name>
```

Now make any of your changes.

Run python black:

```bash
black .
```

If you haven't already, install the dev dependencies:

```bash
pip install -e ".[dev]"
```

Run the test suite:

```bash
PYTHONPATH=src python -m pytest tests/ -vvv
```

## Build the Documentation

FoldKit documentation is built using Sphinx and deployed from main through the `gh-pages` branch.

### 1. Build the HTML documentation to test it

```bash
cd docs
make html
cd ..
```


### 2. Commit the changes

```bash
git add .
git commit -m "Update docs"
```

### 3. Push to GitHub

```bash
git push -u origin <branch name>
```
or if the remote branch exists already:

```bash
git push
```

### 4. Make a Pull Request. Review and Merge


### 5. Check Actions tab to make sure post-merge deploy of documentation page was successful

## Build the package

From a new pull of main with the changes, with the version number updated, run:

```bash
python -m build
```

## Publish to PyPI

```bash
pip install --upgrade build twine
python -m build
twine check dist/*
twine upload dist/* -u __token__ -p <API TOKEN>
```
