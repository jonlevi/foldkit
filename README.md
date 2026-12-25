# foldkit

foldkit is a Python toolkit for storing and analysing AlphaFold3 (AF3) co-folding results. 

## Citation
If you use foldkit, please cite our work: 

Levine, Jonathan A., et al. "FoldKit: A Python library for efficient storage and retrieval of co-folding predictions." arXiv preprint arXiv:2608.28788 (2026).
<https://arxiv.org/abs/2608.28788>

## What is FoldKit?
FoldKit provides:
- A command-line tool that converts raw AF3 output into a compact, space-efficient storage format, even more compressed than standard off-the-shelf tools like gzip or zstd.
- A Python API for analyzing confidence metrics for co-folding predictions, and aggregations across ensembles of seeds and samples
- Easily accessible residue-level metrics restricted to a chain(s), a subsequence(s), or a list of tokens

foldkit is particularly useful for large protein–protein and protein–peptide modelling campaigns where hundreds or thousands of AF3 predictions need to be stored and analyzed.

| Scale | Raw AF3 output | zstd compressed | FoldKit exported |
|---|---:|---:|---:|
| 5,500 complexes × 4 seeds × 5 samples | ~1,100 GB | ~160 GB | ~50 GB |

Full documentation: <https://jonlevi.github.io/foldkit/index.html>

## Installation

Install the released version from PyPI:

```bash
pip install foldkit
```

Alternatively, install the current development version from GitHub:

```bash
pip install git+https://github.com/jonlevi/foldkit.git
```

### Bash autocompletion

The CLI supports Bash autocompletion through `argcomplete`.

```bash
activate-global-python-argcomplete
```

On shared systems where you can't modify the system-wide configuration:

```bash
activate-global-python-argcomplete --user
```

You may need to restart your shell after enabling autocompletion.

## Command-line interface

foldkit has one command, `export`. It detects whether the input is a local AF3 result or an AF3 Server result and exports it accordingly.

```text
usage: foldkit export [-h] -i INPUT_DIRECTORY -o OUTPUT_DIRECTORY
                      [--overwrite] [--verify] [--delete]
```

| Option | Description |
| --- | --- |
| `-i`, `--input-directory` | AF3 result directory or `.zip` file containing the seed/sample subdirectories, or AF3 Server output files |
| `-o`, `--output-directory` | Directory to write the compressed result to (created if missing) |
| `--overwrite` | Overwrite existing output in the output directory |
| `--verify` | Check the compressed output against the original files |
| `--delete` | Delete the original result files after a successful export. The input JSON (`*_data.json` or `*_job_request.json`) is kept |

Examples:

```bash
foldkit export -i tutorial_example/ensemble_result -o tutorial_example/ensemble_result_h5
foldkit export -i tutorial_example/ensemble_result -o tutorial_example/ensemble_result_h5 --verify
foldkit export -i tutorial_example/ensemble_result -o tutorial_example/ensemble_result_h5 --verify --delete
```

> **Warning:** `--delete` removes the original result files. Use it together with `--verify`, and avoid it on the first run over a new dataset.

To export many results in parallel, run `foldkit export` once per result directory from a Slurm job array, GNU `parallel`, or a shell loop. The [tutorial](https://jonlevi.github.io/foldkit/tutorial_cli.html) includes a Slurm example.

## Python API

### Load an exported result

```python
import foldkit

result_obj = foldkit.load("tutorial_example/ensemble_result_h5")
```

`foldkit.load` reads `{job_name}.h5` and the `*_model.cif.zst` files from the same directory. If the directory contains more than one `.h5` file, pass `job_name=`.

Each metric has two methods:

- `get_all_<metric>`: one value per ensemble member (seed/sample pair)
- `get_ensemble_<metric>`: one value aggregated across all members

### Inspect the ensemble

```pycon
>>> result_obj.chains
['A', 'B', 'M', 'P']

>>> result_obj.members  # (seed, sample) pairs
[(1, 0), (1, 1), (1, 2), (1, 3), ...]

>>> result_obj.get_top_ranked_member()
(1, 0)

>>> result_obj.af3_ranking_scores  # ranking score of every member
{'seed-1_sample-0': ..., 'seed-1_sample-1': ..., ...}
```

### Compute metrics

```pycon
>>> result_obj.get_all_ptm()  # global pTM for each member
{'seed-1_sample-0': ..., 'seed-1_sample-1': ..., ...}

>>> result_obj.get_all_plddt("P")  # mean pLDDT over chain P, per member
{'seed-1_sample-0': ..., 'seed-1_sample-1': ..., ...}

>>> result_obj.get_ensemble_plddt("P")  # mean across members
...

>>> result_obj.get_ensemble_plddt("P", ensemble_agg=np.max)  # max over members
...

>>> result_obj.get_ensemble_ipae(chain1="B", chain2="P", agg=np.min, ensemble_agg=np.min) # min over matrix, min over members
...

>>> result_obj.get_ensemble_ipsae(chain1="B", chain2="P", ensemble_agg=np.max)
...
```

> **Note:** `ipsae` follows the definition from [IPSAE](https://github.com/DunbrackLab/IPSAE). It reads the `.cif.zst` structure files, so they must be in the same directory as the `.h5` file.

### Choose aggregations

Two aggregation functions control how values are collapsed:

- `agg`: aggregates the values *within* one member, for example the entries of the B–P interface PAE block.
- `ensemble_agg`: aggregates *across* members (seeds and samples).

Both default to the mean. This takes the maximum PAE entry within each member's B–P block, then averages across the ensemble:

```pycon
>>> result_obj.get_ensemble_ipae(chain1="B", chain2="P", agg=max)
...
```

### Restrict metrics to a subsequence

Residue-level metrics (``plddt``, ``pae``, ``ipae``, ``contact_probs``) can be restricted to a subsequence of a chain, like the CDR3 of the alpha chain for example:

```pycon
>>> result_obj.get_ensemble_plddt(chain="A", subsequence="CAMRGDSSYKLIF")
np.float32(94.70572)
>>> result_obj.get_ensemble_ipae(chain1="A", subsequence1="CAMRGDSSYKLIF",chain2="P")
np.float32(2.671077)
>>> result_obj.get_ensemble_ipae(chain1="A", subsequence1="CAMRGDSSYKLIF",chain2="P",subsequence2="GPD")
np.float32(2.3644872)
```
A subsequence must occur **exactly once** in its chain. If it occurs more than once, foldkit raises a `ValueError` that explains how to continue.

### Use a repeated subsequence

To use a subsequence that occurs more than once, pass its token indices instead. `get_subchain_tokens` returns the tokens for a chosen occurrence (`subchain_num` is 1-indexed):

```pycon
>>> b_tokens = result_obj.get_subchain_tokens("B", "CAAS")
>>> p_tokens = result_obj.get_subchain_tokens("P", "NLV", subchain_num=2)

>>> result_obj.get_ensemble_ipae(tokens1=b_tokens, tokens2=p_tokens)
...
```

Pair metrics take either chains or tokens, not both. For `plddt`, pass atom indices with `atoms=` instead of `tokens=`.

### Available metrics

Each metric is available as `get_all_<metric>` and `get_ensemble_<metric>`.

| Metric | Description | Restrict with |
| --- | --- | --- |
| `plddt` | Per-atom pLDDT | `chain`, `atoms`, `subsequence` |
| `pae` | Predicted aligned error | `chain`, `tokens`, `subsequence` |
| `ipae` | Interface PAE between two chains | `chain1`/`chain2`, `tokens1`/`tokens2`, `subsequence1`/`subsequence2` |
| `ptm` | Global or per-chain pTM | `chain` |
| `iptm` | Global or per-chain-pair ipTM | `chain1`/`chain2` |
| `contact_probs` | Contact probabilities between two chains | `chain1`/`chain2`, `tokens1`/`tokens2`, `subsequence1`/`subsequence2` |
| `ipsae` | ipSAE, see [IPSAE](https://github.com/DunbrackLab/IPSAE) | `chain1`/`chain2`, `pae_cutoff`, `d0` |


## Contributing

Always contribute on a feature branch, starting from a clean pull of `main`:

```bash
git checkout -b <descriptive name>
```

Make your changes, then format and test:

```bash
black .
pip install -e ".[dev]"
PYTHONPATH=src python -m pytest tests/ -q
```

### Build the documentation

The documentation is built with Sphinx and deployed from `main` on merge.

1. Build locally to check it:

   ```bash
   cd docs
   make html
   cd ..
   ```

2. Commit and push your branch:

   ```bash
   git add .
   git commit -m "Update docs"
   git push -u origin <branch name>
   ```

   If the remote branch already exists, use `git push`.

3. Open a pull request, review it, and merge.

4. Check the Actions tab to confirm the post-merge deployment succeeded.

### Build and publish the package

From a fresh pull of `main` with the version number updated:

```bash
python -m build
```

To publish to PyPI:

```bash
pip install --upgrade build twine
python -m build
twine check dist/*
twine upload dist/* -u __token__ -p <API TOKEN>
```
## Manuscript
Source code for the manuscript LATEX can be found in `manuscript/`