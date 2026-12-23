Tutorial
========

This tutorial covers basic usage of FoldKit, including the **command-line
interface (CLI)** for exporting AlphaFold3 results and the **Python API** for
analyzing them.

CLI tutorial
------------

The FoldKit CLI has one command, ``export``. It infers the AF3 output type
(local package version or webserver) automatically and exports accordingly.

.. code-block:: console

    $ foldkit export -h
    usage: foldkit export [-h] -i INPUT_DIRECTORY -o OUTPUT_DIRECTORY
                          [--overwrite] [--verify] [--delete]

    Export one AlphaFold3 result directory (all seeds and samples) into
    compressed format: confidences are merged into a single confidences.h5,
    and each model .cif is compressed with zstd.

    options:
      -h, --help            show this help message and exit
      -i, --input-directory INPUT_DIRECTORY
                            AF3 result directory (or .zip) containing the
                            seed/sample subdirectories, or the webserver
                            output files.
      -o, --output-directory OUTPUT_DIRECTORY
                            Directory to write the compressed result to
                            (created if missing).
      --overwrite           Overwrite existing output in the output directory.
      --verify              Verify the compressed output against the original
                            files.
      --delete              Delete the original files after a successful
                            export. Note: the copy of the input data.json may
                            be deleted permanently.

Examples:

.. code-block:: console

    $ foldkit export -i tutorial_example/ensemble_result -o tutorial_example/ensemble_result_h5
    $ foldkit export -i tutorial_example/ensemble_result -o tutorial_example/ensemble_result_h5 --verify
    $ foldkit export -i tutorial_example/ensemble_result -o tutorial_example/ensemble_result_h5 --verify --delete

.. warning::

   ``--delete`` permanently removes the original files. Use it together with
   ``--verify``, and avoid it on the first run over a new dataset.

Batch export of many results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The CLI exports one result at a time. To export many, run it once per
directory from a job array (or any other parallelization tool). Here is an
example Slurm script, saved as ``export.sh``:

.. code-block:: bash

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

Edit ``<partition>``, ``top_dir`` and ``out_dir``, then submit one array task
per result directory:

.. code-block:: console

    $ mkdir -p logs
    $ sbatch --array=1-$(ls -1 /path/to/results | wc -l) export.sh

.. tip::

   Add ``%20`` to the array range (e.g. ``--array=1-100%20``) to limit how many
   tasks run at once. Set ``--mem`` from the peak memory of a test export of
   one of your results. Check failed tasks with
   ``sacct -j <jobid> --format=JobID,State,MaxRSS,Elapsed``.

The same pattern works on other schedulers (e.g. LSF job arrays, GNU
``parallel``, or a plain shell loop): call ``foldkit export`` once per input
directory.

Python API usage
----------------

Load a compressed result
~~~~~~~~~~~~~~~~~~~~~~~~

First, export your results with the CLI as shown above. For example, a TCR
complex with four chains ``["A", "B", "M", "P"]`` (TCR alpha, TCR beta, MHC
alpha, peptide) is stored in ``tutorial_example/ensemble_result_h5`` (see
``tutorial_example`` in the repo).

Load it:

.. code-block:: python

    import foldkit

    result_obj = foldkit.load("tutorial_example/ensemble_result_h5")

The returned object exposes the confidence metadata and can compute statistics
for each member of the ensemble (one member per seed/sample pair), or
aggregated over the whole ensemble. For each metric there are two methods:

- ``get_all_<metric>``: one value per ensemble member
- ``get_ensemble_<metric>``: a single value aggregated across members

Inspecting the ensemble:

.. code-block:: pycon

    >>> result_obj.chains
    ['A', 'B', 'M', 'P']

    >>> result_obj.members  # (seed, sample) pairs
    [(1, 0), (1, 1), (1, 2), (1, 3), ...]

    >>> result_obj.get_top_ranked_member()
    (1, 0)

    >>> result_obj.af3_ranking_scores  # ranking score of every member
    {'seed-1_sample-0': np.float64(0.8945341059820476),
     'seed-1_sample-1': np.float64(0.8887886611031466), ...}

Computing metrics:

.. code-block:: pycon

    >>> result_obj.get_all_ptm()  # global pTM for each member
    {'seed-1_sample-0': np.float32(0.81), 'seed-1_sample-1': np.float32(0.8), ...}

    >>> result_obj.get_all_plddt("P")  # mean pLDDT over the peptide chain, per member
    {'seed-1_sample-0': np.float32(95.34653),
     'seed-1_sample-1': np.float32(95.32768), ...}

    >>> result_obj.get_ensemble_plddt("P")  # mean of the values above
    np.float32(95.310776)

    >>> result_obj.get_ensemble_plddt("P", ensemble_agg=max)  # best member
    np.float32(95.4584)

    >>> result_obj.get_ensemble_ipae(chain1="B", chain2="P", agg=min, ensemble_agg=max)
    np.float32(1.4)

    >>> result_obj.get_ensemble_ipsae(chain1="B", chain2="P", ensemble_agg=max)
    np.float64(0.3052008280575055)

.. note::

   ``ipsae`` follows the definition from
   `IPSAE <https://github.com/DunbrackLab/IPSAE>`_.

Choosing aggregations
~~~~~~~~~~~~~~~~~~~~~

Two different aggregation functions control how values are collapsed:

- ``agg``: how to aggregate the values *within* one member (for example, the
  entries of a chain-pair PAE submatrix).
- ``ensemble_agg``: how to aggregate *across* ensemble members (seeds and
  samples).

Both default to the mean. For example, this takes the maximum PAE entry within
each member's B-P submatrix, then averages over the ensemble:

.. code-block:: pycon

    >>> result_obj.get_ensemble_ipae(chain1="B", chain2="P", agg=max)

Available metrics
~~~~~~~~~~~~~~~~~

Each metric below is available as ``get_all_<metric>`` and
``get_ensemble_<metric>``.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Metric
     - Description
   * - ``plddt``
     - Per-atom pLDDT, optionally restricted to a chain or atoms
   * - ``pae``
     - Predicted aligned error, optionally restricted to a chain or tokens
   * - ``ipae``
     - Interface PAE between two chains (or two token lists)
   * - ``ptm``
     - Global or per-chain pTM
   * - ``iptm``
     - Global or per-chain-pair ipTM
   * - ``contact_probs``
     - Contact probabilities between two chains (or two token lists)
   * - ``ipsae``
     - ipSAE (see `IPSAE <https://github.com/DunbrackLab/IPSAE>`_)