CLI tutorial
======================
This tutorial covers basic usage of FoldKit's **command-line interface
(CLI)** for exporting AlphaFold3 results.

The FoldKit CLI has one command, ``export``. It detects whether the input is a
local AF3 result or an AF3 Server result and exports it accordingly.

.. code-block:: console

    $ foldkit export -h

Paste the output of ``foldkit export -h`` here after the help text changes, so
the line wrapping matches your terminal.

Examples:

.. code-block:: console

    $ foldkit export -i tutorial_example/ensemble_result -o tutorial_example/ensemble_result_h5
    $ foldkit export -i tutorial_example/ensemble_result -o tutorial_example/ensemble_result_h5 --verify
    $ foldkit export -i tutorial_example/ensemble_result -o tutorial_example/ensemble_result_h5 --verify --delete

.. warning::

   ``--delete`` removes the original result files. Use it together with
   ``--verify``, and avoid it on the first run over a new dataset. Any inputs not saved in the h5 or cif files (like the input
   JSON ``*_data.json`` or ``*_job_request.json``) are kept.

Batch export of many results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The CLI exports one result at a time. To export many, run it once per
directory from a job array or any other parallelisation tool. Here is an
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

Edit ``<partition>``, ``top_dir`` and ``out_dir``. Create the ``logs``
directory first, then submit one array task per result directory:

.. code-block:: console

    $ mkdir -p logs
    $ sbatch --array=1-$(ls -1 /path/to/results | wc -l) export.sh

.. tip::

   Add a concurrency limit to the array range (for example
   ``--array=1-100%20``) to limit how many tasks run at once. Set ``--mem``
   from the peak memory of a test export of one of your results. Check failed
   tasks with ``sacct -j <jobid> --format=JobID,State,MaxRSS,Elapsed``.

The same pattern works on other schedulers (LSF job arrays, GNU ``parallel``,
or a shell loop): call ``foldkit export`` once per input directory.