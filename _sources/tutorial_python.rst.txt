Python API Tutorial
======================

This tutorial covers basic usage of FoldKit's **Python API** for analyzing and extracting exported results
them.

Load an exported result
~~~~~~~~~~~~~~~~~~~~~~~

Export your results with the CLI first, as shown above. The example TCR
complex has four chains, ``A`` (TCR alpha), ``B`` (TCR beta), ``M`` (MHC
alpha) and ``P`` (peptide). Its exported result is in
``tutorial_example/ensemble_result_h5``.

.. code-block:: pycon

    import foldkit

    result_obj = foldkit.load("tutorial_example/ensemble_result_h5")

``foldkit.load`` reads ``{job_name}.h5`` and the ``*_model.cif.zst`` files in
the same directory. If the directory contains more than one ``.h5`` file, pass
``job_name=``.

Each metric has two methods:

- ``get_all_<metric>``: one value per ensemble member (seed/sample pair)
- ``get_ensemble_<metric>``: one value aggregated across all members

Inspecting the ensemble
~~~~~~~~~~~~~~~~~~~~~~~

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

    >>> result_obj.get_all_plddt("P")  # mean pLDDT over chain P, per member
    {'seed-1_sample-0': np.float32(95.34653),
     'seed-1_sample-1': np.float32(95.32768), ...}

    >>> result_obj.get_ensemble_plddt("P")  # mean across members
    np.float32(95.310776)

    >>> result_obj.get_ensemble_plddt("P", ensemble_agg=np.max)  # max across members
    np.float32(95.4584)

    >>> result_obj.get_ensemble_ipae(chain1="B", chain2="P", agg=np.min, ensemble_agg=np.max)
    np.float32(1.4)

    >>> result_obj.get_ensemble_ipsae(chain1="B", chain2="P", ensemble_agg=np.max)
    np.float64(0.3052008280575055)

.. note::

   ``ipsae`` follows the definition from
   `IPSAE <https://github.com/DunbrackLab/IPSAE>`_.

Choosing aggregations
~~~~~~~~~~~~~~~~~~~~~

Two different aggregation functions control how values are collapsed:

- ``agg``: aggregates the values *within* one member, for example the entries
  of the B–P interface PAE block.
- ``ensemble_agg``: aggregates *across* ensemble members (seeds and
  samples).

Both default to the mean. For example, this takes the maximum PAE entry within
each member's B-P submatrix, then averages over the ensemble:

.. code-block:: pycon

    >>> result_obj.get_ensemble_ipae(chain1="B", chain2="P", agg=np.max)


Restricting metrics to a subsequence
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Residue-level metrics (``plddt``, ``pae``, ``ipae``, ``contact_probs``) can be
restricted to a subsequence of a chain, like the CDR3 of the alpha chain for example:

.. code-block:: pycon

  >>> result_obj.get_ensemble_plddt(chain="A", subsequence="CAMRGDSSYKLIF")
  np.float32(94.70572)  

  >>> result_obj.get_ensemble_ipae(chain1="A", subsequence1="CAMRGDSSYKLIF",chain2="P")
  np.float32(2.671077)

  >>> result_obj.get_ensemble_ipae(chain1="A", subsequence1="CAMRGDSSYKLIF",chain2="P",subsequence2="GPD")
  np.float32(2.3644872)

A subsequence must occur **exactly once** in its chain. If it occurs more than
once, FoldKit raises a ``ValueError`` that explains how to continue.

Using a repeated subsequence
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To use a subsequence that occurs more than once, pass its token indices
instead. ``get_subchain_tokens`` returns the tokens for a chosen occurrence
(``subchain_num`` is 1-indexed):

.. code-block:: pycon

    >>> b_tokens = result_obj.get_subchain_tokens("B", "CAAS")
    >>> p_tokens = result_obj.get_subchain_tokens("P", "NLV", subchain_num=2)

    >>> result_obj.get_ensemble_ipae(tokens1=b_tokens, tokens2=p_tokens)
    ...

Pair metrics take either chains or tokens, not both. For ``plddt``, pass atom
indices with ``atoms=`` instead of ``tokens=``.

Available metrics
~~~~~~~~~~~~~~~~~

Each metric is available as ``get_all_<metric>`` and ``get_ensemble_<metric>``.

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Metric
     - Description
     - Restrict with
   * - ``plddt``
     - Per-atom pLDDT
     - ``chain``, ``atoms``, ``subsequence``
   * - ``pae``
     - Predicted aligned error
     - ``chain``, ``tokens``, ``subsequence``
   * - ``ipae``
     - Interface PAE between two chains
     - ``chain1``/``chain2``, ``tokens1``/``tokens2``, ``subsequence1``/``subsequence2``
   * - ``ptm``
     - Global or per-chain pTM
     - ``chain``
   * - ``iptm``
     - Global or per-chain-pair ipTM
     - ``chain1``/``chain2``
   * - ``contact_probs``
     - Contact probabilities between two chains
     - ``chain1``/``chain2``, ``tokens1``/``tokens2``, ``subsequence1``/``subsequence2``
   * - ``ipsae``
     - ipSAE (see `IPSAE <https://github.com/DunbrackLab/IPSAE>`_)
     - ``chain1``/``chain2``, ``pae_cutoff``, ``d0``