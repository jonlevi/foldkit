"""
foldkit.af3_ensemble
Core object for an ensemble of multiple AlphaFold3 results, with the same sequence but varying seeds/samples

Features:
- Load an ensemble from the compressed .h5 backend ({job_name}.h5 + model .cif.zst).
- Interface for global and local confidence metrics (including ipSAE) per
  member, and for aggregation of results across the ensemble
- Residue-level metrics (pae, ipae, contact probs, plddt) can be restricted to a
  subsequence of a chain, e.g. subsequence='CAAS'
"""

import io
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import zstandard as zstd

from .ipsae import ipsae, read_pdb
from .af3_h5read import AF3H5

Member = tuple[int, int]  # (seed, sample)


def member_key(seed: int, sample: int) -> str:
    return f"seed-{int(seed)}_sample-{int(sample)}"


class AF3Ensemble:

    def __init__(self):
        self.h5: Optional[AF3H5] = None
        self.seeds: list[int] = []
        self.samples: list[int] = []
        self.size: int = 0
        self.chains: list[str] = []
        self.af3_ranking_scores: dict[str, float] = dict()

        # Shared across all members (the sequence is the same)
        self.residue_chain_ids: Optional[np.ndarray] = None
        self.atom_chain_ids: Optional[np.ndarray] = None

        # Metadata
        self.h5_path: Optional[Path] = None
        self.cif_dir: Optional[Path] = None

    # ------------------------------------------------------------------
    # Construction / loading
    # ------------------------------------------------------------------

    def _build_from_h5(self, h5: AF3H5, cif_dir: Optional[Path] = None):
        self.h5 = h5
        self.h5_path = h5.path
        self.cif_dir = Path(cif_dir) if cif_dir is not None else h5.path.parent

        self.seeds = [int(s) for s in h5.seeds]
        self.samples = [int(d) for d in h5.samples]
        self.size = h5.S * h5.D

        # Order matches the chain axis of chain_ptm / chain_pair_iptm
        self.chains = [str(c) for c in h5.chain_ids]
        self.residue_chain_ids = h5.get("token_chain_ids")
        self.atom_chain_ids = h5.get("atom_chain_ids")

        scores = h5.get("ranking_score")  # (S, D)
        self.af3_ranking_scores = {
            member_key(s, d): (scores[i, j])
            for i, s in enumerate(self.seeds)
            for j, d in enumerate(self.samples)
        }

    @property
    def members(self) -> list[Member]:
        """All (seed, sample) pairs in the ensemble, seed-major."""
        return [(s, d) for s in self.seeds for d in self.samples]

    def _read(self, key: str, seed: int, sample: int) -> np.ndarray:
        """Read one (seed, sample) slice of `key` from the h5."""
        return self.h5.get(key, seed, sample)

    def _cif_path(self, seed: int, sample: int) -> Path:
        stem = f"{self.h5.name}_seed-{seed}_sample-{sample}_model.cif"
        for candidate in (self.cif_dir / f"{stem}.zst", self.cif_dir / stem):
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f"Structure for seed={seed}, sample={sample} not found in {self.cif_dir} "
            f"(looked for {stem}.zst and {stem})"
        )

    def _structure(self, seed: int, sample: int) -> tuple[np.ndarray, np.ndarray]:
        """(residues, chains) from the model .cif."""
        path = self._cif_path(int(seed), int(sample))
        if path.suffix == ".zst":
            text = zstd.decompress(path.read_bytes()).decode("utf-8")
            # TODO: verify `read_pdb` accepts a StringIO. If it needs a real file
            # handle, write `text` to a NamedTemporaryFile and pass that instead.
            residues, _, _, chains = read_pdb(io.StringIO(text), "cif")
        else:
            with open(path, "r") as f:
                residues, _, _, chains = read_pdb(f, "cif")
        return residues, chains

    # ------------------------------------------------------------------
    # Member access
    # ------------------------------------------------------------------

    def _validate_member(self, seed: int, sample: int) -> Member:
        seed, sample = int(seed), int(sample)
        if seed not in self.seeds:
            raise ValueError(f"Seed {seed} not in ensemble (seeds: {self.seeds})")
        if sample not in self.samples:
            raise ValueError(
                f"Sample {sample} not in ensemble (samples: {self.samples})"
            )
        return seed, sample

    def get_top_ranked_member(self) -> Member:
        """(seed, sample) of the member with the highest ranking_score."""
        top = max(self.af3_ranking_scores, key=self.af3_ranking_scores.get)
        for seed, sample in self.members:
            if member_key(seed, sample) == top:
                return seed, sample
        raise RuntimeError("Unreachable: top-ranked key not among members")

    # ------------------------------------------------------------------
    # Shared validation / indexing helpers
    # ------------------------------------------------------------------

    def _validate_chain(self, chain: str) -> None:
        """Raise ValueError if `chain` isn't a known chain."""
        if chain not in self.chains:
            raise ValueError(f"Chain {chain} not in {self.chains}")

    def _chain_residue_indices(self, chain: str) -> list[int]:
        """Residue (token) indices belonging to `chain`."""
        self._validate_chain(chain)
        return [int(idx) for idx in np.where(self.residue_chain_ids == chain)[0]]

    def _chain_atom_indices(self, chain: str) -> list[int]:
        """Atom indices belonging to `chain`."""
        self._validate_chain(chain)
        return [int(idx) for idx in np.where(self.atom_chain_ids == chain)[0]]

    def _unique_subsequence_mask(self, chain: str, subsequence: str) -> np.ndarray:
        """
        Token mask of `subsequence` within `chain`. The subsequence must occur
        exactly once; otherwise raise a ValueError with the workaround.
        """
        self._validate_chain(chain)
        n = self.h5.chain2seq(chain).count(subsequence)
        if n == 0:
            raise ValueError(f"Subsequence {subsequence!r} not found in chain {chain}")
        if n > 1:
            raise ValueError(
                f"Subsequence {subsequence!r} occurs {n} times in chain {chain}, but "
                "subsequence lookup needs exactly one occurrence. To use a repeated "
                "subsequence, pass its token indices directly with `tokens` "
                "(`tokens1` / `tokens2` for pair metrics), or with `atoms` for plddt. "
                "For example, get_subchain_tokens(chain, subsequence, subchain_num=n) "
                "returns the tokens of the nth occurrence."
            )
        return self.h5.subseq2tm(chain, subsequence)

    def _subsequence_tokens(self, chain: str, subsequence: str) -> list[int]:
        """Residue (token) indices of `subsequence` within `chain`."""
        mask = self._unique_subsequence_mask(chain, subsequence)
        return [int(idx) for idx in np.where(mask)[0]]

    def _subsequence_atoms(self, chain: str, subsequence: str) -> list[int]:
        """Atom indices of `subsequence` within `chain` (same uniqueness rule)."""
        mask = self._unique_subsequence_mask(chain, subsequence)
        return [int(idx) for idx in np.where(self.h5.tm2am(mask))[0]]

    def _pick_tokens(
        self,
        chain: Optional[str],
        tokens: Optional[list[int]],
        subsequence: Optional[str],
    ) -> dict:
        """
        Resolve chain / tokens / subsequence for a single-chain token metric
        (pae). Returns kwargs for the per-member method.
        """
        if subsequence is None:
            return {"chain": chain, "tokens": tokens}
        if chain is None:
            raise ValueError("`subsequence` requires `chain`")
        if tokens is not None:
            raise ValueError("Cannot provide both `subsequence` and `tokens`")
        return {"chain": None, "tokens": self._subsequence_tokens(chain, subsequence)}

    def _pick_atoms(
        self,
        chain: Optional[str],
        atoms: Optional[list[int]],
        subsequence: Optional[str],
    ) -> dict:
        """
        Resolve chain / atoms / subsequence for a single-chain atom metric
        (plddt). Returns kwargs for the per-member method.
        """
        if subsequence is None:
            return {"chain": chain, "atoms": atoms}
        if chain is None:
            raise ValueError("`subsequence` requires `chain`")
        if atoms is not None:
            raise ValueError("Cannot provide both `subsequence` and `atoms`")
        return {"chain": None, "atoms": self._subsequence_atoms(chain, subsequence)}

    def _pick_pair(
        self,
        chain1: Optional[str],
        chain2: Optional[str],
        tokens1: Optional[list[int]],
        tokens2: Optional[list[int]],
        subsequence1: Optional[str],
        subsequence2: Optional[str],
    ) -> dict:
        """
        Resolve a pair selection for ipae / contact probs. Each side is either
        a whole chain, a subsequence of a chain, or an explicit token list.
        Returns kwargs for the per-member method.
        """
        if subsequence1 is None and subsequence2 is None:
            return {
                "chain1": chain1,
                "chain2": chain2,
                "tokens1": tokens1,
                "tokens2": tokens2,
            }
        if tokens1 is not None or tokens2 is not None:
            raise ValueError("Cannot provide both `subsequence` and `tokens`")
        if chain1 is None or chain2 is None:
            raise ValueError("`subsequence1`/`subsequence2` require chain1 and chain2")

        side1 = (
            self._subsequence_tokens(chain1, subsequence1)
            if subsequence1 is not None
            else self._chain_residue_indices(chain1)
        )
        side2 = (
            self._subsequence_tokens(chain2, subsequence2)
            if subsequence2 is not None
            else self._chain_residue_indices(chain2)
        )
        return {"chain1": None, "chain2": None, "tokens1": side1, "tokens2": side2}

    def _validate_pair_selector(
        self,
        chain1: Optional[str],
        chain2: Optional[str],
        tokens1: Optional[list[int]],
        tokens2: Optional[list[int]],
    ) -> tuple[str, tuple]:
        """
        Validate the chain1/chain2 vs. tokens1/tokens2 arguments shared by
        `get_all_ipae` and `get_all_contact_probs`, and report which selector is active.

        Returns
        -------
        ("chains", (chain1, chain2)) or ("tokens", (tokens1, tokens2))

        Raises
        ------
        ValueError
            If neither pair is fully specified, both pairs are specified, or
            only one member of a pair is given.
        """
        both_chains = chain1 is not None and chain2 is not None
        one_chain_only = (chain1 is not None) != (chain2 is not None)
        both_tokens = tokens1 is not None and tokens2 is not None
        one_token_only = (tokens1 is not None) != (tokens2 is not None)

        if one_chain_only:
            raise ValueError("Must provide both chains for chain-based aggregation")
        if one_token_only:
            raise ValueError(
                "Must provide both tokens lists for token-based aggregation"
            )
        if not both_chains and not both_tokens:
            raise ValueError(
                "Must provide either chain1 and chain2, or tokens1 and tokens2"
            )
        if both_chains and both_tokens:
            raise ValueError(
                "Cannot provide both `chain` and `tokens` at the same time."
            )

        if both_chains:
            self._validate_chain(chain1)
            self._validate_chain(chain2)
            return "chains", (chain1, chain2)
        return "tokens", (tokens1, tokens2)

    def _pairwise_submatrices(
        self, matrix: np.ndarray, mode: str, selector: tuple
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Extract the two off-diagonal blocks of `matrix` between a pair of
        chains or a pair of token lists (shared by ipae and contact probs).
        """
        if mode == "chains":
            chain1, chain2 = selector
            residues_1 = self._chain_residue_indices(chain1)
            residues_2 = self._chain_residue_indices(chain2)
            sub1 = matrix[
                residues_1[0] : residues_1[-1] + 1, residues_2[0] : residues_2[-1] + 1
            ]
            sub2 = matrix[
                residues_2[0] : residues_2[-1] + 1, residues_1[0] : residues_1[-1] + 1
            ]
        else:  # mode == "tokens"
            tokens1, tokens2 = selector
            sub1 = matrix[np.ix_(tokens1, tokens2)]
            sub2 = matrix[np.ix_(tokens2, tokens1)]
        return sub1, sub2

    # ------------------------------------------------------------------
    # Sequence helpers (shared across members)
    # ------------------------------------------------------------------

    def get_chain_seq(self, chain: str) -> str:
        """
        Return protein, DNA, or RNA sequence in one-letter code of specified chain.

        Parameters
        ----------
        chain : str
            ID for protein, DNA, or RNA chain

        Returns
        -------
        str
            amino acid or nucleotide sequence

        Raises
        ------
        ValueError
            If `chain` is not protein, DNA, or RNA, or contains residues
            without a one-letter code (e.g. modified residues)
        """
        self._validate_chain(chain)
        # AF3H5 stores "" for non-polymers and unrecognized residues
        seq = self.h5.sequences[self.chains.index(chain)]
        if not seq:
            raise ValueError(f"No one-letter sequence available for chain {chain}")
        return seq

    def get_subchain_tokens(
        self, chain: str, subchain_seq: str, subchain_num: int = 1
    ) -> list[int]:
        """
        Return protein, DNA, or RNA sequence tokens.

        Parameters
        ----------
        chain : str
            ID for protein, DNA, or RNA chain

        subchain_seq : str
            Subchain protein or nucleotide sequence for specified chain ID in one-letter code of specified chain

        subchain_num : int, default=1
            If subchain sequence is repeated, specify which instance to return (1-indexed). Default is first instance.
        Returns
        -------
        list[int]
           Token IDs corresponding to subchain residues.

        Raises
        ------
        ValueError
            If the requested instance of `subchain_seq` is not in the chain
        """
        chain_seq = self.get_chain_seq(chain)
        if not subchain_seq or subchain_num < 1:
            raise ValueError("Need a non-empty subchain_seq and subchain_num >= 1")

        start = chain_seq.find(subchain_seq)
        for _ in range(subchain_num - 1):
            if start < 0:
                break
            start = chain_seq.find(subchain_seq, start + 1)
        if start < 0:
            raise ValueError(
                f"{subchain_seq} not found in chain {chain} (instance {subchain_num})"
            )

        return self._chain_residue_indices(chain)[start : start + len(subchain_seq)]

    # ------------------------------------------------------------------
    # Per-member metrics (private). Each takes (seed, sample, ...) and returns a float.
    # ------------------------------------------------------------------

    def _ptm(self, seed: int, sample: int, chain: Optional[str] = None) -> float:
        if chain is None:
            return self._read("ptm", seed, sample)
        self._validate_chain(chain)
        return self._read("chain_ptm", seed, sample)[self.chains.index(chain)]

    def _iptm(
        self,
        seed: int,
        sample: int,
        chain1: Optional[str] = None,
        chain2: Optional[str] = None,
    ) -> float:
        if chain1 is None and chain2 is None:
            return self._read("iptm", seed, sample)
        if chain1 is None or chain2 is None:
            raise ValueError("Must provide both chains for chain-based aggregation")

        self._validate_chain(chain1)
        self._validate_chain(chain2)
        i = self.chains.index(chain1)
        j = self.chains.index(chain2)
        return self._read("chain_pair_iptm", seed, sample)[i][j]

    def _pae_from_matrix(
        self,
        pae: np.ndarray,
        chain: Optional[str] = None,
        tokens: Optional[list[int]] = None,
        agg: Callable[[np.ndarray], float] = np.mean,
    ) -> float:
        """
        Aggregate one (tokens x tokens) PAE matrix over a chain, a list of
        tokens, or the whole matrix.
        """
        if chain is not None and tokens is not None:
            raise ValueError(
                "Cannot provide both `chain` and `tokens` at the same time."
            )

        if chain is not None:
            residues = self._chain_residue_indices(chain)
            sub_pae = pae[
                residues[0] : residues[-1] + 1, residues[0] : residues[-1] + 1
            ]
        elif tokens is not None:
            sub_pae = pae[np.ix_(tokens, tokens)]
        else:
            sub_pae = pae

        # ravel so aggregations like max/min work on the flattened submatrix
        return agg(sub_pae.ravel())

    def _ipae_from_matrix(
        self,
        pae: np.ndarray,
        mode: str,
        selector: tuple,
        agg: Callable[[np.ndarray], float] = np.mean,
    ) -> float:
        """
        Aggregate the two off-diagonal interface blocks of one PAE matrix.
        """
        sub1, sub2 = self._pairwise_submatrices(pae, mode, selector)
        return agg(np.concatenate((sub1, sub2), axis=None))

    def _pae_all(
        self,
        chain: Optional[str] = None,
        tokens: Optional[list[int]] = None,
        agg: Callable[[np.ndarray], float] = np.mean,
    ) -> dict[str, float]:
        """
        pae for every member. The full pae array is read from the h5 once,
        then each member's matrix is aggregated in memory.
        """
        pae_all = self.h5.get("pae")  # (S, D, T, T), decompressed once
        return {
            member_key(seed, sample): self._pae_from_matrix(
                pae_all[i, j], chain=chain, tokens=tokens, agg=agg
            )
            for i, seed in enumerate(self.seeds)
            for j, sample in enumerate(self.samples)
        }

    def _ipae_all(
        self,
        chain1: Optional[str] = None,
        chain2: Optional[str] = None,
        tokens1: Optional[list[int]] = None,
        tokens2: Optional[list[int]] = None,
        agg: Callable[[np.ndarray], float] = np.mean,
    ) -> dict[str, float]:
        """
        ipae for every member. The full pae array is read from the h5 once,
        then each member's interface is aggregated in memory.
        """
        mode, selector = self._validate_pair_selector(chain1, chain2, tokens1, tokens2)
        pae_all = self.h5.get("pae")  # (S, D, T, T), decompressed once
        return {
            member_key(seed, sample): self._ipae_from_matrix(
                pae_all[i, j], mode, selector, agg=agg
            )
            for i, seed in enumerate(self.seeds)
            for j, sample in enumerate(self.samples)
        }

    def _contact_probs(
        self,
        seed: int,
        sample: int,
        chain1: Optional[str] = None,
        chain2: Optional[str] = None,
        tokens1: Optional[list[int]] = None,
        tokens2: Optional[list[int]] = None,
        agg: Callable[[np.ndarray], float] = np.mean,
    ) -> float:
        mode, selector = self._validate_pair_selector(chain1, chain2, tokens1, tokens2)
        sub1, sub2 = self._pairwise_submatrices(
            self._read("contact_probs", seed, sample), mode, selector
        )
        return agg(np.concatenate((sub1, sub2), axis=None))

    def _plddt(
        self,
        seed: int,
        sample: int,
        chain: Optional[str] = None,
        atoms: Optional[list[int]] = None,
        agg: Callable[[np.ndarray], float] = np.mean,
    ) -> float:
        if chain is not None and atoms is not None:
            raise ValueError(
                "Cannot provide both `chain` and `atoms` at the same time."
            )

        if chain is not None:
            atoms = self._chain_atom_indices(chain)

        plddt = self._read("atom_plddts", seed, sample)
        sub_plddt = plddt if atoms is None else plddt[atoms]
        return agg(sub_plddt)

    def _ipsae(
        self,
        seed: int,
        sample: int,
        chain1: str,
        chain2: str,
        pae_cutoff: float = 10,
        d0="d0res",
    ) -> float:
        residues, cif_chains = self._structure(seed, sample)

        cif_chains_unique = pd.unique(cif_chains)
        assert (
            chain1 in cif_chains_unique
        ), f"{chain1} not found in .cif chains: {cif_chains_unique}"
        assert (
            chain2 in cif_chains_unique
        ), f"{chain2} not found in .cif chains: {cif_chains_unique}"
        assert chain1 != chain2, "ipSAE is undefined for the case chain1==chain2"
        d0_values = ["d0res", "d0dom", "d0chn"]
        assert d0 in d0_values, f"Invalid d0 value {d0}. Valid choices are: {d0_values}"

        ipsae_dict = ipsae(
            residues=residues,
            chains=cif_chains,
            pae_matrix=self._read("pae", seed, sample),
            pae_cutoff=pae_cutoff,
        )
        ipsae_df = ipsae_dict.get(f"ipsae_{d0}")
        return ipsae_df.loc[chain1, chain2]

    # ------------------------------------------------------------------
    # Ensemble helpers
    # ------------------------------------------------------------------

    def _get_all(self, metric: Callable[..., float], **kwargs) -> dict[str, float]:
        """
        Evaluate a per-member metric on every (seed, sample) in the ensemble
        and collect the results into a dict keyed by "seed-X_sample-Y".

        Parameters
        ----------
        metric : callable
            Per-member method with signature `(seed, sample, **kwargs) -> float`
            (e.g. `self._ptm`).
        **kwargs
            Forwarded to `metric`.

        Returns
        -------
        dict[str, float]
            One value per member of the ensemble.
        """
        return {
            member_key(seed, sample): metric(seed, sample, **kwargs)
            for seed, sample in self.members
        }

    def _get_ensemble(
        self,
        metric: Callable[..., float],
        ensemble_agg: Callable[[np.ndarray], float] = np.mean,
        **kwargs,
    ) -> float:
        """
        Evaluate a per-member metric on every member and aggregate the
        resulting values with `ensemble_agg`.

        Parameters
        ----------
        metric : callable
            Per-member method with signature `(seed, sample, **kwargs) -> float`.
        ensemble_agg : callable, default=np.mean
            Aggregation function to apply across the ensemble of values.
        **kwargs
            Forwarded to `metric`.

        Returns
        -------
        float
            Ensemble-aggregated score.
        """
        values = np.array(list(self._get_all(metric, **kwargs).values()))
        return ensemble_agg(values)

    # ------------------------------------------------------------------
    # ptm
    # ------------------------------------------------------------------

    def get_all_ptm(self, chain: Optional[str] = None) -> dict[str, float]:
        """
        Return the ptm score.

        Parameters
        ----------
        chain : str, optional
            If provided, computes the ptm for this specific chain.
            If None, returns the global score across all chains in the structure.

        Returns
        -------
        dict[str, float]
            ptm scores for each member of the ensemble.

        Raises
        ------
        ValueError
            If `chain` is invalid based on the data
        """
        return self._get_all(self._ptm, chain=chain)

    def get_ensemble_ptm(
        self,
        chain: Optional[str] = None,
        ensemble_agg: Callable[[np.ndarray], float] = np.mean,
    ) -> float:
        """
        Return the ensemble aggregated ptm score.

        Parameters
        ----------
        chain : str, optional
            If provided, computes the ptm for this specific chain.
            If None, returns the global score across all chains in the structure.
        ensemble_agg : callable, default=np.mean
            Aggregation function to apply to the ensemble of values.

        Returns
        -------
        float
            ensemble aggregated ptm score.

        Raises
        ------
        ValueError
            If `chain` is invalid based on the data
        """
        return self._get_ensemble(self._ptm, ensemble_agg=ensemble_agg, chain=chain)

    # ------------------------------------------------------------------
    # iptm
    # ------------------------------------------------------------------

    def get_all_iptm(
        self, chain1: Optional[str] = None, chain2: Optional[str] = None
    ) -> dict[str, float]:
        """
        Return the interchain ptm (iptm) score for all members of the ensemble.

        Parameters
        ----------
        chain1, chain2 : str, optional
            If provided, computes the iptm for this specific pair of chains.
            Otherwise, returns the global iptm score for all pairs of chains

        Returns
        -------
        dict[str, float]
            iptm scores for each member of the ensemble.

        Raises
        ------
        ValueError
            If `chain1` or `chain2` is invalid based on the data
        """
        return self._get_all(self._iptm, chain1=chain1, chain2=chain2)

    def get_ensemble_iptm(
        self,
        chain1: Optional[str] = None,
        chain2: Optional[str] = None,
        ensemble_agg: Callable[[np.ndarray], float] = np.mean,
    ) -> float:
        """
        Return the ensemble aggregated interchain ptm (iptm) score.

        Parameters
        ----------
        chain1, chain2 : str, optional
            If provided, computes the iptm for this specific pair of chains.
            Otherwise, returns the global iptm score for all pairs of chains
        ensemble_agg : callable, default=np.mean
            Aggregation function to apply to the ensemble of values.

        Returns
        -------
        float
            ensemble aggregated iptm score.

        Raises
        ------
        ValueError
            If `chain` is invalid based on the data
        """
        return self._get_ensemble(
            self._iptm, ensemble_agg=ensemble_agg, chain1=chain1, chain2=chain2
        )

    # ------------------------------------------------------------------
    # pae
    # ------------------------------------------------------------------

    def get_all_pae(
        self,
        chain: Optional[str] = None,
        tokens: Optional[list[int]] = None,
        subsequence: Optional[str] = None,
        agg: Callable[[np.ndarray], float] = np.mean,
    ) -> dict[str, float]:
        """
        Return the pae (predicted alignment error) score.

        The full PAE array is decompressed from the h5 once for the whole call,
        and held in memory while the members are aggregated.

        Parameters
        ----------
        chain : str, optional
            If provided, computes the pae for this specific chain.
            If None, returns the score across all tokens (residues) in the structure.
        tokens : list[int], optional
            If provided, computes the pae for specific tokens.
            If None, returns the score across all tokens (residues) in the structure.
            Cannot be used in combination with "chain"
        subsequence : str, optional
            If provided, computes the pae for this subsequence of `chain`.
            Requires `chain`; the subsequence must occur exactly once in it.
            Cannot be used in combination with `tokens`.
        agg : callable, default=np.mean
            Aggregation function to apply to the selected values.

        Returns
        -------
        dict[str, float]
            Full ensemble of pae scores, aggregated across PAE matrix.

        Raises
        ------
        ValueError
            If both `chain` and `tokens` are provided, or if either argument is invalid based on the data
        """
        selector = self._pick_tokens(chain, tokens, subsequence)
        return self._pae_all(agg=agg, **selector)

    def get_ensemble_pae(
        self,
        chain: Optional[str] = None,
        tokens: Optional[list[int]] = None,
        subsequence: Optional[str] = None,
        agg: Callable[[np.ndarray], float] = np.mean,
        ensemble_agg: Callable[[np.ndarray], float] = np.mean,
    ) -> float:
        """
        Return the ensemble-aggregated pae (predicted alignment error) score.

        The full PAE array is decompressed from the h5 once for the whole call,
        and held in memory while the members are aggregated.

        Parameters
        ----------
        chain : str, optional
            If provided, computes the pae for this specific chain.
            If None, returns the score across all tokens (residues) in the structure.
        tokens : list[int], optional
            If provided, computes the pae for specific tokens.
            If None, returns the score across all tokens (residues) in the structure.
            Cannot be used in combination with "chain"
        subsequence : str, optional
            If provided, computes the pae for this subsequence of `chain`.
            Requires `chain`; the subsequence must occur exactly once in it.
            Cannot be used in combination with `tokens`.
        agg : callable, default=np.mean
            Aggregation function to apply to the selected values.
        ensemble_agg : callable, default=np.mean
            Aggregation function to apply to the ensemble of values.

        Returns
        -------
        float
            Ensemble aggregated pae score, aggregated across PAE matrix per
            structure and then aggregated across ensemble.

        Raises
        ------
        ValueError
            If both `chain` and `tokens` are provided, or if either argument is invalid based on the data
        """
        selector = self._pick_tokens(chain, tokens, subsequence)
        values = np.array(list(self._pae_all(agg=agg, **selector).values()))
        return ensemble_agg(values)

    # ------------------------------------------------------------------
    # ipae
    # ------------------------------------------------------------------

    def get_all_ipae(
        self,
        chain1: Optional[str] = None,
        chain2: Optional[str] = None,
        tokens1: Optional[list[int]] = None,
        tokens2: Optional[list[int]] = None,
        subsequence1: Optional[str] = None,
        subsequence2: Optional[str] = None,
        agg: Callable[[np.ndarray], float] = np.mean,
    ) -> dict[str, float]:
        """
        Return the interface pae (predicted alignment error) score.

        The full PAE array is decompressed from the h5 once for the whole call,
        and held in memory while the members are aggregated.

        Parameters
        ----------
        chain1, chain2 : str, optional
            If provided, computes the ipae for this specific pair of chains.
            Only optional if `tokens1` and `tokens2` are provided
        tokens1, tokens2 : list[int], optional
            If provided, computes the ipae for this specific pair of token lists.
            Only optional if `chain1` and `chain2` are provided
        subsequence1, subsequence2 : str, optional
            If provided, restricts the corresponding side to this subsequence of
            `chain1` / `chain2`. Each must occur exactly once in its chain. A side
            without a subsequence uses its whole chain. Requires `chain1` and `chain2`.
        agg : callable, default=np.mean
            Aggregation function to apply to the selected values.

        Returns
        -------
        dict[str, float]
            Aggregated ipae score for each structure in the ensemble.

        Raises
        ------
        ValueError
            If neither `chain` and `tokens` are provided, both are provided, or if either argument is invalid based on the data
        """
        selector = self._pick_pair(
            chain1, chain2, tokens1, tokens2, subsequence1, subsequence2
        )
        return self._ipae_all(agg=agg, **selector)

    def get_ensemble_ipae(
        self,
        chain1: Optional[str] = None,
        chain2: Optional[str] = None,
        tokens1: Optional[list[int]] = None,
        tokens2: Optional[list[int]] = None,
        subsequence1: Optional[str] = None,
        subsequence2: Optional[str] = None,
        agg: Callable[[np.ndarray], float] = np.mean,
        ensemble_agg: Callable[[np.ndarray], float] = np.mean,
    ) -> float:
        """
        Return the ensemble aggregated interface pae (predicted alignment error) score.

        The full PAE array is decompressed from the h5 once for the whole call,
        and held in memory while the members are aggregated.

        Parameters
        ----------
        chain1, chain2 : str, optional
            If provided, computes the ipae for this specific pair of chains.
            Only optional if `tokens1` and `tokens2` are provided
        tokens1, tokens2 : list[int], optional
            If provided, computes the ipae for this specific pair of token lists.
            Only optional if `chain1` and `chain2` are provided
        subsequence1, subsequence2 : str, optional
            If provided, restricts the corresponding side to this subsequence of
            `chain1` / `chain2`. Each must occur exactly once in its chain. A side
            without a subsequence uses its whole chain. Requires `chain1` and `chain2`.
        agg : callable, default=np.mean
            Aggregation function to apply to the selected values.
        ensemble_agg : callable, default=np.mean
            Aggregation function to apply to the ensemble of values.

        Returns
        -------
        float
            Ensemble aggregated ipae score.

        Raises
        ------
        ValueError
            If neither `chain` and `tokens` are provided, both are provided, or if either argument is invalid based on the data
        """
        selector = self._pick_pair(
            chain1, chain2, tokens1, tokens2, subsequence1, subsequence2
        )
        values = np.array(list(self._ipae_all(agg=agg, **selector).values()))
        return ensemble_agg(values)

    # ------------------------------------------------------------------
    # ipsae
    # ------------------------------------------------------------------

    def get_all_ipsae(
        self, chain1: str, chain2: str, pae_cutoff: float = 10, d0="d0res"
    ) -> dict[str, float]:
        """
        Return the ipsae score for all members of the ensemble.

        Parameters
        ----------
        chain1, chain2 : str
            Computes the ipsae for this specific pair of chains.
            Note that the score is asymmetric so the order of chains matters.
        pae_cutoff : float, default=10
            PAE cutoff (in Angstroms) passed through to the ipSAE calculation.
        d0: str, default=d0res
            d0 used for calculation. Options are:
            d0res: d0 determined by number of residues in 2nd chain with PAE<cutoff
            d0chn: sum of chain lengths
            d0dom: d0 = total number of residues in both chains with any interchain PAE<cutoff
        Returns
        -------
        dict[str, float]
            ipsae scores for each member of the ensemble.

        Raises
        ------
        ValueError
            If `chain1` or `chain2` is invalid based on the data
        """
        return self._get_all(
            self._ipsae, chain1=chain1, chain2=chain2, pae_cutoff=pae_cutoff, d0=d0
        )

    def get_ensemble_ipsae(
        self,
        chain1: str,
        chain2: str,
        pae_cutoff: float = 10,
        d0="d0res",
        ensemble_agg: Callable[[np.ndarray], float] = np.mean,
    ) -> float:
        """
        Return the ensemble aggregated ipsae score.

        Parameters
        ----------
        chain1, chain2 : str
            Computes the ipsae for this specific pair of chains.
        pae_cutoff : float, default=10
            PAE cutoff (in Angstroms) passed through to the ipSAE calculation.
        d0: str, default=d0res
            d0 used for calculation. Options are:
            d0res: d0 determined by number of residues in 2nd chain with PAE<cutoff
            d0chn: sum of chain lengths
            d0dom: d0 = total number of residues in both chains with any interchain PAE<cutoff
        ensemble_agg : callable, default=np.mean
            Aggregation function to apply to the ensemble of values.

        Returns
        -------
        float
            ensemble aggregated ipsae score.

        Raises
        ------
        ValueError
            If `chain` is invalid based on the data
        """
        return self._get_ensemble(
            self._ipsae,
            ensemble_agg=ensemble_agg,
            chain1=chain1,
            chain2=chain2,
            pae_cutoff=pae_cutoff,
            d0=d0,
        )

    # ------------------------------------------------------------------
    # contact probabilities
    # ------------------------------------------------------------------

    def get_all_contact_probs(
        self,
        chain1: Optional[str] = None,
        chain2: Optional[str] = None,
        tokens1: Optional[list[int]] = None,
        tokens2: Optional[list[int]] = None,
        subsequence1: Optional[str] = None,
        subsequence2: Optional[str] = None,
        agg: Callable[[np.ndarray], float] = np.mean,
    ) -> dict[str, float]:
        """
        Return the contact probs score for each structure in the ensemble.

        Parameters
        ----------
        chain1, chain2 : str, optional
            If provided, computes the contact probs for this specific pair of chains.
            Only optional if `tokens1` and `tokens2` are provided
        tokens1, tokens2 : list[int], optional
            If provided, computes the contact probs for this specific pair of token lists.
            Only optional if `chain1` and `chain2` are provided
        subsequence1, subsequence2 : str, optional
            If provided, restricts the corresponding side to this subsequence of
            `chain1` / `chain2`. Each must occur exactly once in its chain. A side
            without a subsequence uses its whole chain. Requires `chain1` and `chain2`.
        agg : callable, default=np.mean
            Aggregation function to apply to the selected values.

        Returns
        -------
        dict[str, float]
            Contact probs score for each member of the ensemble.

        Raises
        ------
        ValueError
            If neither `chain` and `tokens` are provided, both are provided, or if either argument is invalid based on the data
        """
        selector = self._pick_pair(
            chain1, chain2, tokens1, tokens2, subsequence1, subsequence2
        )
        return self._get_all(self._contact_probs, agg=agg, **selector)

    def get_ensemble_contact_probs(
        self,
        chain1: Optional[str] = None,
        chain2: Optional[str] = None,
        tokens1: Optional[list[int]] = None,
        tokens2: Optional[list[int]] = None,
        subsequence1: Optional[str] = None,
        subsequence2: Optional[str] = None,
        agg: Callable[[np.ndarray], float] = np.mean,
        ensemble_agg: Callable[[np.ndarray], float] = np.mean,
    ) -> float:
        """
        Return the contact probs score aggregated over the ensemble.

        Parameters
        ----------
        chain1, chain2 : str, optional
            If provided, computes the contact probs for this specific pair of chains.
            Only optional if `tokens1` and `tokens2` are provided
        tokens1, tokens2 : list[int], optional
            If provided, computes the contact probs for this specific pair of token lists.
            Only optional if `chain1` and `chain2` are provided
        subsequence1, subsequence2 : str, optional
            If provided, restricts the corresponding side to this subsequence of
            `chain1` / `chain2`. Each must occur exactly once in its chain. A side
            without a subsequence uses its whole chain. Requires `chain1` and `chain2`.
        agg : callable, default=np.mean
            Aggregation function to apply to the selected values.
        ensemble_agg : callable, default=np.mean
            Aggregation function to apply to the ensemble of values.

        Returns
        -------
        float
            Contact probs score aggregated across the ensemble.

        Raises
        ------
        ValueError
            If neither `chain` and `tokens` are provided, both are provided, or if either argument is invalid based on the data
        """
        selector = self._pick_pair(
            chain1, chain2, tokens1, tokens2, subsequence1, subsequence2
        )
        return self._get_ensemble(
            self._contact_probs,
            ensemble_agg=ensemble_agg,
            agg=agg,
            **selector,
        )

    # ------------------------------------------------------------------
    # plddt
    # ------------------------------------------------------------------

    def get_all_plddt(
        self,
        chain: Optional[str] = None,
        atoms: Optional[list[int]] = None,
        subsequence: Optional[str] = None,
        agg: Callable[[np.ndarray], float] = np.mean,
    ) -> dict[str, float]:
        """
        Return the plddt score for all structures in the ensemble.

        Parameters
        ----------
        chain : str, optional
            If provided, computes the plddt for this specific chain.
            If None, returns the score across all atoms in the structure.
        atoms : list[int], optional
            If provided, computes the plddt for specific atoms.
            If None, returns the score across all atoms in the structure.
            Cannot be used in combination with "chain"
        subsequence : str, optional
            If provided, computes the plddt for this subsequence of `chain`.
            Requires `chain`; the subsequence must occur exactly once in it.
            Cannot be used in combination with `atoms`.
        agg : callable, default=np.mean
            Aggregation function to apply to the selected values.

        Returns
        -------
        dict[str, float]
            per structure plddt score.

        Raises
        ------
        ValueError
            If both `chain` and `atoms` are provided, or if either argument is invalid based on the data
        """
        selector = self._pick_atoms(chain, atoms, subsequence)
        return self._get_all(self._plddt, agg=agg, **selector)

    def get_ensemble_plddt(
        self,
        chain: Optional[str] = None,
        atoms: Optional[list[int]] = None,
        subsequence: Optional[str] = None,
        agg: Callable[[np.ndarray], float] = np.mean,
        ensemble_agg: Callable[[np.ndarray], float] = np.mean,
    ) -> float:
        """
        Return the ensemble-aggregated plddt score.

        Parameters
        ----------
        chain : str, optional
            If provided, computes the plddt for this specific chain.
            If None, returns the score across all atoms in the structure.
        atoms : list[int], optional
            If provided, computes the plddt for specific atoms.
            If None, returns the score across all atoms in the structure.
            Cannot be used in combination with "chain"
        subsequence : str, optional
            If provided, computes the plddt for this subsequence of `chain`.
            Requires `chain`; the subsequence must occur exactly once in it.
            Cannot be used in combination with `atoms`.
        agg : callable, default=np.mean
            Aggregation function to apply to the selected values.
        ensemble_agg : callable, default=np.mean
            Aggregation function to apply to the ensemble of values.

        Returns
        -------
        float
            Aggregated plddt score.

        Raises
        ------
        ValueError
            If both `chain` and `atoms` are provided, or if either argument is invalid based on the data
        """
        selector = self._pick_atoms(chain, atoms, subsequence)
        return self._get_ensemble(
            self._plddt, ensemble_agg=ensemble_agg, agg=agg, **selector
        )

    # ------------------------------------------------------------------
    # Object Creation Factory Methods
    # ------------------------------------------------------------------

    @staticmethod
    def from_h5(
        h5_path: str | Path,
        cif_dir: Optional[str | Path] = None,
    ) -> "AF3Ensemble":
        """
        Build an AF3Ensemble from a {job_name}.h5 file. Every (seed, sample)
        stored in the file becomes a member of the ensemble.

        Parameters
        ----------
        h5_path : str | Path
            Path to the .h5 produced by the compression script.
        cif_dir : str | Path, optional
            Directory holding the "{job_name}_seed-{seed}_sample-{sample}_model.cif.zst"
            files. Defaults to the h5's directory. Structures are loaded lazily,
            so a missing .cif only raises when ipSAE needs it.
        """
        h5 = AF3H5(h5_path)
        new_ensemble = AF3Ensemble()
        new_ensemble._build_from_h5(h5=h5, cif_dir=cif_dir)
        return new_ensemble


def load(result_dir: str | Path, job_name: Optional[str] = None) -> "AF3Ensemble":
    """
    Generate an AF3Ensemble from a directory holding `{job_name}.h5` and the
    compressed `*_model.cif.zst` files (the output of the compression script).

    Parameters
    ----------
        result_dir: path to directory storing results.
        job_name: which job to load. Only needed if the directory holds more
            than one .h5 file.
    Returns
    -------
    AF3Ensemble
        loaded AF3Ensemble
    """
    result_dir = Path(result_dir)
    if not result_dir.is_dir():
        raise FileNotFoundError(
            f"Result directory not found: {result_dir} does not exist or is not a directory"
        )

    if job_name is not None:
        h5_path = result_dir / f"{job_name}.h5"
        if not h5_path.is_file():
            raise FileNotFoundError(f"Expected {h5_path} to exist")
    else:
        h5_paths = sorted(result_dir.glob("*.h5"))
        if not h5_paths:
            raise FileNotFoundError(f"No .h5 file found in {result_dir}")
        if len(h5_paths) > 1:
            names = [p.stem for p in h5_paths]
            raise ValueError(
                f"Multiple .h5 files in {result_dir}, pass job_name: {names}"
            )
        (h5_path,) = h5_paths

    return AF3Ensemble.from_h5(h5_path, cif_dir=result_dir)
