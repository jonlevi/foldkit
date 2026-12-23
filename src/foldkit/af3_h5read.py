from __future__ import annotations

from itertools import groupby, pairwise
from pathlib import Path
from typing import Any

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
from numpy.typing import NDArray

AA: dict[str, str] = {
    "ALA": "A",
    "CYS": "C",
    "ASP": "D",
    "GLU": "E",
    "PHE": "F",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LYS": "K",
    "LEU": "L",
    "MET": "M",
    "ASN": "N",
    "PRO": "P",
    "GLN": "Q",
    "ARG": "R",
    "SER": "S",
    "THR": "T",
    "VAL": "V",
    "TRP": "W",
    "TYR": "Y",
}
RNA: dict[str, str] = {"A": "A", "C": "C", "G": "G", "U": "U"}
DNA: dict[str, str] = {"DA": "A", "DC": "C", "DG": "G", "DT": "T"}


def convert(x: list[str]) -> str:
    """Convert residue names to a one-letter sequence, or '' if not recognized."""
    assert isinstance(x, list)
    if len(x) == 0:
        return ""
    for table in (AA, RNA, DNA):
        if set(x) <= table.keys():
            return "".join(table[i] for i in x)
    return ""


class AF3H5:
    path: Path
    name: str
    seeds: tuple[int, ...]
    samples: tuple[int, ...]
    sequences: tuple[str, ...]
    chain_ids: tuple[str, ...]
    S: int
    D: int
    C: int
    A: int
    T: int

    def __init__(self, path: str | Path, verify: bool = False) -> None:
        if isinstance(path, str):
            path = Path(path)
        assert isinstance(path, Path), type(path)
        assert path.is_file(), path
        assert h5py.is_hdf5(path), path
        self.path = path

        if verify:
            self.verify()

        # sequences
        vs = zip(
            self.get("label_asym_id"),
            self.get("label_entity_id"),
            self.get("label_seq_id"),
            self.get("auth_seq_id"),
        )
        # One entry per residue, e.g. (('A', 1, 1, 1), 'MET')
        keys = [k for k, _ in groupby(zip(vs, self.get("label_comp_id")))]
        assert all(k1 != k2 for (k1, _), (k2, _) in pairwise(keys))
        residues = {
            str(k[0]): [v for _, v in g]
            for k, g in groupby(keys, key=lambda r: r[0][:2])
        }
        np.testing.assert_array_equal(
            np.array(list(residues.keys())), self.get("chain_ids"), strict=True
        )
        types = self.get("type").tolist()
        assert len(residues) == len(types)
        self.sequences = tuple(
            convert(residues[c]) if t == "polymer" else ""
            for c, t in zip(self.get("chain_ids"), types)
        )

        token_chain_ids = self.get("token_chain_ids")
        token_res_ids = self.get("token_res_ids")
        for c, s in zip(self.get("chain_ids").tolist(), self.sequences):
            if len(s) > 0:
                assert np.sum(token_chain_ids == c) == len(s)
                np.testing.assert_array_equal(
                    token_res_ids[token_chain_ids == c],
                    np.arange(1, len(s) + 1, 1, dtype=np.uint16),
                    strict=True,
                )

        self.name = self.get("job_name")
        self.seeds = tuple(self.get("seeds").tolist())
        self.samples = tuple(self.get("samples").tolist())
        self.chain_ids = tuple(self.get("chain_ids").tolist())
        self.S = self.get("seeds").size
        self.D = self.get("samples").size
        self.C = self.get("chain_ids").size
        self.A = self.get("atom_chain_ids").size
        self.T = self.get("token_chain_ids").size

    def __str__(self) -> str:
        return "\n".join(
            [
                f"   path: {self.path}",
                f"   name: {self.name}",
                f"  seeds: {self.S} {self.seeds}",
                f"samples: {self.D} {self.samples}",
                f" chains: {self.C} {self.chain_ids}",
                f"  atoms: {self.A}",
                f" tokens: {self.T}",
            ]
        )

    def verify(self) -> None:
        def unique_idx(x: NDArray[Any]) -> NDArray[np.intp]:
            return np.sort(np.unique(x, return_index=True)[1])

        def assert_contiguous(x: NDArray[Any]) -> None:
            assert np.unique(x).size == np.sum(x[:-1] != x[1:]) + 1
            np.testing.assert_array_equal(
                self.get("chain_ids"), x[unique_idx(x)], strict=True
            )

        # data.json
        assert self.get("seeds").ndim == 1
        assert self.get("samples").ndim == 1
        assert self.get("seeds").size == np.unique(self.get("seeds")).size
        assert self.get("samples").size == np.unique(self.get("samples")).size

        # model.cif
        assert self.get("type").ndim == 1
        assert self.get("type").shape == self.get("chain_ids").shape
        for key in (
            "group_PDB",
            "type_symbol",
            "label_atom_id",
            "label_comp_id",
            "label_asym_id",
            "label_entity_id",
            "label_seq_id",
            "auth_seq_id",
        ):
            assert self.get(key).ndim == 1
            assert self.get(key).shape == self.get("atom_chain_ids").shape

        label_asym_id = self.get("label_asym_id")
        label_seq_id = self.get("label_seq_id")
        auth_seq_id = self.get("auth_seq_id")
        for c, t in zip(self.get("chain_ids"), self.get("type")):
            mask = label_asym_id == c
            if t == "polymer":
                np.testing.assert_array_equal(label_seq_id[mask], auth_seq_id[mask])
            elif t in ("non-polymer", "branched"):
                np.testing.assert_array_equal(label_seq_id[mask], 0)
            else:
                assert False, t

        np.testing.assert_array_equal(
            label_asym_id, self.get("atom_chain_ids"), strict=True
        )
        assert list(dict.fromkeys(label_asym_id)) == self.get("chain_ids").tolist()
        assert_contiguous(label_asym_id)
        label_entity_id = self.get("label_entity_id")
        np.testing.assert_array_equal(
            label_entity_id[unique_idx(label_entity_id)],
            np.arange(1, self.get("chain_ids").size + 1, 1, dtype=np.uint16),
            strict=True,
        )

        # confidences.json
        assert self.get("atom_chain_ids").ndim == 1
        assert self.get("token_chain_ids").ndim == 1
        assert self.get("token_res_ids").ndim == 1
        assert self.get("token_chain_ids").shape == self.get("token_res_ids").shape
        assert_contiguous(self.get("atom_chain_ids"))
        assert_contiguous(self.get("token_chain_ids"))

        contact_probs = self.get("contact_probs")
        np.testing.assert_array_equal(
            contact_probs, contact_probs.swapaxes(2, 3), strict=True
        )
        np.testing.assert_array_equal(contact_probs.diagonal(axis1=2, axis2=3), 1)

        token_chain_ids = self.get("token_chain_ids")
        token_res_ids = self.get("token_res_ids")
        np.testing.assert_array_equal(token_res_ids[unique_idx(token_chain_ids)], 1)

        # summary_confidences.json
        assert self.get("chain_ids").ndim == 1
        assert self.get("chain_ids").size == np.unique(self.get("chain_ids")).size
        np.testing.assert_array_equal(
            np.diagonal(self.get("chain_pair_iptm"), axis1=2, axis2=3),
            self.get("chain_ptm"),
            strict=True,
        )
        np.testing.assert_array_equal(
            self.get("chain_pair_iptm").swapaxes(2, 3),
            self.get("chain_pair_iptm"),
            strict=True,
        )

    def chain2seq(self, chain_id: str) -> str:
        assert chain_id in self.chain_ids, f"{chain_id} in {self.chain_ids}"
        chain_idx = self.chain_ids.index(chain_id)
        assert self.get("type").tolist()[chain_idx] == "polymer"
        return self.sequences[chain_idx]

    def subseq2tm(self, chain_id: str, subseq: str) -> NDArray[np.bool_]:
        """Token mask for a subsequence that occurs exactly once in a chain."""
        seq = self.chain2seq(chain_id)
        assert seq.count(subseq) == 1, f"{seq.count(subseq)} == 1"
        assert len(seq) == len(subseq) + seq.index(subseq) + seq[::-1].index(
            subseq[::-1]
        )
        seq_idx = seq.index(subseq) + 1

        m1 = self.get("token_chain_ids") == chain_id
        m2 = np.isin(
            self.get("token_res_ids"),
            np.arange(seq_idx, seq_idx + len(subseq), 1, dtype=np.uint16),
        )
        return m1 & m2

    def tm2am(self, tm: NDArray[np.bool_]) -> NDArray[np.bool_]:
        """Expand a token mask to an atom mask."""
        assert tm.shape == (self.T,), tm.shape
        assert tm.dtype == "bool", tm.dtype

        label_id = np.stack(
            [
                self.get("label_asym_id"),
                self.get("label_entity_id"),
                self.get("label_seq_id"),
                self.get("auth_seq_id"),
            ]
        )
        assert label_id.shape == (4, self.A)
        assert np.unique(label_id, axis=1).shape[1] == self.T

        label_token = np.insert(
            np.cumsum((label_id[:, 1:] != label_id[:, :-1]).any(axis=0)), 0, 0
        )
        np.testing.assert_array_equal(
            self.get("token_chain_ids")[label_token], self.get("label_asym_id")
        )
        np.testing.assert_array_equal(
            self.get("token_res_ids")[label_token], self.get("label_seq_id")
        )
        assert label_token[-1] + 1 == self.T

        am = np.isin(label_token, np.where(tm))
        assert am.shape == (self.A,), f"{am.shape}"
        assert am.dtype == "bool", f"{am.dtype}"
        return am

    def get(
        self,
        key: str,
        seed: int | str | None = None,
        sample: int | str | None = None,
    ) -> Any:
        """Read a dataset. Scalar strings come back as str, everything else as arrays."""
        assert isinstance(key, str)
        seed_idx: slice | int = (
            slice(None) if (seed is None) else self.seeds.index(int(seed))
        )
        sample_idx: slice | int = (
            slice(None) if (sample is None) else self.samples.index(int(sample))
        )

        with h5py.File(self.path, "r") as h:
            value = h[key]
            if value.dtype == "O":
                assert value.ndim == 0
                return value.astype("T")[()]
            elif value.dtype.kind == "S":
                assert value.ndim == 1
                return value[:].astype("U")
            elif value.ndim == 1:
                return value[:]
            elif key == "contact_probs":
                v = value[seed_idx].round(2)
                if sample is None:
                    return np.repeat(
                        np.expand_dims(v, axis=-3), self.get("samples").size, axis=-3
                    )
                else:
                    return v
            elif key == "atom_plddts":
                return value[seed_idx, sample_idx].round(2)
            elif key == "pae":
                return value[seed_idx, sample_idx].round(1)
            else:
                return value[seed_idx, sample_idx]
