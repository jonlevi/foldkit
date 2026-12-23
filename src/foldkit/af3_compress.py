from __future__ import annotations

import gc
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Any, Callable

import gemmi
import h5py
import hdf5plugin
import numpy as np
import pandas as pd
import zstandard as zstd
from numpy.typing import NDArray

PathLike = Path | zipfile.Path


def sha256(file: PathLike) -> NDArray[Any]:
    with file.open("rb") as f:
        hexdigest = hashlib.file_digest(f, "sha256").hexdigest()
    return np.array(hexdigest, dtype="T")


DKEYS: list[str] = [
    "input_name",
    "job_name",
    "output_name",
    "dialect",
    "version",
    "seeds",
    "samples",
    "sha256",
]
AKEYS: list[str] = [
    "type",
    "group_PDB",
    "type_symbol",
    "label_atom_id",
    "label_comp_id",
    "label_asym_id",
    "label_entity_id",
    "label_seq_id",
    "auth_seq_id",
]
CKEYS: list[str] = [
    "atom_chain_ids",
    "atom_plddts",
    "contact_probs",
    "pae",
    "token_chain_ids",
    "token_res_ids",
]
SKEYS: list[str] = [
    "chain_ids",
    "chain_iptm",
    "chain_pair_iptm",
    "chain_pair_pae_min",
    "chain_ptm",
    "fraction_disordered",
    "has_clash",
    "iptm",
    "ptm",
    "ranking_score",
]
KEYS: list[str] = DKEYS + AKEYS + CKEYS + SKEYS


class Root:
    root: PathLike
    name: str
    server: bool
    zipfile: bool
    data_path: PathLike | None
    seeds: list[int]
    samples: list[int]
    v302: bool
    ranking_scores_path: PathLike

    def __init__(self, root: str | Path) -> None:
        if isinstance(root, str):
            root = Path(root)
        assert isinstance(root, Path)

        # Directory, .zip, or directory inside a .zip
        root_: PathLike = root
        posix = root.as_posix()
        if root.suffix.lower() == ".zip":
            assert root.is_file()
            assert zipfile.is_zipfile(root)
            root_ = zipfile.Path(root)
            self.zipfile = True
        elif ".zip/" in posix.lower():
            assert posix.lower().count(".zip/") == 1
            i = posix.lower().index(".zip/") + len(".zip")
            ziproot = Path(posix[:i])
            assert ziproot.is_file()
            assert zipfile.is_zipfile(ziproot)
            root_ = zipfile.Path(ziproot, at=posix[i + 1 :] + "/")
            assert root_.exists()
            self.zipfile = True
        else:
            self.zipfile = False
        assert root_.is_dir()

        assert any(
            f.is_file() for f in root_.glob("*.json")
        ), "Cannot access *.json: No such file"
        self.root = root_  # .resolve(strict=True)

        # Name
        suffixes = (
            "_job_request.json",
            "_data.json",
            "_model.cif",
            "_summary_confidences.json",
        )
        (self.name,) = {
            g.name.removesuffix(s) for s in suffixes for g in self.root.glob("*" + s)
        }

        # Server or package?
        server_data_path = self.root / f"{self.name}_job_request.json"
        package_data_path = self.root / f"{self.name}_data.json"
        assert not (server_data_path.is_file() and package_data_path.is_file())
        if server_data_path.is_file():
            self.server = True
            self.data_path = server_data_path
            self.name = self.name.removeprefix("fold_")
        elif package_data_path.is_file():
            self.server = False
            self.data_path = package_data_path
        else:
            self.server = False
            self.data_path = None
        print(f"Job name: {self.name}")
        print(f"Server: {self.server}")

        # Seeds, Samples
        if self.server:
            modelSeeds = json.loads(self.data_path.read_text())[0]["modelSeeds"]
            assert type(modelSeeds) == list
            assert len(modelSeeds) == 1
            self.seeds = [int(modelSeeds[0])]
            self.samples = [0, 1, 2, 3, 4]
        else:
            all_matches = [
                re.match(r"^seed-(\d+)_sample-(\d+)$", f.name) for f in root_.iterdir()
            ]
            matches = [m for m in all_matches if m is not None]
            assert (
                len(matches) > 0
            ), r"Cannot access ^seed-(\d+)_sample-(\d+)$: No such directory"
            self.seeds = sorted({int(m.group(1)) for m in matches})
            self.samples = sorted({int(m.group(2)) for m in matches})
            assert len(matches) == len(self.seeds) * len(self.samples)
        assert len(self.seeds) > 0
        assert len(self.samples) > 0
        print(f"Seeds: {self.seeds}")
        print(f"Samples: {self.samples}")

        # ranking_scores.csv
        if not self.server:
            bef302 = self.root / "ranking_scores.csv"
            aft302 = self.root / f"{self.name}_ranking_scores.csv"
            assert not (bef302.is_file() and aft302.is_file())
            if bef302.is_file():
                self.v302 = False
                self.ranking_scores_path = bef302
            elif aft302.is_file():
                self.v302 = True
                self.ranking_scores_path = aft302
            else:
                sys.exit(
                    f"Cannot access '{bef302}': No such file\n"
                    f"Cannot access '{aft302}': No such file"
                )

        # model.cif, confidences.json, summary_confidences.json
        if self.server:
            for file in ("model.cif", "full_data.json", "summary_confidences.json"):
                assert self.apply(file, lambda x: x.is_file()).all()
        else:
            for file in ("model.cif", "confidences.json", "summary_confidences.json"):
                assert self.apply(file, lambda x: x.is_file()).all()

    def get_data(self) -> dict[str, NDArray[Any]]:
        data: dict[str, NDArray[Any]] = {
            "input_name": np.array("", dtype="T"),
            "job_name": np.array(self.name, dtype="T"),
            "output_name": np.array(self.root.name.removesuffix(".zip"), dtype="T"),
            "dialect": np.array("", dtype="T"),
            "version": np.array("", dtype="T"),
            "seeds": np.array(self.seeds, dtype=np.int64),
            "samples": np.array(self.samples, dtype=np.int64),
            "sha256": np.array("", dtype="T"),
        }

        if self.data_path is not None:
            dj = json.loads(self.data_path.read_text())

            if self.server:
                assert type(dj) == list
                assert len(dj) == 1
                dj = dj[0]

            assert type(dj) == dict

            data["input_name"] = np.array(dj["name"], dtype="T")
            data["dialect"] = np.array(dj["dialect"], dtype="T")
            data["version"] = np.array(dj["version"], dtype="T")
            data["sha256"] = sha256(self.data_path)

        return data

    def get_ranking_scores(self) -> NDArray[Any]:
        with self.ranking_scores_path.open("rb") as f:
            df = pd.read_csv(f)
        df = df.pivot(index="seed", columns="sample", values="ranking_score")
        df = df.reindex(index=self.seeds, columns=self.samples)
        assert df.notna().all().all()
        return df.to_numpy()

    def get_path(self, seed: int, sample: int, file: str | None) -> PathLike:
        if self.server:
            assert file is not None
            f = Path(file)
            return self.root / f"fold_{self.name}_{f.stem}_{sample}{f.suffix}"
        else:
            p = self.root / f"seed-{seed}_sample-{sample}"
            if file is None:
                return p
            elif self.v302:
                return p / f"{self.name}_seed-{seed}_sample-{sample}_{file}"
            else:
                return p / file

    def apply(
        self,
        file: str | None,
        func: Callable[..., Any],
        zst: Path | None = None,
    ) -> NDArray[np.object_]:
        grid = [
            [
                func(
                    self.get_path(e, a, file),
                    *(
                        [zst / f"{self.name}_seed-{e}_sample-{a}_{file}.zst"]
                        if zst
                        else []
                    ),
                )
                for a in self.samples
            ]
            for e in self.seeds
        ]
        return np.array(grid, dtype=object)

    def verify(self, OROOT: Path) -> None:

        # .cif
        assert self.apply(
            "model.cif",
            lambda f1, f2: f1.read_bytes() == zstd.decompress(f2.read_bytes()),
            OROOT,
        ).all()

        # .h5
        from .af3_h5read import AF3H5

        h5 = AF3H5(OROOT / f"{self.name}.h5", verify=True)
        kv: dict[str, NDArray[Any]] = {k: h5.get(k) for k in CKEYS + SKEYS}
        kv["ranking_score"] = kv["ranking_score"].round(2).astype(np.float32)

        # .json
        for i, e in enumerate(self.seeds):
            for j, a in enumerate(self.samples):
                cpath = self.get_path(
                    e, a, "full_data.json" if self.server else "confidences.json"
                )
                spath = self.get_path(e, a, "summary_confidences.json")
                for path in (cpath, spath):
                    for key, value in json.loads(path.read_text()).items():
                        if key == "token_res_ids":
                            value = np.array(value, dtype=np.uint16)
                        elif key in ["atom_chain_ids", "token_chain_ids", "chain_ids"]:
                            value = np.array(value, dtype="U")
                        else:
                            value = np.array(value, dtype=np.float32)

                        if key == "chain_ids" and (len(np.unique(value)) != len(value)):
                            # https://github.com/google-deepmind/alphafold3/issues/746
                            continue
                        elif key == "num_recycles":
                            continue

                        if key in (
                            "atom_chain_ids",
                            "token_chain_ids",
                            "token_res_ids",
                            "chain_ids",
                        ):
                            value2 = kv[key]
                        else:
                            value2 = kv[key][i, j]

                        np.testing.assert_array_equal(value, value2, strict=True)

    def delete(self) -> None:
        # The inputs that are not saved in the h5, like the JSON (_job_request.json / _data.json) are deliberately kept
        if self.server:
            (self.root / "terms_of_use.md").unlink(missing_ok=True)
            self.apply("model.cif", lambda x: x.unlink(missing_ok=True))
            self.apply("full_data.json", lambda x: x.unlink(missing_ok=True))
            self.apply("summary_confidences.json", lambda x: x.unlink(missing_ok=True))
        else:
            (self.root / f"{self.name}_model.cif").unlink(missing_ok=True)
            (self.root / f"{self.name}_confidences.json").unlink(missing_ok=True)
            (self.root / f"{self.name}_summary_confidences.json").unlink(
                missing_ok=True
            )
            (self.root / "TERMS_OF_USE.md").unlink(missing_ok=True)
            (self.root / "ranking_scores.csv").unlink(missing_ok=True)
            (self.root / f"{self.name}_ranking_scores.csv").unlink(missing_ok=True)
            self.apply("model.cif", lambda x: x.unlink(missing_ok=True))
            self.apply("confidences.json", lambda x: x.unlink(missing_ok=True))
            self.apply("summary_confidences.json", lambda x: x.unlink(missing_ok=True))
            self.apply(None, lambda x: x.rmdir())


################################################################################


def clean_string(jv: list[str]) -> NDArray[np.bytes_]:
    assert isinstance(jv, list), type(jv)
    assert all(isinstance(i, str) for i in jv)
    assert all(32 <= ord(c) <= 126 for i in jv for c in i)
    return np.array(jv, dtype="S")


def clean_float32(
    jv: list[Any] | float | None,
    max: float = 1,
    min: float = 0,
    d: int = 2,
    tol: float = 0.001,
) -> NDArray[np.float32]:
    assert isinstance(jv, (list, float, type(None))), type(jv)
    tmp = np.array(jv, dtype=np.float32)
    assert np.all((min <= tmp) & (tmp <= max) | np.isnan(tmp))
    assert np.isnan(tmp).all() or (np.nanmax(np.abs(tmp - np.round(tmp, d))) < tol)
    return tmp


def clean_uint16(jv: list[int] | list[str] | list[str | bool]) -> NDArray[np.uint16]:
    assert isinstance(jv, list), type(jv)
    if all(isinstance(i, str) for i in jv):
        jv = [int(i) for i in jv]
    elif all(isinstance(i, (str, bool)) for i in jv):  # False -> 0
        assert all(int(i) > 0 for i in jv if isinstance(i, str))
        assert all(i is False for i in jv if isinstance(i, bool))
        jv = [int(i) for i in jv]
    assert all(isinstance(i, int) for i in jv)
    assert all(0 <= i <= 65535 for i in jv)
    return np.array(jv, dtype=np.uint16)


def load_atom_site(file: PathLike) -> dict[str, NDArray[Any]]:
    block = gemmi.cif.read_string(file.read_text()).sole_block()
    atoms: dict[str, NDArray[Any]] = {}

    cat = block.get_mmcif_category("_entity.")
    assert cat["id"] == list(map(str, range(1, len(cat["id"]) + 1)))
    assert all(v == False for v in cat["pdbx_description"])
    atoms["type"] = clean_string(cat["type"])

    cat = block.get_mmcif_category("_atom_site.")
    atoms["group_PDB"] = clean_string(cat["group_PDB"])
    assert cat["id"] == list(map(str, range(1, len(cat["id"]) + 1)))
    atoms["type_symbol"] = clean_string(cat["type_symbol"])
    atoms["label_atom_id"] = clean_string(cat["label_atom_id"])
    assert all(v == False for v in cat["label_alt_id"])
    atoms["label_comp_id"] = clean_string(cat["label_comp_id"])
    atoms["label_asym_id"] = clean_string(cat["label_asym_id"])
    atoms["label_entity_id"] = clean_uint16(cat["label_entity_id"])
    atoms["label_seq_id"] = clean_uint16(cat["label_seq_id"])
    assert all(v == None for v in cat["pdbx_PDB_ins_code"])
    # Cartn_x, Cartn_y, Cartn_z
    assert all(v == "1.00" for v in cat["occupancy"])
    # B_iso_or_equiv
    atoms["auth_seq_id"] = clean_uint16(cat["auth_seq_id"])
    assert cat["auth_asym_id"] == cat["label_asym_id"]
    assert all(v == "1" for v in cat["pdbx_PDB_model_num"])

    return atoms


def load_confidences(file: PathLike) -> dict[str, NDArray[Any]]:
    j = json.loads(file.read_text())
    assert [str(k) for k in j.keys()] == CKEYS

    return {
        "atom_chain_ids": clean_string(j["atom_chain_ids"]),
        "atom_plddts": clean_float32(j["atom_plddts"], 100),
        "contact_probs": clean_float32(j["contact_probs"]),
        "pae": clean_float32(j["pae"], 31.7549, d=1, tol=0.01),
        "token_chain_ids": clean_string(j["token_chain_ids"]),
        "token_res_ids": clean_uint16(j["token_res_ids"]),
    }


def load_summary_confidences(file: PathLike) -> dict[str, NDArray[Any]]:
    j = json.loads(file.read_text())
    j.pop("num_recycles", None)
    assert [str(k) for k in j.keys()] == SKEYS[-len(j) :]

    return {
        "chain_ids": clean_string(j.get("chain_ids", [])),
        "chain_iptm": clean_float32(j["chain_iptm"]),
        "chain_pair_iptm": clean_float32(j["chain_pair_iptm"]),
        "chain_pair_pae_min": clean_float32(j["chain_pair_pae_min"], 31.7549),
        "chain_ptm": clean_float32(j["chain_ptm"]),
        "fraction_disordered": clean_float32(j["fraction_disordered"]),
        "has_clash": clean_float32(j["has_clash"]),
        "iptm": clean_float32(j["iptm"]),
        "ptm": clean_float32(j["ptm"]),
        "ranking_score": clean_float32(j["ranking_score"], 1.5, -100.0),
    }


def compress_model(f1: PathLike, f2: Path) -> None:
    cctx = zstd.ZstdCompressor(level=19)
    f2.write_bytes(cctx.compress(f1.read_bytes()))


################################################################################


def deduplicate(data: dict[str, NDArray[Any]]) -> dict[str, NDArray[Any]]:
    def assert_duplicated(a: NDArray[Any], axis: int) -> None:
        b = np.broadcast_to(np.take(a, [0], axis=axis), a.shape)
        np.testing.assert_array_equal(a, b, strict=True)

    assert_duplicated(data["contact_probs"], 1)
    data["contact_probs"] = np.take(data["contact_probs"], 0, 1)

    for key in AKEYS + [
        "atom_chain_ids",
        "token_chain_ids",
        "token_res_ids",
        "chain_ids",
    ]:
        assert_duplicated(data[key], 0)
        assert_duplicated(data[key], 1)
        data[key] = data[key][0, 0, :].copy()

    # https://github.com/google-deepmind/alphafold3/issues/746
    token_chains = np.array(list(dict.fromkeys(data["token_chain_ids"])))
    if data["chain_ids"].shape[0] != data["chain_ptm"].shape[2]:
        data["chain_ids"] = token_chains
    else:
        np.testing.assert_array_equal(data["chain_ids"], token_chains, strict=True)

    return data


def write_confidences(data: dict[str, NDArray[Any]], OROOT: Path) -> None:
    with h5py.File(OROOT / f"{data['job_name']}.h5", "w") as f:
        for key in KEYS:
            if key in ("atom_plddts", "contact_probs"):
                f.create_dataset(
                    key,
                    data=data[key],
                    chunks=data[key].shape,
                    **hdf5plugin.SZ(absolute=0.00499),
                )
            elif key == "pae":
                f.create_dataset(
                    key,
                    data=data[key],
                    chunks=data[key].shape,
                    **hdf5plugin.SZ(absolute=0.0499),
                )
            else:
                f.create_dataset(key, data=data[key])


def compress_single(
    input_dir: str, output_dir: str, overwrite: bool, verify: bool, delete: bool
) -> None:
    IROOT = Root(input_dir)
    OROOT = Path(output_dir)
    OROOT.mkdir(parents=True, exist_ok=True)
    assert OROOT.is_dir()

    if not overwrite:
        assert not (OROOT / f"{IROOT.name}.h5").is_file(), (
            f"{IROOT.name}.h5 already exists. "
            "If you wish to overwrite use --overwrite flag"
        )
        assert not IROOT.apply(
            "model.cif", lambda _, y: y.is_file(), OROOT
        ).any(), (
            "model.cif already exists. If you wish to overwrite use --overwrite flag"
        )

    if delete:
        assert not IROOT.zipfile, "Cannot delete files from a .zip input"

    print("Loading model.cif...")
    atoms_grid = IROOT.apply("model.cif", load_atom_site)
    atoms: dict[str, NDArray[Any]] = {
        key: np.stack([np.stack([a[key] for a in e]) for e in atoms_grid])
        for key in AKEYS
    }
    assert list(atoms.keys()) == AKEYS

    if IROOT.server:
        print("Loading full_data.json...")
        confs_grid = IROOT.apply("full_data.json", load_confidences)
    else:
        print("Loading confidences.json...")
        confs_grid = IROOT.apply("confidences.json", load_confidences)

    confs: dict[str, NDArray[Any]] = {
        key: np.stack([np.stack([a[key] for a in e]) for e in confs_grid])
        for key in CKEYS
    }
    assert list(confs.keys()) == CKEYS

    print("Loading summary_confidences.json...")
    sconfs_grid = IROOT.apply("summary_confidences.json", load_summary_confidences)
    sconfs: dict[str, NDArray[Any]] = {
        key: np.stack([np.stack([a[key] for a in e]) for e in sconfs_grid])
        for key in SKEYS
    }
    assert list(sconfs.keys()) == SKEYS

    if not IROOT.server:
        print("Loading ranking_scores.csv...")
        ranking_scores = IROOT.get_ranking_scores()
        np.testing.assert_array_equal(
            ranking_scores.round(2).astype(np.float32),
            sconfs["ranking_score"],
            strict=True,
        )
        sconfs["ranking_score"] = ranking_scores

    print("Writing .h5...")
    data = deduplicate(atoms | confs | sconfs)
    del atoms, confs, sconfs, atoms_grid, confs_grid, sconfs_grid
    gc.collect()
    data = IROOT.get_data() | data
    assert list(data.keys()) == KEYS
    write_confidences(data, OROOT)
    del data
    gc.collect()

    print("Compressing model.cif...")
    IROOT.apply("model.cif", compress_model, OROOT)

    if verify:
        print("Verifying...")
        IROOT.verify(OROOT)

    if delete:
        print("Deleting...")
        IROOT.delete()
    print("Done")
