"""
Synthetic AlphaFold3 job used by the test suite.

Two chains:
  A: MET ALA GLY + 40 x LEU  -> "MAG" + "L"*40   (tokens 0..42)
  B: (SER TYR) x 20          -> "SY" * 20         (tokens 43..82)

Two seeds x two samples. All members share the same confidences; only the
ranking score differs between members.
"""

import json
import shutil
from pathlib import Path

import numpy as np

JOB = "job"
CHAINS = {"A": ["MET", "ALA", "GLY"] + ["LEU"] * 40, "B": ["SER", "TYR"] * 20}
SEEDS = (1, 2)
SAMPLES = (0, 1)
RANKING = {(1, 0): 0.81, (1, 1): 0.70, (2, 0): 0.60, (2, 1): 0.91}
SEQ_A = "MAG" + "L" * 40
SEQ_B = "SY" * 20

_chain, _res, _name, _entity = [], [], [], []
for _e, (_c, _names) in enumerate(CHAINS.items(), 1):
    for _i, _n in enumerate(_names, 1):
        _chain.append(_c)
        _res.append(_i)
        _name.append(_n)
        _entity.append(_e)

TOKEN_CHAIN = np.array(_chain)
TOKEN_RES = np.array(_res)
TOKEN_NAME = _name
TOKEN_ENTITY = _entity
T = len(_chain)  # 83
N_ATOMS = 2 * T  # N and CA per residue

TOKENS_A = slice(0, 43)
TOKENS_B = slice(43, 83)
ATOMS_A = slice(0, 86)

assert (TOKEN_CHAIN[TOKENS_A] == "A").all() and (TOKEN_CHAIN[TOKENS_B] == "B").all()


def atom_plddts() -> np.ndarray:
    return np.array([50.0 + (k % 4) for k in range(N_ATOMS)])


def pae_matrix() -> np.ndarray:
    # Row i is constant at i % 10, so block means depend on which tokens are chosen.
    return np.array([[float(i % 10)] * T for i in range(T)])


def contact_matrix() -> np.ndarray:
    m = np.zeros((T, T))
    np.fill_diagonal(m, 1.0)
    a = TOKEN_CHAIN == "A"
    b = ~a
    m[np.ix_(a, b)] = 0.5
    m[np.ix_(b, a)] = 0.5
    return m


def cif_text() -> str:
    lines = [
        "data_x",
        "loop_",
        "_entity.id",
        "_entity.type",
        "_entity.pdbx_description",
        "1 polymer .",
        "2 polymer .",
        "loop_",
    ]
    cols = [
        "group_PDB",
        "id",
        "type_symbol",
        "label_atom_id",
        "label_alt_id",
        "label_comp_id",
        "label_asym_id",
        "label_entity_id",
        "label_seq_id",
        "pdbx_PDB_ins_code",
        "Cartn_x",
        "Cartn_y",
        "Cartn_z",
        "occupancy",
        "B_iso_or_equiv",
        "auth_seq_id",
        "auth_asym_id",
        "pdbx_PDB_model_num",
    ]
    lines += [f"_atom_site.{c}" for c in cols]
    n = 0
    for t in range(T):
        for name in ("N", "CA"):
            n += 1
            lines.append(
                f"ATOM {n} {name[0]} {name} . {TOKEN_NAME[t]} {TOKEN_CHAIN[t]} "
                f"{TOKEN_ENTITY[t]} {TOKEN_RES[t]} ? 0.0 0.0 0.0 1.00 50.00 "
                f"{TOKEN_RES[t]} {TOKEN_CHAIN[t]} 1"
            )
    return "\n".join(lines) + "\n"


def confidences() -> dict:
    return {
        "atom_chain_ids": [str(c) for c in TOKEN_CHAIN for _ in (0, 1)],
        "atom_plddts": atom_plddts().tolist(),
        "contact_probs": contact_matrix().tolist(),
        "pae": pae_matrix().tolist(),
        "token_chain_ids": [str(c) for c in TOKEN_CHAIN],
        "token_res_ids": TOKEN_RES.tolist(),
    }


def summary(score: float) -> dict:
    return {
        "chain_iptm": [0.5, 0.5],
        "chain_pair_iptm": [[0.9, 0.5], [0.5, 0.8]],
        "chain_pair_pae_min": [[1.0, 2.0], [2.0, 1.0]],
        "chain_ptm": [0.9, 0.8],
        "fraction_disordered": 0.0,
        "has_clash": 0.0,
        "iptm": 0.5,
        "ptm": 0.6,
        "ranking_score": score,
    }


def write_job(parent: Path) -> Path:
    """Write the job under parent/job (AF3 'package' layout) and return that directory."""
    job_dir = parent / JOB
    job_dir.mkdir(parents=True)
    (job_dir / f"{JOB}_data.json").write_text(
        json.dumps({"name": JOB, "dialect": "alphafold3", "version": 2})
    )
    rows = ["seed,sample,ranking_score"]
    rows += [f"{s},{d},{RANKING[(s, d)]}" for s in SEEDS for d in SAMPLES]
    (job_dir / f"{JOB}_ranking_scores.csv").write_text("\n".join(rows) + "\n")
    for s in SEEDS:
        for d in SAMPLES:
            member = job_dir / f"seed-{s}_sample-{d}"
            member.mkdir()
            prefix = f"{JOB}_seed-{s}_sample-{d}_"
            (member / f"{prefix}model.cif").write_text(cif_text())
            (member / f"{prefix}confidences.json").write_text(json.dumps(confidences()))
            (member / f"{prefix}summary_confidences.json").write_text(
                json.dumps(summary(RANKING[(s, d)]))
            )
    return job_dir


def zip_job(job_dir: Path, base: Path) -> str:
    """Zip job_dir (entries job/...) and return the path to the job inside the archive."""
    archive = shutil.make_archive(
        str(base), "zip", root_dir=job_dir.parent, base_dir=job_dir.name
    )
    return f"{archive}/{job_dir.name}"
