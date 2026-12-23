import shutil

import numpy as np
import pytest

import synthetic as syn
from foldkit.af3_ensemble import AF3Ensemble, load

PAE = syn.pae_matrix()
PLDDT = syn.atom_plddts()
CONTACT = syn.contact_matrix()
A = syn.TOKENS_A
B = syn.TOKENS_B

# Stored arrays are lossy (SZ) and rounded on read, so compare with tolerances.
PAE_TOL = dict(abs=0.06)
PLDDT_TOL = dict(abs=0.02)
CONTACT_TOL = dict(abs=0.02)


@pytest.fixture(scope="module")
def ens(compressed):
    return load(compressed)


def _ipae_mean(rows, cols):
    return np.mean(np.concatenate([PAE[rows, cols].ravel(), PAE[cols, rows].ravel()]))


# ----- loading ----------------------------------------------------------------


def test_members_and_chains(ens):
    assert ens.members == [(1, 0), (1, 1), (2, 0), (2, 1)]
    assert ens.size == 4
    assert ens.chains == ["A", "B"]


def test_top_ranked_member(ens):
    assert ens.get_top_ranked_member() == (2, 1)


def test_load_missing_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        load(tmp_path / "nope")


def test_load_dir_without_h5(tmp_path):
    with pytest.raises(FileNotFoundError, match="No .h5"):
        load(tmp_path)


def test_load_with_job_name(compressed):
    assert load(compressed, job_name="job").members == load(compressed).members


def test_load_wrong_job_name(compressed):
    with pytest.raises(FileNotFoundError):
        load(compressed, job_name="nope")


def test_load_multiple_h5_needs_job_name(compressed, tmp_path):
    shutil.copy(compressed / "job.h5", tmp_path / "other.h5")
    shutil.copy(compressed / "job.h5", tmp_path / "job.h5")
    with pytest.raises(ValueError, match="pass job_name"):
        load(tmp_path)


def test_from_h5_direct(compressed):
    e = AF3Ensemble.from_h5(compressed / "job.h5")
    assert len(e.members) == 4


# ----- ptm / iptm -------------------------------------------------------------


def test_global_ptm_per_member(ens):
    res = ens.get_all_ptm()
    assert set(res) == {
        "seed-1_sample-0",
        "seed-1_sample-1",
        "seed-2_sample-0",
        "seed-2_sample-1",
    }
    assert all(v == pytest.approx(0.6) for v in res.values())


def test_chain_ptm(ens):
    assert ens.get_all_ptm(chain="A")["seed-2_sample-1"] == pytest.approx(0.9)
    assert ens.get_all_ptm(chain="B")["seed-2_sample-1"] == pytest.approx(0.8)


def test_unknown_chain_raises(ens):
    with pytest.raises(ValueError, match="not in"):
        ens.get_all_ptm(chain="Z")


def test_ensemble_ptm_mean(ens):
    assert ens.get_ensemble_ptm() == pytest.approx(0.6)


def test_iptm_is_symmetric(ens):
    assert ens.get_all_iptm(chain1="A", chain2="B")["seed-1_sample-0"] == pytest.approx(
        0.5
    )
    assert ens.get_all_iptm(chain1="B", chain2="A")["seed-1_sample-0"] == pytest.approx(
        0.5
    )


def test_iptm_needs_both_chains(ens):
    with pytest.raises(ValueError):
        ens.get_all_iptm(chain1="A")


# ----- plddt ------------------------------------------------------------------


def test_plddt_global(ens):
    assert ens.get_ensemble_plddt() == pytest.approx(PLDDT.mean(), **PLDDT_TOL)


def test_plddt_chain(ens):
    got = ens.get_all_plddt(chain="A")["seed-1_sample-0"]
    assert got == pytest.approx(PLDDT[syn.ATOMS_A].mean(), **PLDDT_TOL)


def test_plddt_subsequence_uses_its_atoms(ens):
    got = ens.get_all_plddt(chain="A", subsequence="MAG")["seed-1_sample-0"]
    assert got == pytest.approx(PLDDT[:6].mean(), **PLDDT_TOL)


def test_plddt_custom_aggregation(ens):
    got = ens.get_all_plddt(chain="A", subsequence="MAG", agg=np.max)["seed-1_sample-0"]
    assert got == pytest.approx(PLDDT[:6].max(), **PLDDT_TOL)


def test_plddt_subsequence_needs_chain(ens):
    with pytest.raises(ValueError, match="requires `chain`"):
        ens.get_all_plddt(subsequence="MAG")


def test_plddt_chain_and_atoms_conflict(ens):
    with pytest.raises(ValueError):
        ens.get_all_plddt(chain="A", atoms=[0])


def test_plddt_subsequence_and_atoms_conflict(ens):
    with pytest.raises(ValueError, match="subsequence"):
        ens.get_all_plddt(chain="A", subsequence="MAG", atoms=[0])


# ----- pae --------------------------------------------------------------------


def test_pae_global(ens):
    assert ens.get_ensemble_pae() == pytest.approx(PAE.mean(), **PAE_TOL)


def test_pae_chain(ens):
    got = ens.get_all_pae(chain="A")["seed-1_sample-0"]
    assert got == pytest.approx(PAE[A, A].mean(), **PAE_TOL)


def test_pae_subsequence(ens):
    got = ens.get_ensemble_pae(chain="A", subsequence="MAG")
    assert got == pytest.approx(PAE[0:3, 0:3].mean(), **PAE_TOL)


def test_pae_tokens_match_subsequence(ens):
    by_seq = ens.get_all_pae(chain="A", subsequence="MAG")
    by_tokens = ens.get_all_pae(tokens=[0, 1, 2])
    assert by_seq == pytest.approx(by_tokens, **PAE_TOL)


def test_pae_subsequence_repeated_points_to_tokens(ens):
    with pytest.raises(ValueError, match="occurs 20 times") as info:
        ens.get_all_pae(chain="B", subsequence="SY")
    assert "token indices directly" in str(info.value)


def test_pae_subsequence_not_found(ens):
    with pytest.raises(ValueError, match="not found"):
        ens.get_all_pae(chain="A", subsequence="WWW")


def test_pae_subsequence_and_tokens_conflict(ens):
    with pytest.raises(ValueError):
        ens.get_all_pae(chain="A", subsequence="MAG", tokens=[0])


# ----- ipae -------------------------------------------------------------------


def test_ipae_chains(ens):
    got = ens.get_ensemble_ipae(chain1="A", chain2="B")
    assert got == pytest.approx(_ipae_mean(A, B), **PAE_TOL)


def test_ipae_subsequence_on_one_side(ens):
    got = ens.get_ensemble_ipae(chain1="A", chain2="B", subsequence1="MAG")
    assert got == pytest.approx(_ipae_mean(slice(0, 3), B), **PAE_TOL)


def test_ipae_subsequence_both_sides(ens):
    got = ens.get_ensemble_ipae(
        chain1="A", chain2="B", subsequence1="MAG", subsequence2=syn.SEQ_B
    )
    assert got == pytest.approx(_ipae_mean(slice(0, 3), B), **PAE_TOL)


def test_ipae_subsequence_matches_tokens(ens):
    by_seq = ens.get_all_ipae(chain1="A", chain2="B", subsequence1="MAG")
    by_tokens = ens.get_all_ipae(tokens1=[0, 1, 2], tokens2=list(range(43, 83)))
    assert by_seq == pytest.approx(by_tokens, **PAE_TOL)


def test_ipae_subsequence_needs_both_chains(ens):
    with pytest.raises(ValueError, match="require chain1 and chain2"):
        ens.get_all_ipae(chain1="A", subsequence1="MAG")


def test_ipae_one_chain_only(ens):
    with pytest.raises(ValueError):
        ens.get_all_ipae(chain1="A")


def test_ipae_repeated_subsequence_points_to_tokens(ens):
    with pytest.raises(ValueError, match="token indices directly"):
        ens.get_all_ipae(chain1="A", chain2="B", subsequence2="SY")


# ----- contact probabilities --------------------------------------------------


def test_contacts_between_chains(ens):
    got = ens.get_ensemble_contact_probs(chain1="A", chain2="B")
    assert got == pytest.approx(0.5, **CONTACT_TOL)


def test_contacts_subsequence_on_one_side(ens):
    got = ens.get_ensemble_contact_probs(chain1="A", chain2="B", subsequence1="MAG")
    assert got == pytest.approx(0.5, **CONTACT_TOL)


def test_contacts_within_chain_are_zero(ens):
    got = ens.get_ensemble_contact_probs(tokens1=[0, 1, 2], tokens2=[3, 4, 5])
    assert got == pytest.approx(0.0, abs=0.02)


# ----- ensemble aggregation ---------------------------------------------------


def test_ensemble_is_mean_of_members(ens):
    per_member = ens.get_all_ipae(chain1="A", chain2="B")
    assert ens.get_ensemble_ipae(chain1="A", chain2="B") == pytest.approx(
        np.mean(list(per_member.values()))
    )


# ----- sequence helpers -------------------------------------------------------


def test_chain_seq(ens):
    assert ens.get_chain_seq("A") == syn.SEQ_A


def test_chain_seq_unknown_chain(ens):
    with pytest.raises(ValueError):
        ens.get_chain_seq("Z")


def test_subchain_tokens_first_instance(ens):
    assert ens.get_subchain_tokens("A", "MAG") == [0, 1, 2]


def test_subchain_tokens_second_instance(ens):
    assert ens.get_subchain_tokens("B", "SY", subchain_num=2) == [45, 46]


def test_subchain_tokens_missing(ens):
    with pytest.raises(ValueError):
        ens.get_subchain_tokens("A", "WWW")
