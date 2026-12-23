import shutil

import h5py
import hdf5plugin  # noqa: F401  (registers the SZ filter used by the stored arrays)
import numpy as np
import pytest

import synthetic as syn
from foldkit.af3_h5read import AF3H5, convert


@pytest.fixture(scope="module")
def h5(compressed):
    return AF3H5(compressed / "job.h5")


# ----- metadata and sequences ------------------------------------------------


def test_metadata(h5):
    assert h5.name == "job"
    assert h5.seeds == (1, 2)
    assert h5.samples == (0, 1)
    assert h5.chain_ids == ("A", "B")
    assert (h5.S, h5.D, h5.C) == (2, 2, 2)
    assert h5.T == syn.T
    assert h5.A == syn.N_ATOMS


def test_sequences(h5):
    assert h5.sequences == (syn.SEQ_A, syn.SEQ_B)


def test_chain2seq(h5):
    assert h5.chain2seq("B") == syn.SEQ_B
    with pytest.raises(AssertionError):
        h5.chain2seq("Z")


def test_str_mentions_job(h5):
    assert "job" in str(h5)


def test_convert_tables():
    assert convert(["ALA", "GLY"]) == "AG"
    assert convert(["A", "U"]) == "AU"
    assert convert(["DA", "DT"]) == "AT"
    assert convert(["XYZ"]) == ""
    assert convert([]) == ""


# ----- get() ------------------------------------------------------------------


def test_get_scalar_string(h5):
    assert h5.get("job_name") == "job"


def test_get_1d(h5):
    assert h5.get("token_chain_ids").shape == (syn.T,)


def test_get_structure_level_grids(h5):
    np.testing.assert_allclose(h5.get("ptm"), 0.6, atol=1e-6)
    np.testing.assert_allclose(
        h5.get("ranking_score"), [[0.81, 0.70], [0.60, 0.91]], atol=1e-6
    )


def test_get_single_member_pae(h5):
    pae = h5.get("pae", 1, 0)
    assert pae.shape == (syn.T, syn.T)
    np.testing.assert_allclose(pae, syn.pae_matrix(), atol=0.06)


def test_get_full_pae_shape(h5):
    assert h5.get("pae").shape == (2, 2, syn.T, syn.T)


def test_get_plddt(h5):
    np.testing.assert_allclose(
        h5.get("atom_plddts", 2, 1), syn.atom_plddts(), atol=0.02
    )


def test_contact_probs_shared_across_samples(h5):
    one = h5.get("contact_probs", 1, 0)
    np.testing.assert_allclose(one, syn.contact_matrix(), atol=0.02)
    np.testing.assert_array_equal(h5.get("contact_probs", 1, 1), one)
    assert h5.get("contact_probs", 1).shape == (2, syn.T, syn.T)


def test_seed_and_sample_accept_strings(h5):
    np.testing.assert_array_equal(h5.get("pae", "2", "1"), h5.get("pae", 2, 1))


def test_unknown_seed_raises(h5):
    with pytest.raises(ValueError):
        h5.get("pae", 99, 0)


# ----- masks ------------------------------------------------------------------


def test_subseq2tm_at_chain_start(h5):
    tm = h5.subseq2tm("A", "MAG")
    assert tm.dtype == bool
    assert np.flatnonzero(tm).tolist() == [0, 1, 2]


def test_subseq2tm_mid_chain(h5):
    assert np.flatnonzero(h5.subseq2tm("A", "GLL")).tolist() == [2, 3, 4]


def test_subseq2tm_repeated_raises(h5):
    with pytest.raises(AssertionError):
        h5.subseq2tm("B", "SY")


def test_tm2am_expands_to_atoms(h5):
    am = h5.tm2am(h5.subseq2tm("A", "MAG"))
    assert am.dtype == bool
    assert np.flatnonzero(am).tolist() == [0, 1, 2, 3, 4, 5]


def test_tm2am_rejects_wrong_shape(h5):
    with pytest.raises(AssertionError):
        h5.tm2am(np.zeros(5, dtype=bool))


# ----- construction and verification -----------------------------------------


def test_missing_file_rejected(tmp_path):
    with pytest.raises(AssertionError):
        AF3H5(tmp_path / "nope.h5")


def test_non_hdf5_file_rejected(tmp_path):
    p = tmp_path / "x.h5"
    p.write_text("not hdf5")
    with pytest.raises(AssertionError):
        AF3H5(p)


def test_accepts_str_path(compressed):
    assert AF3H5(str(compressed / "job.h5")).name == "job"


def test_verify_passes_on_good_file(compressed):
    AF3H5(compressed / "job.h5", verify=True)


def test_verify_catches_asymmetric_contacts(compressed, tmp_path):
    dst = tmp_path / "bad.h5"
    shutil.copy(compressed / "job.h5", dst)
    with h5py.File(dst, "r+") as f:
        arr = f["contact_probs"][()]  # shape (S, T, T)
        arr[0, 0, 50] = 0.3  # one-sided: entry [50, 0] stays 0.5
        del f["contact_probs"]
        f.create_dataset("contact_probs", data=arr)
    with pytest.raises(AssertionError):
        AF3H5(dst, verify=True)
