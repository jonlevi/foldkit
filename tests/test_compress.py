import h5py
import numpy as np
import pytest
import zstandard as zstd

import synthetic as syn
from foldkit.af3_compress import (
    KEYS,
    Root,
    clean_float32,
    clean_string,
    clean_uint16,
    compress_single,
)


# ----- end-to-end output -----------------------------------------------------


def test_output_files_written(compressed):
    assert (compressed / "job.h5").is_file()
    for s in syn.SEEDS:
        for d in syn.SAMPLES:
            assert (compressed / f"job_seed-{s}_sample-{d}_model.cif.zst").is_file()


def test_h5_has_all_keys(compressed):
    with h5py.File(compressed / "job.h5", "r") as f:
        assert set(f.keys()) == set(KEYS)


def test_model_cif_roundtrip(job_dir, compressed):
    src = job_dir / "seed-2_sample-1" / "job_seed-2_sample-1_model.cif"
    stored = zstd.decompress(
        (compressed / "job_seed-2_sample-1_model.cif.zst").read_bytes()
    )
    assert stored == src.read_bytes()


def test_ranking_scores_stored_exactly(compressed):
    with h5py.File(compressed / "job.h5", "r") as f:
        got = f["ranking_score"][()]
    expected = np.array([[0.81, 0.70], [0.60, 0.91]])
    np.testing.assert_allclose(got, expected, atol=1e-6)


def test_lossy_arrays_within_bounds(compressed):
    # pae is compressed with absolute error 0.0499, plddt and contacts with 0.00499.
    with h5py.File(compressed / "job.h5", "r") as f:
        pae = f["pae"][1, 0]
        plddt = f["atom_plddts"][1, 0]
        contacts = f["contact_probs"][1]
    np.testing.assert_allclose(pae, syn.pae_matrix(), atol=0.05)
    np.testing.assert_allclose(plddt, syn.atom_plddts(), atol=0.005)
    np.testing.assert_allclose(contacts, syn.contact_matrix(), atol=0.005)


def test_overwrite_guard(job_dir, tmp_path):
    out = tmp_path / "out"
    compress_single(str(job_dir), str(out), overwrite=False, verify=False, delete=False)
    with pytest.raises(AssertionError, match="already exists"):
        compress_single(
            str(job_dir), str(out), overwrite=False, verify=False, delete=False
        )
    compress_single(str(job_dir), str(out), overwrite=True, verify=False, delete=False)


def test_delete_removes_intermediates_but_keeps_json(fresh_job, tmp_path):
    out = tmp_path / "out"
    compress_single(str(fresh_job), str(out), overwrite=False, verify=True, delete=True)
    assert (fresh_job / "job_data.json").is_file()
    assert not (fresh_job / "job_ranking_scores.csv").exists()
    assert not (fresh_job / "seed-1_sample-0").exists()
    assert (out / "job.h5").is_file()


def test_delete_rejected_for_zip(fresh_job, tmp_path):
    zpath = syn.zip_job(fresh_job, tmp_path / "z")
    with pytest.raises(AssertionError, match="zip"):
        compress_single(
            zpath, str(tmp_path / "out"), overwrite=False, verify=False, delete=True
        )


def test_zip_input_matches_directory(job_dir, tmp_path):
    zpath = syn.zip_job(job_dir, tmp_path / "z")
    out_zip = tmp_path / "out_zip"
    out_dir = tmp_path / "out_dir"
    compress_single(zpath, str(out_zip), overwrite=False, verify=True, delete=False)
    compress_single(
        str(job_dir), str(out_dir), overwrite=False, verify=False, delete=False
    )
    with (
        h5py.File(out_zip / "job.h5", "r") as a,
        h5py.File(out_dir / "job.h5", "r") as b,
    ):
        for key in ("pae", "atom_plddts", "contact_probs", "ranking_score"):
            np.testing.assert_array_equal(a[key][()], b[key][()])


# ----- input discovery -------------------------------------------------------


def test_root_detects_layout(job_dir):
    r = Root(str(job_dir))
    assert r.name == "job"
    assert r.server is False
    assert r.seeds == [1, 2]
    assert r.samples == [0, 1]
    assert r.v302 is True


def test_missing_json_rejected(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    with pytest.raises(AssertionError):
        Root(str(d))


def test_missing_ranking_scores_exits(fresh_job):
    (fresh_job / "job_ranking_scores.csv").unlink()
    with pytest.raises(SystemExit):
        Root(str(fresh_job))


# ----- cleaning helpers ------------------------------------------------------


def test_clean_string_returns_bytes():
    assert clean_string(["AB"]).dtype.kind == "S"


def test_clean_string_rejects_non_ascii():
    with pytest.raises(AssertionError):
        clean_string(["é"])


def test_clean_float32_rejects_out_of_range():
    with pytest.raises(AssertionError):
        clean_float32([1.5], max=1)


def test_clean_float32_rejects_extra_precision():
    with pytest.raises(AssertionError):
        clean_float32([0.123], d=2)


def test_clean_uint16_accepts_numeric_strings():
    out = clean_uint16(["1", "65535"])
    assert out.dtype == np.uint16
    assert out.tolist() == [1, 65535]


def test_clean_uint16_rejects_overflow():
    with pytest.raises(AssertionError):
        clean_uint16([70000])
