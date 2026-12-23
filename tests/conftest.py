import pytest

from foldkit.af3_compress import compress_single

import synthetic


@pytest.fixture(scope="session")
def job_dir(tmp_path_factory):
    """Read-only synthetic input job."""
    return synthetic.write_job(tmp_path_factory.mktemp("input"))


@pytest.fixture(scope="session")
def compressed(job_dir, tmp_path_factory):
    """Output directory produced by compress_single from job_dir (verify=True)."""
    out = tmp_path_factory.mktemp("compressed")
    compress_single(str(job_dir), str(out), overwrite=False, verify=True, delete=False)
    return out


@pytest.fixture
def fresh_job(tmp_path):
    """A private copy of the synthetic job that a test may modify or delete."""
    return synthetic.write_job(tmp_path / "in")
