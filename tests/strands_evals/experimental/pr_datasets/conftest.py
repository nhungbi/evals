import pytest

from strands_evals.experimental.pr_datasets import fix_cases


@pytest.fixture(autouse=True)
def case_id_key(monkeypatch):
    """A fixed case-ID key, so tests never make or read the real key file in the home directory."""
    monkeypatch.setenv(fix_cases.CASE_ID_KEY_ENV, "test-key")
