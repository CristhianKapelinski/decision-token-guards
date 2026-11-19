import pytest

from dtguards.config import Settings
from stub_hub import StubHub


@pytest.fixture
def hub():
    stub = StubHub().start()
    yield stub
    stub.stop()


@pytest.fixture
def hub_settings(hub, tmp_path):
    """Settings that point every Hub request at the local stub, with small blocks and no waiting."""
    return Settings.from_env(
        {
            "DTG_HF_ENDPOINT": hub.url,
            "DTG_WORK_DIR": str(tmp_path / "work"),
            "DTG_DOWNLOAD_THREADS": "4",
            "DTG_DOWNLOAD_RETRIES": "3",
            "DTG_PROGRESS_INTERVAL": "0.05",
            "HF_TOKEN": "test-token",
        }
    )
