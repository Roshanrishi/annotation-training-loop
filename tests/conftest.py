import pytest


@pytest.fixture(autouse=True)
def isolated_mlflow(tmp_path, monkeypatch):
    """Keep MLflow runs from tests out of the working tree."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")   # no DB deps needed in tests
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
