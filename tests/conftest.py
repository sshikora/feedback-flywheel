"""Guards every test against outside services: no test may deploy or stop a real Modal
app, reach the real rater app, or call Together. A test that needs one brings a fake."""

import pytest


class Served(list[str]):
    """What tests asked the live endpoint to serve: one entry per deploy."""


@pytest.fixture(autouse=True)
def no_real_deploys(monkeypatch: pytest.MonkeyPatch) -> Served:
    import modal

    from flywheel import cli

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("a test tried to reach Modal or Together")

    monkeypatch.setattr(modal.App, "deploy", refuse)
    monkeypatch.setattr(cli, "_together", refuse)
    monkeypatch.setattr(cli, "_rater_app", lambda: None)
    served = Served()

    def serve_live(data_dir: object) -> str:
        from pathlib import Path

        names = [f"{s.target}:{s.run}" for s in cli._live_served(Path(str(data_dir)))]
        served.append(",".join(names) or "stopped")
        return f"served {', '.join(names) or 'nothing'}"

    monkeypatch.setattr(cli, "_serve_live", serve_live)
    return served
