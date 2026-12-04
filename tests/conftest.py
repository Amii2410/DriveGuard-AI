"""Global pytest configuration for DriveGuard AI.

Isolates HistoryService SQLite persistence into per-test temporary directories
so automated unit and integration tests never pollute `data/driveguard.db`.
"""

from pathlib import Path
from typing import Generator

import pytest

from backend.services.history_service import HistoryService, set_default_history_service


@pytest.fixture(autouse=True)
def isolate_history_database(tmp_path: Path) -> Generator[None, None, None]:
    """Routes default HistoryService instances to a temporary per-test SQLite DB."""
    db_file = tmp_path / "pytest_isolated_driveguard.db"
    isolated_service = HistoryService(db_path=db_file)
    set_default_history_service(isolated_service)
    try:
        yield
    finally:
        set_default_history_service(None)
