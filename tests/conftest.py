"""
Shared test fixtures.

We build the retrieval index once per session (it's the expensive operation)
and share it across all tests. Individual tests should never mutate it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.catalog import Catalog
from app.retrieval import HybridIndex


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = PROJECT_ROOT / "data" / "catalog.json"


@pytest.fixture(scope="session")
def catalog() -> Catalog:
    return Catalog.load(CATALOG_PATH)


@pytest.fixture(scope="session")
def index(catalog: Catalog) -> HybridIndex:
    # Slow (~10s cold). Session-scoped so we pay once.
    return HybridIndex.build(catalog)
