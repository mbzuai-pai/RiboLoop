"""Smoke tests for package import wiring."""

from __future__ import annotations


def test_package_import() -> None:
    import riboloop

    assert riboloop.__version__ == "0.1.0"
