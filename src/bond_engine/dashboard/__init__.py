"""Dependency-free stdlib HTTP dashboard server and offline HTML snapshot builder."""

from bond_engine.dashboard.server import (
    MAX_BODY_BYTES,
    build_dashboard_snapshot_html,
    create_dashboard_server,
    run_dashboard_server,
)

__all__ = [
    "MAX_BODY_BYTES",
    "build_dashboard_snapshot_html",
    "create_dashboard_server",
    "run_dashboard_server",
]
