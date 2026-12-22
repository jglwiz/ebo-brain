"""Local web control panel and spatial minimap service for EBO Brain."""

from .map_state import BrainMapState, load_map_layout

__all__ = [
    "BrainMapState",
    "BrainPanelServer",
    "create_panel_server",
    "load_map_layout",
]


def __getattr__(name: str):
    if name in ("BrainPanelServer", "create_panel_server"):
        from . import server

        return getattr(server, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
