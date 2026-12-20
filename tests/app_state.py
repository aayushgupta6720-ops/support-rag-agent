"""Setting the app's app.state attributes for one test."""
import app.main


def set_state(monkeypatch, name: str, value) -> None:
    """Set app.state.<name> for the current test; it's restored afterwards.

    Not monkeypatch.setattr: since pytest 9.2 that takes the old value from the
    instance __dict__, but Starlette's State keeps its attributes in its own
    _state dict. Teardown then deleted them instead of restoring them, and the
    next test's patch failed with AttributeError.
    """
    state = app.main.app.state._state
    if name not in state:  # as setattr would, so a misspelt name fails loudly
        raise AttributeError(f"app.state has no attribute {name!r}")
    monkeypatch.setitem(state, name, value)
