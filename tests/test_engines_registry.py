"""Engine registry: every model a set names is known, engines are cached, load failures are readable."""
import pytest

from revoice import engines
from revoice.errors import RevoiceError
from revoice.settings import MODEL_SETS


@pytest.fixture(autouse=True)
def _reset():
    """Start and end every test with an empty engine cache."""
    engines.reset()
    yield
    engines.reset()


def test_every_set_model_is_registered():
    """All models of all sets have a registry entry."""
    for models in MODEL_SETS.values():
        for model_id in models.values():
            assert model_id in engines.MODELS


def test_get_caches_instance():
    """An override is returned as is and kept."""
    obj = object()
    engines.override("x", obj)
    assert engines.get("x") is obj and engines.get("x") is obj


def test_unknown_model_raises():
    """An unknown model id gives a readable error."""
    with pytest.raises(RevoiceError, match="nope"):
        engines.get("nope")


def test_engine_load_failure_is_readable():
    """A failure while loading becomes a RevoiceError naming the model and the likely cause."""
    with pytest.raises(RevoiceError, match="f5-ru-v2") as info:
        with engines.load_guard("f5-ru-v2"):
            raise OSError("disk")
    assert "интернет" in str(info.value)


def test_get_wraps_factory_failure(monkeypatch):
    """A failing engine constructor reached through get() is a readable RevoiceError."""
    def broken():
        """Fail like a missing download."""
        raise FileNotFoundError("no weights")

    monkeypatch.setattr(engines, "_factory", lambda model_id: broken)
    with pytest.raises(RevoiceError, match="whisper-small"):
        engines.get("whisper-small")


def test_get_creates_once_under_threads(monkeypatch):
    """Parallel first calls build one engine."""
    import threading
    import time
    made = []

    def slow():
        """Slow constructor."""
        time.sleep(0.05)
        made.append(1)
        return object()

    monkeypatch.setattr(engines, "_factory", lambda model_id: slow)
    threads = [threading.Thread(target=engines.get, args=("whisper-small",)) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(made) == 1


def test_russian_f5_versions():
    """v4_winter is registered next to v2: same repository, vocabulary and architecture, its own checkpoint; the fast
    variants take 16 steps."""
    v2, v4 = engines.MODELS["f5-ru-v2"], engines.MODELS["f5-ru-v4"]
    assert v4["repo"] == v2["repo"] and v4["vocab"] == v2["vocab"] and v4["arch"] == v2["arch"]
    assert "v4_winter" in v4["ckpt"] and "Base_v2" in v2["ckpt"]
    assert engines.MODELS["f5-ru-v4-fast"]["ckpt"] == v4["ckpt"] and engines.MODELS["f5-ru-v4-fast"]["nfe"] == 16
    assert v4["nfe"] == 32
