"""What still has to be downloaded and fetching it, without network: the cache lookups and loaders are faked."""
import pytest

from revoice import downloads, engines
from revoice.settings import MODEL_SETS


@pytest.fixture
def cache(monkeypatch):
    """A fake model cache: the set of model ids that count as downloaded."""
    have: set[str] = set()
    monkeypatch.setattr(downloads, "is_cached", lambda model_id: model_id in have)
    return have


def test_check_lists_every_needed_model_with_size_source_and_license(cache):
    """The default set needs recognition, synthesis, stress, voice prints and separation; nothing is cached."""
    r = downloads.check()
    ids = [m["model"] for m in r["models"]]
    quality = MODEL_SETS["quality"]
    assert ids == [quality["asr"], quality["tts"], quality["stress"], "ecapa", quality["separate"]]
    assert all(m["size_mb"] > 0 and m["source"].startswith("https://") and m["license"] for m in r["models"])
    assert r["ready"] is False and r["missing_mb"] == sum(m["size_mb"] for m in r["models"])


def test_check_flags_non_commercial_license(cache):
    """The Russian F5 weights are for non-commercial use only, and the report says so."""
    r = downloads.check()
    tts = next(m for m in r["models"] if m["stage"] == "tts")
    assert "NC" in tts["license"] and any("некоммерческ" in n for n in r["notes"])


def test_check_ready_when_all_cached(cache):
    """With everything in the cache nothing is missing."""
    cache.update(m["model"] for m in downloads.check()["models"])
    r = downloads.check()
    assert r["ready"] is True and r["missing_mb"] == 0 and all(m["cached"] for m in r["models"])


def test_fetch_loads_only_missing_models_and_frees_them(cache, monkeypatch):
    """fetch() loads each missing model once (that downloads it) and does not keep it in memory."""
    loaded = []

    def fake_get(model_id):
        """Pretend to download and load."""
        loaded.append(model_id)
        cache.add(model_id)
        engines._CACHE[model_id] = object()
        return engines._CACHE[model_id]

    monkeypatch.setattr(engines, "get", fake_get)
    cache.add("ecapa")
    r = downloads.fetch()
    assert "ecapa" not in loaded and len(loaded) == 4 and r["failed"] == []
    assert [d["model"] for d in r["done"]] == loaded and r["ready"] is True
    assert not any(m in engines._CACHE for m in loaded)


def test_fetch_reports_a_failure_and_goes_on(cache, monkeypatch):
    """A model that fails to download is reported; the others are still fetched."""

    def fake_get(model_id):
        """The synthesis model fails, the rest download."""
        if model_id == MODEL_SETS["quality"]["tts"]:
            raise RuntimeError("no network")
        cache.add(model_id)
        return object()

    monkeypatch.setattr(engines, "get", fake_get)
    r = downloads.fetch()
    assert [f["model"] for f in r["failed"]] == [MODEL_SETS["quality"]["tts"]] and len(r["done"]) == 4
    assert r["ready"] is False


def test_fetch_given_models_only(cache, monkeypatch):
    """fetch(models=[...]) touches only those, and rejects ids it does not know."""
    loaded = []
    monkeypatch.setattr(engines, "get", lambda m: loaded.append(m) or cache.add(m))
    downloads.fetch(models=["ecapa"])
    assert loaded == ["ecapa"]
    with pytest.raises(Exception, match="seed"):
        downloads.fetch(models=["seed-x"])


def test_is_cached_looks_into_the_hugging_face_cache(monkeypatch):
    """A Hugging Face model counts as cached only when all its files are there."""
    present = {("speechbrain/spkrec-ecapa-voxceleb", "embedding_model.ckpt")}
    monkeypatch.setattr(downloads, "_in_hf_cache", lambda repo, name: (repo, name) in present)
    assert downloads.is_cached("ecapa") is True
    assert downloads.is_cached("htdemucs") is False


def test_light_set_needs_lighter_models(cache, monkeypatch, tmp_path):
    """After «models use light» the check lists the light set's models, and they are smaller."""
    from revoice import ops
    quality_mb = downloads.check()["missing_mb"]
    ops.models_use("light")
    r = downloads.check()
    assert [m["model"] for m in r["models"]][:3] == [MODEL_SETS["light"][s] for s in ("asr", "tts", "stress")]
    assert r["missing_mb"] < quality_mb


def test_check_says_where_models_live(cache):
    """The report names the Hugging Face cache and revoice's own cache folder."""
    r = downloads.check()
    assert set(r["locations"]) == {"huggingface", "revoice"} and all(r["locations"].values())


def test_ruaccent_only_package_part_missing_is_small(monkeypatch, tmp_path):
    """After a fresh environment only RUAccent's in-package part is missing: the report says ≈190 MB, not 700."""
    monkeypatch.setattr(engines, "cache_dir", lambda: tmp_path)
    (tmp_path / "ruaccent" / "dictionary").mkdir(parents=True)
    (tmp_path / "ruaccent" / "nn" / "nn_omograph" / "turbo3.1").mkdir(parents=True)
    monkeypatch.setattr(downloads, "_ruaccent_package_part", lambda: False)
    monkeypatch.setattr(downloads, "_in_hf_cache", lambda repo, name: True)
    stress = next(m for m in downloads.check()["models"] if m["stage"] == "stress")
    assert stress["cached"] is False and stress["size_mb"] == downloads.RUACCENT_PACKAGE_MB


def test_tts_entry_names_the_vocoder_source(cache):
    """The synthesis entry also says where the vocoder comes from."""
    tts = next(m for m in downloads.check()["models"] if m["stage"] == "tts")
    assert "charactr/vocos-mel-24khz" in tts["what"]


def test_every_synthesis_model_is_described():
    """Each F5 version a person can pick (v2 and v4, normal and fast) has its download entry."""
    tts = [m for m, spec in engines.MODELS.items() if spec["kind"] == "tts"]
    assert set(tts) <= set(downloads.ABOUT) and {"f5-ru-v2", "f5-ru-v4"} <= set(tts)
    assert "v4_winter" in downloads.ABOUT["f5-ru-v4"]["what"]
