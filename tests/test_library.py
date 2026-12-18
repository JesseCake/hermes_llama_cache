"""Freshness, save-on-second-sight and eviction."""

from conftest import plugin

lib_mod = plugin("library")
Settings, Library = lib_mod.Settings, lib_mod.Library
H = 3600.0
ROOT = "http://llama:8080"


def lib(tmp_path):
    return Library(tmp_path / "index.json")


def test_saved_on_second_sighting(tmp_path):
    lib_ = lib(tmp_path)
    s = Settings(save_after_seen=2)
    assert not lib_.note_seen(ROOT, "a", s, now=0)
    assert lib_.note_seen(ROOT, "a", s, now=10)


def test_old_sightings_are_forgotten(tmp_path):
    lib_ = lib(tmp_path)
    s = Settings(save_after_seen=2)
    lib_.note_seen(ROOT, "a", s, now=0)
    assert not lib_.note_seen(ROOT, "a", s, now=8 * 24 * H)


def test_files_fill_then_least_fresh_is_replaced(tmp_path):
    lib_ = lib(tmp_path)
    s = Settings(max_snapshots=2, half_life_hours=24)
    f1, ev = lib_.choose_file(ROOT, s, now=0)
    assert ev is None
    lib_.add(ROOT, "daily", f1, 100, 1, "voice", now=0)
    f2, ev = lib_.choose_file(ROOT, s, now=0)
    assert ev is None and f2 != f1
    lib_.add(ROOT, "oneoff", f2, 100, 1, "test", now=0)
    for t in range(5):  # "daily" is used five times
        lib_.used(ROOT, "daily", s, now=t * H)
    f3, ev = lib_.choose_file(ROOT, s, now=10 * H)
    assert (f3, ev) == (f2, "oneoff")
    lib_.add(ROOT, "new", f3, 100, 1, "new", now=10 * H)
    assert lib_.lookup(ROOT, "oneoff") is None and lib_.lookup(ROOT, "daily")


def test_freshness_halves_every_half_life(tmp_path):
    assert lib_mod.decayed(8.0, 0, 48 * H, 24) == 2.0


def test_saving_clears_the_sighting_count(tmp_path):
    lib_ = lib(tmp_path)
    s = Settings(save_after_seen=2)
    lib_.note_seen(ROOT, "a", s, now=0)
    lib_.add(ROOT, "a", "f.bin", 1, 1, "x", now=1)
    assert "a" not in lib_.snapshot()["servers"][ROOT]["seen"]


def test_settings_from_config():
    s = Settings.from_config({"max_snapshots": "4", "half_life_hours": 12, "enabled": False})
    assert (s.max_snapshots, s.half_life_hours, s.enabled, s.save_after_seen) == (4, 12.0, False, 1)
    assert Settings.from_config(None) == Settings()


def test_drop_date_setting():
    assert not Settings().drops_date("supernova_intercom")
    s = Settings.from_config({"drop_date": ["supernova_intercom"]})
    assert s.drops_date("supernova_intercom") and not s.drops_date("telegram")
    assert Settings.from_config({"drop_date": True}).drops_date("telegram")
