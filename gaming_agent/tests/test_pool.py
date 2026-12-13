"""The test-game pool: lookup order, an unknown game, a game scored without the competition's games.json, and the staged dataset layout."""
import json, os, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from lv.pool import find_game


def _root(tmp, name, ids):
    r = Path(tmp) / name
    (r / "assets").mkdir(parents=True)
    (r / "games.json").write_text(json.dumps({"games": {i: {"title": i, "entry": f"X/{i}/index.html", "scoring": {"reference": 1}} for i in ids}}))
    return r


def test_competition_first_then_pool_then_error():
    with tempfile.TemporaryDirectory() as tmp:
        data, pool = _root(tmp, "data", ["off_line"]), _root(tmp, "pool", ["pool_2048", "off_line"])
        spec, assets = find_game(data, "off_line", pool)
        assert assets == data / "assets"                                  # the competition's copy wins
        spec, assets = find_game(data, "pool_2048", pool)
        assert spec["title"] == "pool_2048" and assets == pool / "assets"
        try:
            find_game(data, "nope", pool)
            assert False
        except KeyError as e:
            assert "GGA_POOL" in str(e)
        try:
            find_game(data, "pool_2048", None)                              # no pool set: the pool game is unknown
            assert False
        except KeyError:
            pass


def test_scorer_takes_the_spec_of_a_pool_game():
    import scorer
    s = scorer.Scorer("pool_2048", {"metric": "score", "direction": "maximize", "reference": 1})
    assert not s.supported and s.reference == 1


def test_staged_pool_matches_its_games_json():
    sys.path.insert(0, str(HERE / "kaggle_nb"))
    import make_pool
    if not make_pool.SRC.exists():
        return                                                               # game_pool/ is a local clone folder
    make_pool.build()
    games = json.loads((make_pool.OUT / "games.json").read_text())["games"]
    assert len(games) == len(make_pool.GAMES) and all(k.startswith("pool_") for k in games)
    for k, g in games.items():
        assert (make_pool.OUT / "assets" / g["entry"]).exists(), k
        assert g["description"] and g["controls"] and g["scoring"]["direction"] == "maximize"
    assert not list((make_pool.OUT / "assets").rglob(".git")), "no git folders in the dataset"
    assert (make_pool.OUT / "LICENSES.md").exists() and json.loads((make_pool.OUT / "dataset-metadata.json").read_text())["id"].endswith("/gga-game-pool")


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok  ", n)
