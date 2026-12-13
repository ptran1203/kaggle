"""The ids of the pool games (kaggle_nb/make_pool.py), for tests."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kaggle_nb"))


def ids():
    import make_pool
    return ["pool_" + g[0] for g in make_pool.GAMES]
