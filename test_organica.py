"""Run with: python test_organica.py   (or pytest)"""
import numpy as np

from organica import Config, Genome, Creatures, World, with_memory_from


def live(cfg, steps=400, seed=0, n=4):
    rng = np.random.default_rng(seed)
    cr = Creatures(cfg, Genome(cfg, seed), n)
    val = rng.choice([-1.0, 1.0], (n, cfg.n_types))
    pres = np.tile(np.arange(12), (n, 1))
    World(cfg, val, pres, rng).run(cr, steps)
    return cr


def test_newborns_are_identical():
    for m in ("none", "episodic", "sdm"):
        cfg = Config(memory=m)
        p = Creatures(cfg, Genome(cfg, 0), 4).approach()
        assert np.allclose(p, p[0])


def test_same_seed_same_life():
    assert np.array_equal(live(Config()).approach(), live(Config()).approach())


def test_no_learning_no_individuality():
    p = live(Config(memory="none", habit_lr=0.0)).approach()
    assert np.allclose(p, 0.5)


def test_episode_counts_match_buffer():
    cr = live(Config(capacity=8))
    for i in range(cr.n):
        held = cr.buf_t[i][cr.buf_t[i] >= 0]
        assert np.array_equal(np.bincount(held, minlength=24), cr.mcnt[i])


def test_reading_phenotype_changes_nothing():
    cr = live(Config(memory="sdm", capacity=128))
    a = cr.approach()
    assert np.array_equal(a, cr.approach())


def test_own_memory_swap_is_identity():
    for m in ("episodic", "sdm"):
        cr = live(Config(memory=m))
        assert np.allclose(with_memory_from(cr, np.arange(cr.n)).approach(), cr.approach())


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
