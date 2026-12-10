"""Sanity tests for childhood.py, evolve.py and llm_agent.py."""
import argparse
import tempfile

import numpy as np

import childhood
import evolve
import llm_agent
from organica import Config, World


def test_held_out_combinations_are_balanced():
    value, cc, sc, train, test = childhood.make_rule(np.random.default_rng(0))
    assert len(train) == 48 and len(test) == 16 and not set(train) & set(test)
    colour, shape = np.divmod(test, childhood.K)
    assert (np.bincount(colour) == 2).all() and (np.bincount(shape) == 2).all()


def test_newborn_brains_are_identical():
    v = childhood.Brains(np.random.default_rng(0)).values()
    assert np.allclose(v, v[0])


def test_genes_stay_in_range():
    rng = np.random.default_rng(0)
    g = rng.random((childhood.N, len(evolve.GENES)))
    for _ in range(20):
        g = evolve.breed(g, rng.random(childhood.N), rng)
    for name, v in evolve.express(g).items():
        low, high = evolve.GENES[name]
        assert v.min() >= low and v.max() <= high


def test_regrowth_keeps_object_count():
    rng = np.random.default_rng(0)
    value, _, _, train, _ = childhood.make_rule(rng)
    brains = childhood.Brains(rng)
    n = childhood.N
    w = World(Config(turnover=0.4), np.tile(value, (n, 1)), np.tile(train, (n, 1)), rng)
    before = (w.cells >= 0).sum(axis=1)
    w.run(brains, 500)
    assert np.array_equal((w.cells >= 0).sum(axis=1), before)
    assert np.isin(w.cells[w.cells >= 0], train).all()


def test_llm_harness_resumes_to_the_same_life():
    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
        class Always:
            model = "always"

            def __init__(self, stop=None):
                self.calls, self.stop = 0, stop

            def __call__(self, system, user):
                self.calls += 1
                if self.calls == self.stop:
                    raise KeyboardInterrupt
                return "EAT"

        args = lambda d: argparse.Namespace(out=d, steps=30, reflect=10)
        whole = llm_agent.live("child with caregiver", 1, 0, Always(), args(d1))
        try:
            llm_agent.live("child with caregiver", 1, 0, Always(stop=17), args(d2))
        except KeyboardInterrupt:
            pass
        resumed = llm_agent.live("child with caregiver", 1, 0, Always(), args(d2))
        assert whole == resumed


def test_llm_reply_parsing():
    assert llm_agent.parse("I could eat it, but no. LEAVE") == "LEAVE"
    assert llm_agent.parse("Eat.") == "EAT"
    assert llm_agent.parse("hmm") is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
