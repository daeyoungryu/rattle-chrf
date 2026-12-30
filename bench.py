"""Compare with SacreBLEU CHRF.sentence_score using default settings."""

from random import Random

from sacrebleu.metrics import CHRF

_SCORER = CHRF()


def inputs(small: bool):
    """One pair of 16 or 512 pairs of 128 Unicode code points per side."""
    n, length = (1, 16) if small else (512, 128)
    rng = Random(2117)
    alphabet = "가나다라마바사서울시간abcde ABCDE  몇가지말12345!?"
    pairs = []
    for _ in range(n):
        ref = "".join(rng.choices(alphabet, k=length))
        hyp = "".join(rng.choice(alphabet) if rng.random() < 0.2 else c for c in ref)
        pairs.append((hyp, ref))
    return pairs


def reference(data):
    return [_SCORER.sentence_score(hyp, [ref]).score for hyp, ref in data]


if __name__ == "__main__":
    from statistics import median
    from time import perf_counter_ns

    import pytest
    from rattle_chrf import chrf_batch

    for small in (True, False):
        data = inputs(small)
        expected = reference(data)
        funcs = [reference, chrf_batch] + [
            globals()[key] for key in ["other", "baseline"] if key in globals()
        ]
        times = {f.__name__: [] for f in funcs}
        for i in range(13):
            for f in funcs if i % 2 else reversed(funcs):
                t = perf_counter_ns()
                answer = f(data)
                ms = (perf_counter_ns() - t) / 1e6
                if answer != expected:
                    assert answer == pytest.approx(expected, abs=1e-12, rel=1e-12)
                if i:
                    times[f.__name__].append(ms)
        print(
            "small" if small else "large",
            "median ms",
            {key: median(vals) for key, vals in times.items()},
        )
