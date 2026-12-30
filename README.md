# rattle-chrf

Compute one sentence-level chrF2 score per (hypothesis, reference) pair. The defaults match [SacreBLEU CHRF](https://github.com/mjpost/sacrebleu/blob/master/sacrebleu/metrics/chrf.py) with a single reference, case-sensitive character orders 1–6, beta 2 and no word n-grams. Scores use only orders present on both sides. The result is zero when either side has no remaining characters.

```python
from rattle_chrf import chrf_batch

scores = chrf_batch([("서울 에", "서울에"), ("a", "b")])
assert scores == [100.0, 0.0]
```

The Python adapter removes whitespace using `str.split()` and preserves all other code points without normalization. Each side can contain up to 4,096 code points before filtering. Each call accepts up to 100,000 pairs and 16 MiB of encoded records. Corpus aggregation, multiple references, chrF++ and alternate smoothing are outside this API.

The worker sorts six-character prefixes once per pair and counts clipped overlaps over each prefix length. The local contract covers the minimum of two occurrence counts. Tests compare complete scores with SacreBLEU, including repeated characters, empty strings, multilingual text and embedded NULs.

## Install

Use Python 3.10 or newer on Linux x86-64 with AVX2. For a source build, install the [pinned rattleup toolchain](https://github.com/mikamika06/rattleup/releases/tag/rattle-3237c1496) and put its `bin` directory on PATH. The expected SHA-256 of `rattle-x86_64-linux.tar.zst` is `71fce15c5c67b74e81a5236d9e5d1a3018adb6ad7244cd82bafa6cd810b3d78f`. Use the compiler and standard library from this same unofficial distribution.

From this directory in a virtual environment, run

```sh
python -m pip install .
```

The wheel contains a dedicated worker and its notices. It requires neither the compiler nor any other Python package at runtime. Use batches of trusted local data. Each call that reaches the worker starts a fresh process. Small inputs can be faster in Python.

## Test

The test extra installs reference implementations. Use CPython 3.12 for these tests. Some reference libraries require a newer version than the runtime minimum.

```sh
python -m pip install '.[test]'
python -I -m pytest --import-mode=importlib -q test_api.py
```

The compiler checks 2 local postconditions in `main.rt`. The contracts apply to the annotated helpers. Tests cover the surrounding algorithm, Python conversion and worker protocol. The build runs `rattle-run --proved --release`. A successful build does not establish end-to-end correctness.

Run `python -I bench.py` after installing the test dependencies to compare the reference and installed worker on both bundled inputs. Each timed call includes the Python adapter and process startup.

This standalone distribution uses the binary protocol of [rattle-seqmetrics](https://github.com/daeyoungryu/rattle-seqmetrics/tree/d42950976fb83b676985e085d0d16c4b4dd2bd37). It has its own source, distribution name and executable. The project source is MIT licensed. Bundled runtime components retain their own notices.

## Runtime attribution

Rattle  
Copyright 2026 Anthropic PBC

This product includes software developed at Anthropic PBC.
