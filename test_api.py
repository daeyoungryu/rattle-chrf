from itertools import product, repeat
from random import Random

import pytest
from rattle_chrf import chrf_batch
from sacrebleu.metrics import CHRF


def check_reference(pairs):
    scorer = CHRF()
    expected = [scorer.sentence_score(hyp, [ref]).score for hyp, ref in pairs]
    assert chrf_batch(iter(pairs)) == pytest.approx(expected, abs=1e-12, rel=1e-12)


def test_empty_and_simple():
    assert chrf_batch([]) == []
    assert chrf_batch([("", ""), ("x", ""), ("a", "b"), ("서울 에", "서울에")]) == [
        0.0,
        0.0,
        0.0,
        100.0,
    ]


def test_all_binary_strings_through_four():
    words = ["".join(x) for k in range(5) for x in product("ab", repeat=k)]
    check_reference(list(product(words, repeat=2)))


def test_repeats_whitespace_and_code_points():
    check_reference(
        [
            ("a", "aaaa"),
            ("aaaa", "a"),
            ("서울", "서울시"),
            ("A\u2003B\n\tC", "ABC"),
            ("\xa0", " "),
            ("AbC", "abc"),
            ("é", "é"),
            ("😀😀a😀", "😀a😀a"),
            ("a\x00ab", "a\x00"),
            ("\x00\x00", "\x00"),
            ("\ud801", "\ud801"),
            ("\U0010ffffxyz", "xyz\U0010ffff"),
            ("z" * 4096, "z" * 4095),
            ("abcd" * 1024, "bcda" * 1024),
        ]
    )


def test_multilingual():
    rng = Random(2026)

    def sentence():
        chars = list("Ab가나다\x00\u2003😀💡!?") + ["\t", " ", "e", "́"]
        return "".join(rng.choices(chars, k=rng.randrange(180)))

    check_reference([(sentence(), sentence()) for _ in range(128)])


@pytest.mark.parametrize("pair", ["ab", ("a", 4), (None, "a"), (b"a", "a")])
def test_non_string(pair):
    with pytest.raises(TypeError):
        chrf_batch([pair])


def test_limits():
    with pytest.raises(ValueError, match="4096"):
        chrf_batch([(" " * 4097, "")])
    with pytest.raises(ValueError, match="100000"):
        chrf_batch(repeat(("", ""), 100001))
    with pytest.raises(ValueError, match="16 MiB"):
        chrf_batch(repeat(("a" * 4096, "b" * 4096), 512))


def test_reject_foreign_operation():
    import struct

    import pytest
    import rattle_chrf as local

    with pytest.raises(local.InvalidInput):
        local._send(bytearray(struct.pack("<III", 9999, 0, 0)))
