"""Fast regression lock: the 32 B sf/bw/cr vectors that must keep decoding.

A subset of the Phase 1 gate (``test_vectors.py``), kept separate because it is
much quicker to run.  It pins every 32 B sf/bw/cr combination in the declared
envelope (96 configs); the full short gate also covers the len 1/2 vectors, and
the 255 B set is the ``long`` job.  A failure here is a decoder regression, not
a new finding.
"""

import pytest

from liblora.hw.rak import configs, name_of
from tests.vector_util import decode_vector, vector_path

PASSING = [
    name_of(sf, bw, cr)
    for sf, bw, cr in configs()
]


def test_regression_set_count():
    assert len(PASSING) == 96


@pytest.mark.parametrize("name", PASSING)
def test_passing_vector_regression(name: str):
    iq_path = vector_path(name)
    result = decode_vector(iq_path)
    assert result["decoded"], f"{name}: no decode"
    assert result["match"], (
        f"{name}: payload mismatch\n"
        f"  decoded: {result['payload']}\n"
        f"  expected: {result['expected']}"
    )
    assert result["crc_ok"], f"{name}: CRC failed"
