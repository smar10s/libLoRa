"""Tests for the bounded on-device receiver timeout."""

from liblora.hw.rak import receiver_timeout_s


def test_receiver_timeout_known_values():
    expected = {
        (12, 125_000, 1, 255): 61.70,
        (12, 125_000, 4, 255): 66.72,
        (7, 125_000, 1, 255): 50.48,
    }
    for cfg, want in expected.items():
        assert abs(receiver_timeout_s(*cfg) - want) < 0.1


def test_receiver_timeout_is_bounded():
    for cfg in [(12, 125_000, 1, 255), (12, 125_000, 4, 255), (7, 125_000, 1, 255)]:
        assert receiver_timeout_s(*cfg) < 90.0


def test_receiver_timeout_grows_with_sf():
    assert receiver_timeout_s(12, 125_000, 1, 255) > receiver_timeout_s(7, 125_000, 1, 255)


def test_receiver_timeout_grows_with_payload_length():
    assert receiver_timeout_s(12, 125_000, 1, 255) > receiver_timeout_s(12, 125_000, 1, 32)
