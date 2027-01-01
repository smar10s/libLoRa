"""Shared pytest configuration for the liblora test suite."""


def pytest_addoption(parser):
    parser.addoption(
        "--no-hardware",
        action="store_true",
        default=False,
        help="Skip hardware interop tests (requires RAK + Pluto).",
    )
