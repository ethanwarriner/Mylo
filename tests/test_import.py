"""Verify Mylo's public subpackages."""

import mylo


# Verify that every expected subpackage is accessible through Mylo and included in its public exports
def test_subpackage_access():
    packages = [
        "classification",
        "metrics",
        "model_selection",
        "preprocessing",
        "regression",
    ]

    for name in packages:
        assert hasattr(mylo, name)
        assert name in mylo.__all__
