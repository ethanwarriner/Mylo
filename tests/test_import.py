def test_mylo_import():
    import mylo

    assert mylo.__name__ == "mylo"


def test_subpackage_access():
    import mylo

    assert mylo.regression.__name__ == "mylo.regression"
    assert mylo.metrics.__name__ == "mylo.metrics"
    assert mylo.model_selection.__name__ == "mylo.model_selection"


def test_public_exports():
    import mylo

    for name in ["regression", "metrics", "model_selection"]:
        assert name in mylo.__all__
