from pathlib import Path

import pandas as pd

import app


def test_house_data_has_required_columns():
    data = pd.read_csv(app.DATA_PATH)
    assert set(app.FEATURES + [app.TARGET]).issubset(data.columns)


def test_model_training_uses_expected_features():
    model, X_test, y_test = app.train_model()
    assert list(model.feature_names_in_) == app.FEATURES
    assert len(X_test) == len(y_test)


def test_validation_rejects_invalid_area():
    assert app.validate_inputs(0, 4, 2, 3, 2) is not None


def test_validation_accepts_valid_inputs():
    assert app.validate_inputs(7420, 4, 2, 3, 2) is None


def test_model_artifact_is_created():
    app.train_model()
    assert Path(app.MODEL_PATH).exists()
