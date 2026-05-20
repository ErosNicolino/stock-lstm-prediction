import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.pipeline import StockDataPipeline
from src.data.synthetic import generate_synthetic_ohlcv


@pytest.fixture
def split():
    pipeline = StockDataPipeline(
        symbol="TEST",
        start_date="2020-01-01",
        end_date="2023-12-31",
        sequence_length=60,
        train_ratio=0.8,
        val_ratio=0.1,
    )
    df = generate_synthetic_ohlcv(start_date="2020-01-01", end_date="2023-12-31")
    return pipeline.run(df_input=df)


def test_split_shapes_consistent(split):
    assert split.X_train.shape[1] == 60
    assert split.X_train.shape[2] == split.X_val.shape[2] == split.X_test.shape[2]


def test_train_larger_than_val(split):
    assert len(split.X_train) > len(split.X_val)


def test_no_none_splits(split):
    for arr in [split.X_train, split.y_train, split.X_val, split.y_val, split.X_test, split.y_test]:
        assert arr is not None


def test_values_normalized(split):
    # scaler é fit só no treino; val/test podem ter valores fora de [0,1] por design
    # só garantimos que o treino não tem NaN e está em escala razoável
    assert not np.isnan(split.X_train).any()
    assert split.X_train.min() > -10
    assert split.X_train.max() < 10


def test_dates_chronological(split):
    if len(split.dates_train) > 1:
        assert split.dates_train[0] < split.dates_train[-1]
    assert split.dates_train[-1] < split.dates_val[0]
    assert split.dates_val[-1] < split.dates_test[0]
