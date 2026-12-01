from pathlib import Path

import numpy as np
import pytest

from backend.ml.filter import CatBoostFilter, Sample, purged_split


def samples(n=180):
    return [Sample(features=[float(i % 7), float(i % 3)], start=1000 + i * 60,
                   end=1000 + i * 60 + 180, pnl_r=1.5 if i % 3 else -1.1)
            for i in range(n)]


def test_purge_uses_label_end_and_keeps_equal_timestamps_together():
    data = samples()
    data.insert(90, Sample(features=[1., 2.], start=data[90].start,
                           end=data[90].end, pnl_r=1.))
    train, test = purged_split(data, data[90].start, data[-1].end + 1, embargo_sec=60)
    assert train and test
    assert max(s.end for s in train) + 60 < min(s.start for s in test)
    assert not {s.start for s in train} & {s.start for s in test}


def test_missing_model_blocks_instead_of_inventing_a_probability():
    model = CatBoostFilter()
    assert not model.trained
    with pytest.raises(RuntimeError, match="not loaded"):
        model.predict([1., 2.])


def test_native_model_predictions_round_trip_and_integrity(tmp_path: Path):
    from catboost import CatBoostClassifier

    x = np.asarray([s.features for s in samples()])
    y = np.asarray([int(s.pnl_r > 0) for s in samples()])
    model = CatBoostFilter()
    model.model = CatBoostClassifier(iterations=12, depth=2, random_seed=42,
                                    task_type="CPU", thread_count=1, verbose=False, allow_writing_files=False)
    model.model.fit(x, y)
    model.metadata = {"feature_names": ["a", "b"], "model_id": "test-model",
                      "offline_passed": True, "trained_through": 11000,
                      "config_fingerprint": "test-config"}
    model.save(tmp_path)
    restored = CatBoostFilter.load(tmp_path, expected_features=["a", "b"])
    assert restored.predict([1., 2.]) == model.predict([1., 2.])
    assert restored.predict([1., 2.]) == restored.predict([1., 2.])
    with pytest.raises(ValueError, match="feature"):
        restored.predict([1.])
    with pytest.raises(ValueError, match="finite"):
        restored.predict([np.nan, 2.])
    (tmp_path / "model.cbm").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="integrity"):
        CatBoostFilter.load(tmp_path, expected_features=["a", "b"])
