from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from catboost import CatBoostClassifier


@dataclass(frozen=True)
class Sample:
    features: list[float]
    start: int
    end: int
    pnl_r: float


def purged_split(samples: list[Sample], start: int, stop: int, embargo_sec: int = 60):
    train = [s for s in samples if s.end + embargo_sec < start]
    test = [s for s in samples if start <= s.start < stop and s.end < stop]
    return train, test


class CatBoostFilter:
    def __init__(self) -> None:
        self.model: CatBoostClassifier | None = None
        self.metadata: dict[str, Any] = {}

    @property
    def trained(self) -> bool:
        return self.model is not None and self.metadata.get("offline_passed") is True

    def predict(self, features: list[float]) -> float:
        if not self.trained:
            raise RuntimeError("CatBoost model not loaded or offline validation failed")
        if len(features) != len(self.metadata["feature_names"]):
            raise ValueError("Model feature schema mismatch")
        if not np.isfinite(features).all():
            raise ValueError("Features must be finite")
        p = float(self.model.predict_proba([features])[0, 1])
        calibration = self.metadata.get("calibration")
        if calibration:
            logit = np.log(np.clip(p,1e-8,1-1e-8)/(1-np.clip(p,1e-8,1-1e-8)))
            z = float(np.clip(calibration["coef"]*logit+calibration["intercept"],-700,700))
            p = 1/(1+np.exp(-z))
        return float(p)

    def save(self, directory: Path) -> None:
        if self.model is None:
            raise RuntimeError("No model to save")
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / "model.cbm"
        self.model.save_model(str(target), format="cbm")
        self.metadata["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
        (directory / "report.json").write_text(json.dumps(self.metadata, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, *, expected_features: list[str]) -> CatBoostFilter:
        report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        target = directory / "model.cbm"
        if hashlib.sha256(target.read_bytes()).hexdigest() != report.get("sha256"):
            raise ValueError("Model integrity check failed")
        if report.get("feature_names") != expected_features:
            raise ValueError("Model feature schema mismatch")
        if report.get("offline_passed") is not True:
            raise ValueError("Model did not pass offline gates")
        model = cls()
        model.model = CatBoostClassifier()
        model.model.load_model(str(target), format="cbm")
        model.metadata = report
        if len(model.model.feature_names_) != len(expected_features):
            raise ValueError("Model feature count mismatch")
        return model

    def diagnostics(self) -> dict[str, Any]:
        return {"type": "CatBoostClassifier", "trained": self.trained, **self.metadata}
