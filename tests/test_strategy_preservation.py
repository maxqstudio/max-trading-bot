"""Owner requirement: changing the learning stack must not change existing strategies."""
import hashlib
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_existing_strategy_source_and_parameters_are_unchanged():
    original = json.loads((ROOT/"tests/fixtures/strategy-baseline.json").read_text(encoding="utf-8"))
    for path,digest in original["files"].items():
        assert hashlib.sha256((ROOT/path).read_text(encoding="utf-8").encode()).hexdigest()==digest,path
    config = yaml.safe_load((ROOT/"config/default.yaml").read_text(encoding="utf-8"))
    for section,values in original["config"].items():
        assert config[section]==values,section
