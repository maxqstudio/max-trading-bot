import asyncio

from test_bot_runtime import runtime
from test_paper_calibration import trade
from backend.core.models import Bar, utc_now_ms
from backend.ml.training import training_readiness


def test_empty_training_is_explained_and_manual_request_is_rejected(runtime, monkeypatch):
    orch, client = runtime
    monkeypatch.setattr(orch, "calibrate_from_paper", lambda **kw: (_ for _ in ()).throw(
        AssertionError("Unavailable training must not be scheduled")))
    response = client.get("/api/ml")
    assert response.status_code == 200
    status = response.json()["training"]
    assert status["can_train"] is False
    assert status["samples"] == 0 and status["required_samples"] == 1800
    assert status["status"] == "WAITING_SAMPLES"
    assert status["historical_replay_available"] is True
    assert status["can_prepare"] is False
    assert status["reason"]
    assert client.post("/api/ml/calibrate").status_code == 409
    assert orch._training_task is None


def test_status_counts_current_raw_samples_instead_of_last_training_snapshot(runtime):
    orch, client = runtime
    async def populate():
        await orch.db.save_trade(trade(orch, 1, model="", probability=None))
        await orch.db.save_trade(trade(orch, 2, origin="SIMULATOR"))
        await orch.db.save_trade(trade(orch, 3, fp="old-configuration"))
        await orch.db.save_trade(trade(orch, 4).model_copy(update={"paper_book": "ML"}))
    asyncio.run(populate())
    orch.calibration_status["paper_trades"] = 999
    data = client.get("/api/ml").json()
    assert data["training"]["samples"] == 1
    assert data["training"]["can_train"] is False


def test_history_window_does_not_turn_candles_into_training_samples(runtime):
    orch, client = runtime
    now = utc_now_ms() // 1000
    asyncio.run(orch.db.save_bars([
        Bar(symbol="XAUUSD", timestamp=now-days*86400, open=2600, high=2601, low=2599, close=2600)
        for days in (1, 2, 29)]))
    data = client.get("/api/ml").json()
    assert data["coverage"][0]["bars"] == 3
    assert data["history_window"][0]["bars"] == 2
    assert data["training"]["samples"] == 0


def test_readiness_requires_independent_entry_times_before_training(runtime):
    from backend.ml.filter import Sample
    orch, _ = runtime
    samples = [Sample([.1], 100, 110, 1.)] * 1800
    status = training_readiness(samples, orch.config)
    assert status["can_train"] is False
    samples = [Sample([.1], 100+i, 110+i, 1.) for i in range(1800)]
    assert training_readiness(samples, orch.config)["can_train"] is True


def test_active_training_cannot_be_triggered_again(runtime):
    orch, client = runtime
    async def locked_status():
        async with orch._calibration_lock:
            return await orch.get_training_status()
    status = asyncio.run(locked_status())
    assert status["status"] == "TRAINING" and status["can_train"] is False
