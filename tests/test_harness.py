"""The full run path: training works, repeats exactly and never overwrites a result."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

import temporal_fl.runner as runner
from temporal_fl.config import TrainingConfig
from temporal_fl.data.datasets import load_synthetic
from temporal_fl.federation.client import local_update
from temporal_fl.federation.updates import flatten_parameters
from temporal_fl.metrics.cost import COST_KEYS
from temporal_fl.registry import DATASETS, MODELS
from temporal_fl.runner import FinishedRunError, resolve_device, run_experiment

LEARNING_RUN = {"num_clients": 4, "rounds": 15}


def _runtime(device: torch.device) -> dict:
    return {"device": str(device), "deterministic": True}


def _summary(run_dir: Path) -> dict:
    return json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))


def _metrics(run_dir: Path) -> str:
    return (run_dir / "metrics.jsonl").read_text(encoding="utf-8")


def _outcome(run_dir: Path) -> list[dict]:
    """The per-round records without timing fields, which differ between identical runs."""
    records = [json.loads(line) for line in _metrics(run_dir).splitlines()]
    return [{k: v for k, v in record.items() if k not in COST_KEYS} for record in records]


def test_training_learns_on_each_device(write_config, results, device):
    path = write_config(
        federation=LEARNING_RUN,
        training={"batch_size": 16, "lr": 0.1},
        runtime=_runtime(device),
    )
    summary = _summary(run_experiment(path, 0))
    assert summary["status"] == "completed"
    assert summary["rounds_completed"] == 15
    assert summary["final_test_accuracy"] > 0.9  # three classes: chance is about 0.33


def test_same_seed_repeats_exactly_on_each_device(write_config, tmp_path, monkeypatch, device):
    path = write_config(runtime=_runtime(device))
    outputs = []
    for folder in ("first", "second"):
        monkeypatch.setenv("RESULTS_DIR", str(tmp_path / folder))
        outputs.append(_outcome(run_experiment(path, 0)))
    assert outputs[0] == outputs[1]


def test_different_seeds_differ(write_config, results):
    path = write_config()
    assert _outcome(run_experiment(path, 0)) != _outcome(run_experiment(path, 1))


def test_settings_that_differ_never_share_a_folder(write_config, results):
    first = run_experiment(write_config(training={"batch_size": 16, "lr": 0.01}), 0)
    second = run_experiment(write_config(training={"batch_size": 16, "lr": 0.02}), 0)
    assert first != second
    assert first.is_dir() and second.is_dir()


def test_evaluation_interval_always_covers_the_last_round(write_config, results):
    run_dir = run_experiment(write_config(evaluation={"every_rounds": 2}), 0)
    records = [json.loads(line) for line in _metrics(run_dir).splitlines()]
    assert ["test_accuracy" in record for record in records] == [False, True, True]


def test_finished_run_from_this_commit_is_skipped(write_config, results, monkeypatch):
    path = write_config()
    run_dir = run_experiment(path, 0)
    state = {"commit": "abc123", "dirty": False}
    provenance = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
    provenance["git"] = state
    (run_dir / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
    monkeypatch.setattr(runner, "git_state", lambda: state)
    original = _metrics(run_dir)
    assert run_experiment(path, 0) == run_dir
    assert _metrics(run_dir) == original
    (run_dir / "metrics.jsonl").write_text("damaged", encoding="utf-8")
    with pytest.raises(FinishedRunError, match="damaged"):
        run_experiment(path, 0)
    assert _metrics(run_dir) == "damaged"


@pytest.mark.parametrize(
    "state",
    [
        {"commit": "different", "dirty": False},
        {"commit": "abc123", "dirty": True},
        {"commit": None, "dirty": True},
    ],
)
def test_finished_run_is_not_replaced_by_other_code(write_config, results, monkeypatch, state):
    path = write_config()
    run_dir = run_experiment(path, 0)
    provenance = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
    provenance["git"] = {"commit": "abc123", "dirty": False}
    (run_dir / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
    monkeypatch.setattr(runner, "git_state", lambda: state)
    with pytest.raises(FinishedRunError):
        run_experiment(path, 0)


def test_finished_run_from_a_dirty_checkout_is_not_reused(write_config, results, monkeypatch):
    path = write_config()
    run_dir = run_experiment(path, 0)
    provenance_path = run_dir / "provenance.json"
    saved = json.loads(provenance_path.read_text(encoding="utf-8"))
    saved["git"] = {"commit": "abc123", "dirty": True}
    provenance_path.write_text(json.dumps(saved), encoding="utf-8")
    monkeypatch.setattr(runner, "git_state", lambda: {"commit": "abc123", "dirty": False})
    with pytest.raises(FinishedRunError, match="saved Git state"):
        run_experiment(path, 0)


def test_unfinished_run_is_restarted(write_config, results):
    path = write_config()
    run_dir = run_experiment(path, 0)
    expected = _outcome(run_dir)
    (run_dir / "summary.json").unlink()
    (run_dir / "metrics.jsonl").write_text("partial", encoding="utf-8")
    run_experiment(path, 0)
    assert _outcome(run_dir) == expected


def test_results_location_comes_from_the_environment(write_config, results):
    run_dir = run_experiment(write_config(), 0)
    assert results in run_dir.parents


def test_missing_gpu_fails_instead_of_falling_back(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto").type == "cpu"
    with pytest.raises(RuntimeError, match="not available"):
        resolve_device("cuda")


def test_client_update_is_local_minus_global(device):
    data = load_synthetic(
        None, data_seed=0, num_train=32, num_test=8, num_classes=3, input_shape=[1, 8, 8], noise=0.5
    ).to(device)
    model = MODELS.build(
        "small_cnn", {"channels": [2], "hidden": 4}, data.input_shape, data.num_classes
    ).to(device)
    start = flatten_parameters(model).clone()
    training = TrainingConfig(local_epochs=1, batch_size=8, lr=0.1, momentum=0.0, weight_decay=0.0)
    update, loss = local_update(model, start, data.train_x, data.train_y, training)
    assert torch.allclose(start + update, flatten_parameters(model))
    assert update.abs().sum() > 0
    assert loss > 0


@pytest.mark.parametrize(
    ("name", "channels", "shape"),
    [("small_cnn", [4, 8], (1, 28, 28)), ("cifar_cnn", [4, 8, 16], (3, 32, 32))],
)
def test_models_accept_their_dataset_shape(device, name, channels, shape):
    model = MODELS.build(name, {"channels": channels, "hidden": 8}, shape, 10).to(device)
    assert model(torch.zeros(2, *shape, device=device)).shape == (2, 10)


def test_synthetic_data_is_reproducible():
    settings = dict(
        data_seed=3, num_train=8, num_test=4, num_classes=2, input_shape=[1, 4, 4], noise=0.1
    )
    first = DATASETS.build("synthetic", settings, None)
    second = DATASETS.build("synthetic", settings, None)
    assert torch.equal(first.train_x, second.train_x)
    assert torch.equal(first.test_y, second.test_y)
