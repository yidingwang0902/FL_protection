"""Configs load, and unknown keys are rejected."""

from __future__ import annotations

import pytest
import yaml

from temporal_fl.config import load_config, load_variants, run_identity, run_settings
from temporal_fl.paths import CONFIG_DIR
from temporal_fl.registry import ConfigError, Registry

FEDERATION = {"num_clients": 4, "rounds": 3}


@pytest.mark.parametrize("dataset", ["synthetic", "fashion_mnist", "cifar10"])
def test_dataset_files_load(write_config, dataset):
    config = load_config(write_config(include=[f"datasets/{dataset}.yaml"]))
    assert config.dataset.name == dataset


def test_smoke_experiment_loads():
    clean, attacked = load_variants(CONFIG_DIR / "experiments" / "e0_smoke.yaml")
    assert clean.name == attacked.name == "e0_smoke_randomized"
    assert clean.seeds == attacked.seeds == [0]
    assert clean.federation.num_clients == 4
    assert clean.training.lr == 0.01  # inherited from base.yaml
    assert clean.attack.num_malicious == 0
    assert attacked.attack.num_malicious == 1
    assert attacked.attack.start_round == 2


def test_unknown_top_level_key_is_rejected(write_config):
    with pytest.raises(ConfigError, match="roundz"):
        load_config(write_config(roundz=5))


def test_unknown_nested_key_is_rejected(write_config):
    with pytest.raises(ConfigError, match="roundz"):
        load_config(write_config(federation={**FEDERATION, "roundz": 5}))


def test_missing_setting_is_rejected(write_config):
    with pytest.raises(ConfigError, match="missing keys"):
        load_config(write_config(include=[]))  # no dataset or model anywhere


def test_float_written_as_yaml_string_is_rejected(write_config):
    # PyYAML reads 1e-3 as a string, not a number.
    with pytest.raises(ConfigError, match="training.lr"):
        load_config(write_config(training={"lr": yaml.safe_load("1e-3")}))


def test_integer_accepted_as_float(write_config):
    config = load_config(write_config(training={"batch_size": 16, "momentum": 0}))
    assert isinstance(config.training.momentum, float)


def test_params_are_replaced_not_merged(write_config):
    dirichlet = {"name": "dirichlet", "params": {"alpha": 0.5, "min_samples": 2}}
    iid = {"name": "iid", "params": {"min_samples": 3}}
    config = load_config(write_config(federation={**FEDERATION, "partition": dirichlet}))
    assert config.federation.partition.params == dirichlet["params"]
    config = load_config(write_config(federation={**FEDERATION, "partition": iid}))
    assert config.federation.partition.params == iid["params"]


def test_unknown_component_is_rejected(write_config):
    with pytest.raises(ConfigError, match="unknown defence"):
        load_config(write_config(defence={"name": "nonsense", "params": {}}))


def test_unknown_component_setting_is_rejected(write_config):
    with pytest.raises(ConfigError, match="unknown settings"):
        load_config(write_config(defence={"name": "fedavg", "params": {"beta": 0.3}}))


def test_missing_component_setting_is_rejected(write_config):
    partition = {"name": "dirichlet", "params": {"min_samples": 2}}
    with pytest.raises(ConfigError, match="alpha"):
        load_config(write_config(federation={**FEDERATION, "partition": partition}))


def test_clean_run_cannot_have_malicious_clients(write_config):
    attack = {"name": "none", "num_malicious": 1, "start_round": 1, "params": {}}
    with pytest.raises(ConfigError, match="does not fit"):
        load_config(write_config(attack=attack))


def test_start_round_must_fall_inside_the_run(write_config):
    attack = {"name": "none", "num_malicious": 0, "start_round": 99, "params": {}}
    with pytest.raises(ConfigError, match="start_round"):
        load_config(write_config(attack=attack))


def test_seed_must_be_declared(write_config):
    config = load_config(write_config())
    with pytest.raises(ConfigError, match="seed 7"):
        run_settings(config, 7)


def test_python_defaults_for_settings_are_refused():
    registry = Registry("thing")

    def component(*, setting=1):
        return setting

    with pytest.raises(ValueError, match="belong in YAML"):
        registry.register("component")(component)


def _changed_leaves(settings, path=()):
    for key, value in settings.items():
        if isinstance(value, dict) and value:
            yield from _changed_leaves(value, (*path, key))
        else:
            yield (*path, key)


def test_changing_any_setting_changes_the_run_identity(write_config):
    settings = run_settings(load_config(write_config()), 0)
    seen = {run_identity(settings)}
    leaves = list(_changed_leaves(settings))
    for leaf in leaves:
        changed = yaml.safe_load(yaml.safe_dump(settings))
        target = changed
        for key in leaf[:-1]:
            target = target[key]
        target[leaf[-1]] = "changed"
        seen.add(run_identity(changed))
    assert len(seen) == len(leaves) + 1


def test_adding_seeds_keeps_existing_run_identities(write_config):
    before = run_settings(load_config(write_config(seeds=[0])), 0)
    after = run_settings(load_config(write_config(seeds=[0, 1, 2])), 0)
    assert run_identity(before) == run_identity(after)


def test_grid_expands_every_combination(write_config):
    grid = {
        "defence": [
            {"name": "fedavg", "params": {}},
            {"name": "median", "params": {}},
            {"name": "trimmed_mean", "params": {"trim_fraction": 0.2}},
        ],
        "training": [{"lr": 0.01}, {"lr": 0.02}],
    }
    variants = load_variants(write_config(grid=grid))
    assert len(variants) == 6
    assert {(variant.defence.name, variant.training.lr) for variant in variants} == {
        (defence, lr) for defence in ("fedavg", "median", "trimmed_mean") for lr in (0.01, 0.02)
    }


def test_grid_variants_have_different_identities(write_config):
    grid = {"training": [{"lr": 0.01}, {"lr": 0.02}]}
    first, second = load_variants(write_config(grid=grid))
    assert run_identity(run_settings(first, 0)) != run_identity(run_settings(second, 0))


def test_every_grid_variant_is_validated(write_config):
    grid = {"defence": [{"name": "fedavg", "params": {}}, {"name": "nonsense", "params": {}}]}
    with pytest.raises(ConfigError, match="nonsense"):
        load_variants(write_config(grid=grid))


def test_a_grid_needs_a_chosen_variant(write_config):
    grid = {"training": [{"lr": 0.01}, {"lr": 0.02}]}
    with pytest.raises(ConfigError, match="2 variants"):
        load_config(write_config(grid=grid))


def test_unscheduled_runs_keep_original_settings_and_identity(write_config):
    standard = run_settings(load_config(write_config()), 0)
    explicit = run_settings(load_config(write_config(attack_pause=None, benign_shift=None)), 0)
    assert standard == explicit
    assert "attack_pause" not in standard and "benign_shift" not in standard


def test_invalid_intervention_is_rejected(write_config):
    with pytest.raises(ConfigError, match="attack_pause"):
        load_config(write_config(attack_pause={"start_round": 2, "end_round": 3}))
    with pytest.raises(ConfigError, match="benign_shift"):
        load_config(write_config(benign_shift={"round": 2, "clients": [1, 1], "fraction": 0.5}))


@pytest.mark.parametrize(("name", "total"), [
    ("e1_stealth_audit", 6), ("e2_main_comparison", 108), ("e3_heterogeneity", 96),
    ("e3_heterogeneity_cifar10", 96), ("e4_ablation", 54), ("e5_protection_phase", 144),
    ("e6_composition", 42), ("e7_adaptive_frontier", 81), ("e8_sensitivity", 96),
    ("e9_scale", 42), ("e9_scale_femnist", 42),
])
def test_randomized_grids_pair_each_attack_with_exactly_one_clean_run(name, total):
    plan = yaml.safe_load((CONFIG_DIR / "scenarios/recorded_attacks.yaml").read_text(encoding="utf-8"))
    draws = {scenario["seed"]: scenario["attack"] for scenario in plan["scenarios"]}
    variants = load_variants(CONFIG_DIR / "experiments" / f"{name}.yaml")
    assert len(variants) == total
    saved = [run_settings(variant, variant.seeds[0]) for variant in variants]
    assert len({run_identity(settings) for settings in saved}) == total
    assert {settings["seed"] for settings in saved} == set(draws)

    def key(settings):
        return run_identity({k: v for k, v in settings.items() if k != "attack"})

    clean = [key(settings) for settings in saved if settings["attack"]["name"] == "none"]
    assert len(clean) == len(set(clean))
    assert set(clean) == {key(settings) for settings in saved}
    for settings in saved:
        attack = settings["attack"]
        if attack["name"] == "none":
            continue
        draw = draws[settings["seed"]]
        count = draw["num_malicious"] * settings["federation"]["num_clients"] // plan["reference_clients"]
        assert attack["num_malicious"] == count
        assert attack["start_round"] == draw["start_round"]
        if name == "e5_protection_phase":
            assert attack["name"] == "linear_ramp"
            assert attack["params"]["ramp"] in (0.01, 0.03, 0.1, 0.3, 1.0)
        elif name == "e7_adaptive_frontier":
            assert attack["name"] == "white_box_adaptive"
            assert attack["params"]["direction"] in ("fixed", "negative_mean")
            assert attack["params"]["strength"] in (0.25, 0.5, 0.75, 1.0)
        else:
            assert attack == {**draw, "num_malicious": count}


@pytest.mark.parametrize("name", ["e3_heterogeneity.yaml", "e3_heterogeneity_cifar10.yaml"])
def test_heterogeneity_grids_cover_both_partitions_with_clean_runs(name):
    variants = load_variants(CONFIG_DIR / "experiments" / name)
    assert len(variants) == 2 * 2 * 8 * 3
    assert {config.federation.partition.params["alpha"] for config in variants} == {0.5, 0.1}
    clean = [config for config in variants if config.attack.num_malicious == 0]
    assert len(clean) == 2 * 8 * 3
