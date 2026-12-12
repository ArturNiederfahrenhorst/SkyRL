"""skycap sends vLLM the name it serves the trained policy under; any other name samples the base model."""

import pytest

from examples.train_integrations.harbor_skycap.entrypoints import main_harbor_skycap as entry
from skyrl.backends.skyrl_train.inference_servers.remote_inference_client import SKYRL_LORA_ADAPTER_NAME


@pytest.mark.parametrize(
    "strategy, rank, merge_lora, expected",
    [
        ("megatron", 64, False, SKYRL_LORA_ADAPTER_NAME),  # adapter-only sync: the policy is the synced adapter
        ("megatron", 64, True, "policy"),  # merged weights replace the base, which is then the policy
        ("megatron", 0, False, "policy"),  # full fine-tuning
        ("fsdp", 32, True, SKYRL_LORA_ADAPTER_NAME),  # FSDP always syncs LoRA as an adapter
    ],
)
def test_skycap_samples_from_the_policy_being_trained(monkeypatch, strategy, rank, merge_lora, expected) -> None:
    cfg = entry.HarborSkycapConfig()
    cfg.trainer.strategy = strategy
    cfg.trainer.policy.model.lora.rank = rank
    cfg.trainer.policy.megatron_config.lora_config.merge_lora = merge_lora
    cfg.generator.inference_engine.served_model_name = "policy"
    started = {}
    monkeypatch.setattr(entry, "load_rule", lambda *_: None)
    monkeypatch.setattr(entry, "start_servers", lambda settings, **_: started.update(settings))

    entry.start_skycap(cfg, "http://engine")

    assert started["model"] == expected
