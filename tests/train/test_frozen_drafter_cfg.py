"""``generator.inference_engine.frozen_drafter``: MTP spec decoding with the checkpoint's MTP head, never synced.

What breaks silently without these checks: a dummy-weight boot leaves the frozen drafter random (acceptance ~0), and
sharded_rdt's sync plan expects the policy's MTP layers.
"""

from types import SimpleNamespace

import pytest

from skyrl.train.utils.utils import _validate_draft_weight_sync_cfg


def _cfg(*, spec=None, frozen=True, load_format="auto", backend="nccl", strategy="megatron"):
    ie = SimpleNamespace(
        speculative_config=spec,
        frozen_drafter=frozen,
        engine_init_kwargs={"load_format": load_format},
        weight_sync_backend=backend,
        fp8_weight_sync_mode=None,
    )
    trainer = SimpleNamespace(
        strategy=strategy,
        placement=SimpleNamespace(colocate_all=False),
        policy=SimpleNamespace(
            model=SimpleNamespace(lora=SimpleNamespace(rank=0)),
            megatron_config=SimpleNamespace(lora_config=SimpleNamespace(merge_lora=True)),
        ),
    )
    return SimpleNamespace(generator=SimpleNamespace(inference_engine=ie), trainer=trainer)


MTP = {"method": "mtp", "num_speculative_tokens": 4}


def test_frozen_mtp_drafter_with_a_checkpoint_boot_is_accepted():
    _validate_draft_weight_sync_cfg(_cfg(spec=MTP))


def test_frozen_drafter_does_not_need_a_policy_mtp_head():
    # No drafter sync, so the FSDP / no-MTP-layer policies the policy-drafter path rejects are fine.
    _validate_draft_weight_sync_cfg(_cfg(spec=MTP, strategy="fsdp2"))


def test_frozen_drafter_needs_a_speculative_config():
    with pytest.raises(ValueError, match="needs a speculative_config"):
        _validate_draft_weight_sync_cfg(_cfg(spec=None))


def test_frozen_drafter_needs_the_mtp_method():
    with pytest.raises(ValueError, match="method must be 'mtp'"):
        _validate_draft_weight_sync_cfg(_cfg(spec={"method": "eagle"}))


def test_frozen_drafter_rejects_a_dummy_boot():
    with pytest.raises(ValueError, match="load_format='dummy'"):
        _validate_draft_weight_sync_cfg(_cfg(spec=MTP, load_format="dummy"))


def test_frozen_drafter_rejects_sharded_rdt():
    with pytest.raises(ValueError, match="not supported with weight_sync_backend"):
        _validate_draft_weight_sync_cfg(_cfg(spec=MTP, backend="sharded_rdt"))


def test_policy_drafter_path_is_unchanged():
    # Without frozen_drafter, spec decoding still requires the Megatron strategy.
    with pytest.raises(ValueError, match="requires trainer.strategy='megatron'"):
        _validate_draft_weight_sync_cfg(_cfg(spec=MTP, frozen=False, strategy="fsdp2"))


@pytest.mark.parametrize("frozen", [True, False])
def test_adapter_only_lora_needs_a_frozen_drafter(frozen):
    # Megatron LoRA with merge_lora=false syncs only the adapter, so nothing can refresh a policy drafter; the
    # checkpoint's MTP head, frozen, still drafts.
    cfg = _cfg(spec=MTP, frozen=frozen)
    cfg.trainer.policy.model.lora.rank = 64
    cfg.trainer.policy.megatron_config.lora_config.merge_lora = False
    if frozen:
        _validate_draft_weight_sync_cfg(cfg)
    else:
        with pytest.raises(ValueError, match="syncs adapters only"):
            _validate_draft_weight_sync_cfg(cfg)
