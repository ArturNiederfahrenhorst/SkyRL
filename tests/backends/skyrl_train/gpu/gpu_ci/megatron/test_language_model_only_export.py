"""A ``language_model_only`` Megatron export of a vision-language checkpoint is a complete checkpoint.

Run with:
uv run --isolated --extra dev --extra megatron pytest -s tests/backends/skyrl_train/gpu/gpu_ci/megatron/test_language_model_only_export.py

Qwen3.5-0.8B has the tensor layout of the larger Qwen3.5 checkpoints: ``model.language_model.*``,
``model.visual.*`` and an ``mtp.*`` head, in sharded safetensors with an index. With ``language_model_only``
the trainer builds the language model alone (1 GPU). The export has to hold the base checkpoint's other
modules as well, because its ``config.json`` names the vision-language architecture, and vLLM and
transformers build the vision tower unless told otherwise.
"""

import asyncio
import json
import os
from pathlib import Path

import pytest
import ray
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoModelForImageTextToText, AutoTokenizer

from skyrl.backends.skyrl_train.inference_servers.base import InferenceEngineInput
from skyrl.backends.skyrl_train.inference_servers.engine_utils import (
    get_sampling_params_for_backend,
)
from skyrl.train.config import SamplingParams, SkyRLTrainConfig
from skyrl.train.utils.utils import validate_cfg
from tests.backends.skyrl_train.gpu.gpu_ci.conftest import ray_init
from tests.backends.skyrl_train.gpu.gpu_ci.megatron.test_megatron_models import (
    _engine_overrides_for_model,
    _extra_env_vars_for_model,
)
from tests.backends.skyrl_train.gpu.utils import (
    InferenceEngineState,
    init_worker_with_type,
)

pytestmark = pytest.mark.megatron

MODEL_NAME = "Qwen/Qwen3.5-0.8B"
LANGUAGE_MODEL = ("model.language_model.", "lm_head.")
VISION_TOWER = "model.visual."


def _policy_config() -> SkyRLTrainConfig:
    cfg = SkyRLTrainConfig()
    cfg.trainer.strategy = "megatron"
    cfg.trainer.policy.model.path = MODEL_NAME
    cfg.trainer.logger = "console"
    cfg.trainer.remove_microbatch_padding = True
    # VL checkpoint: train only the language model (GPTModel + GDN thd path).
    cfg.trainer.policy.language_model_only = True
    cfg.trainer.ref.language_model_only = True
    cfg.generator.inference_engine.language_model_only = True
    validate_cfg(cfg)
    return cfg


def _load_checkpoint(directory: str) -> dict[str, torch.Tensor]:
    shards = sorted(Path(directory).glob("*.safetensors"))
    return {key: tensor for shard in shards for key, tensor in load_file(shard).items()}


def test_language_model_only_export_loads_as_vision_language_model(tmp_path):
    """The export holds every tensor of the base checkpoint: transformers and vLLM load it as the
    vision-language model its config names, without ``language_model_only``."""
    cfg = _policy_config()
    export_dir = str(tmp_path / "export")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    env_vars = _extra_env_vars_for_model(MODEL_NAME)

    with ray_init(extra_env_vars=env_vars):
        policy = init_worker_with_type("policy", cfg=cfg, num_gpus_per_node=1)
        ray.get(
            policy.async_run_ray_method("pass_through", "save_hf_model", export_dir=export_dir, tokenizer=tokenizer)
        )

    base = _load_checkpoint(snapshot_download(MODEL_NAME, allow_patterns=["*.safetensors"]))
    exported = _load_checkpoint(export_dir)
    assert set(exported) == set(base)
    # The modules the trainer does not build (the vision tower and the MTP head) are the base checkpoint's.
    not_built = [key for key in base if not key.startswith(LANGUAGE_MODEL)]
    assert any(key.startswith(VISION_TOWER) for key in not_built), "the base checkpoint has no vision tower"
    for key in not_built:
        torch.testing.assert_close(exported[key], base[key], rtol=0, atol=0, msg=key)
    with open(os.path.join(export_dir, "model.safetensors.index.json")) as f:
        assert set(json.load(f)["weight_map"]) == set(exported)

    _, loading_info = AutoModelForImageTextToText.from_pretrained(
        export_dir, torch_dtype=torch.bfloat16, output_loading_info=True
    )
    assert not loading_info["missing_keys"], f"transformers misses {sorted(loading_info['missing_keys'])[:8]}"

    # vLLM builds the vision tower unless language_model_only is set, and refuses a checkpoint without
    # its weights: "Following weights were not initialized from checkpoint". Videos are off to fit an L4.
    overrides = _engine_overrides_for_model(MODEL_NAME)
    with ray_init(extra_env_vars=env_vars):
        with InferenceEngineState.create(
            cfg,
            model=export_dir,
            use_local=True,
            backend="vllm",
            sleep_level=1,
            language_model_only=False,
            gpu_memory_utilization=overrides["gpu_memory_utilization"],
            max_num_seqs=overrides.get("max_num_seqs"),
            engine_init_kwargs={**overrides["engine_init_kwargs"], "limit_mm_per_prompt": {"image": 1, "video": 0}},
        ) as engines:
            prompt_token_ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": "What is 2 + 2?"}],
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
            )["input_ids"]
            sampling_params = get_sampling_params_for_backend(
                "vllm", SamplingParams(temperature=0.0, max_generate_length=16)
            )
            engine_input = InferenceEngineInput(prompt_token_ids=[prompt_token_ids], sampling_params=sampling_params)
            output = asyncio.run(engines.client.generate(engine_input))
    assert len(output["response_ids"][0]) > 0
