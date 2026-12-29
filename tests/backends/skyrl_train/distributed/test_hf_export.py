"""CPU tests for completing a Megatron HF export from the base checkpoint.

Run with:
uv run --isolated --extra skyrl-train --extra dev pytest -s tests/backends/skyrl_train/distributed/test_hf_export.py

The base checkpoint is a tiny random Qwen3.5 vision-language model with the tensor layout of the released
ones: ``model.language_model.*``, ``model.visual.*`` and an ``mtp.*`` head. It also holds a table inside
the language model that no bridge mapping covers, like the PLE table of Qwen3.8-Flash-Next.

``_Bridge`` stands in for Megatron-Bridge's ``AutoBridge``. Like ``save_hf_weights(strict=False)``, it
writes each shard of the base checkpoint with only the tensors it exports, and an index over those.
The ``megatron`` test runs ``MegatronStrategy.save_hf_model`` with the real bridge instead:
uv run --isolated --extra megatron --extra dev pytest -s -m megatron tests/backends/skyrl_train/distributed/test_hf_export.py
"""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

from skyrl.backends.skyrl_train.distributed.hf_export import (
    BASE_MODULES_SHARD_NAME,
    SAFETENSORS_INDEX_NAME,
    complete_export_from_base,
)

LANGUAGE_MODEL = ("model.language_model.", "lm_head.")
VISION_TOWER = "model.visual."
MTP_HEAD = "mtp.fc.weight"
UNMAPPED_TABLE = "model.language_model.layers.0.ple.table"


def _shard_of(directory: Path) -> dict[str, str]:
    """Tensor name -> the shard file of ``directory`` that holds it."""
    shard_of = {}
    for shard in sorted(directory.glob("*.safetensors")):
        with safe_open(shard, framework="pt") as f:
            shard_of.update({key: shard.name for key in f.keys()})
    return shard_of


def _load(directory: Path) -> dict[str, torch.Tensor]:
    return {
        key: tensor for shard in sorted(directory.glob("*.safetensors")) for key, tensor in load_file(shard).items()
    }


def _num_bytes(tensors: dict[str, torch.Tensor]) -> int:
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())


class _Bridge:
    """Converts the base tensors under ``converted`` and exports those under ``exported``, as if trained (+1)."""

    def __init__(self, base_dir: Path, converted: tuple, exported: tuple):
        base = {key: tensor for key, tensor in _load(base_dir).items() if key != UNMAPPED_TABLE}
        self.trained = {key: tensor + 1 for key, tensor in base.items() if key.startswith(exported)}
        # Mappings as the real bridges declare them: `*` for the layer index, and several checkpoint
        # tensors in one mapping (e.g. the q/k/v projections that Megatron fuses).
        patterns = sorted({re.sub(r"\.\d+\.", ".*.", key) for key in base if key.startswith(converted)})
        fused = {pattern.split(".")[-2]: pattern for pattern in patterns if pattern.endswith("_proj.weight")}
        mappings = [SimpleNamespace(hf_param=pattern) for pattern in patterns if pattern not in fused.values()]
        registry = SimpleNamespace(get_all_mappings=lambda: [*mappings, SimpleNamespace(hf_param=fused)])
        self._model_bridge = SimpleNamespace(mapping_registry=lambda: registry)
        source = SimpleNamespace(path=base_dir, key_to_filename_map=_shard_of(base_dir), key_prefix=None)
        self.hf_pretrained = SimpleNamespace(state=SimpleNamespace(source=source))

    def save_hf_weights(self, path: Path, weight_dtype=None):
        source = self.hf_pretrained.state.source
        tensors = {key: tensor.to(weight_dtype or tensor.dtype) for key, tensor in self.trained.items()}
        path.mkdir()
        for name in set(source.key_to_filename_map.values()):
            keys = [key for key in tensors if source.key_to_filename_map[key] == name]
            save_file({key: tensors[key] for key in keys}, path / name)
        if (source.path / SAFETENSORS_INDEX_NAME).exists():
            weight_map = {key: source.key_to_filename_map[key] for key in tensors}
            index = {"metadata": {"total_size": _num_bytes(tensors)}, "weight_map": weight_map}
            (path / SAFETENSORS_INDEX_NAME).write_text(json.dumps(index))


@pytest.fixture(scope="module")
def config() -> Qwen3_5Config:
    return Qwen3_5Config(
        text_config=dict(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            max_position_embeddings=128,
        ),
        vision_config=dict(
            depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=32, num_position_embeddings=16
        ),
    )


@pytest.fixture(scope="module", params=["sharded", "single_file"])
def base_dir(request, config, tmp_path_factory) -> Path:
    """The base checkpoint, as shards with an index or as one ``model.safetensors``."""
    path = tmp_path_factory.mktemp(request.param)
    sharded = request.param == "sharded"
    torch.manual_seed(0)
    Qwen3_5ForConditionalGeneration(config).save_pretrained(path, max_shard_size="60KB" if sharded else "1GB")

    shards = sorted(path.glob("*.safetensors"))
    for shard, key in ((shards[0], MTP_HEAD), (shards[-1], UNMAPPED_TABLE)):
        save_file({**load_file(shard), key: torch.ones(2, 2)}, shard)
    shard_of = _shard_of(path)
    if sharded:
        (path / SAFETENSORS_INDEX_NAME).write_text(json.dumps({"metadata": {}, "weight_map": shard_of}))
        # The vision tower has a shard to itself and shares another with the language model.
        vision_shards = {name for key, name in shard_of.items() if key.startswith(VISION_TOWER)}
        language_shards = {name for key, name in shard_of.items() if key.startswith(LANGUAGE_MODEL)}
        assert vision_shards - language_shards and vision_shards & language_shards
    return path


@pytest.mark.parametrize("export_dtype", [None, torch.bfloat16], ids=["stored_dtype", "bfloat16"])
def test_language_model_only_export_gets_the_other_modules_of_the_base(base_dir, config, tmp_path, export_dtype):
    """An export of the language model alone becomes a checkpoint that transformers loads in full."""
    bridge = _Bridge(base_dir, converted=LANGUAGE_MODEL, exported=LANGUAGE_MODEL)
    base = _load(base_dir)
    vision_tower = {key for key in base if key.startswith(VISION_TOWER)}

    def keys_transformers_misses(checkpoint: Path) -> set[str]:
        config.save_pretrained(checkpoint)
        _, info = Qwen3_5ForConditionalGeneration.from_pretrained(checkpoint, output_loading_info=True)
        assert not info["unexpected_keys"] and not info["mismatched_keys"]
        return set(info["missing_keys"])

    # What the bridge writes: transformers initializes the vision tower randomly, vLLM refuses to load.
    bridge.save_hf_weights(tmp_path / "bridge_only")
    assert keys_transformers_misses(tmp_path / "bridge_only") == vision_tower

    export_dir = tmp_path / "export"
    bridge.save_hf_weights(export_dir, weight_dtype=export_dtype)
    written = {shard.name: shard.read_bytes() for shard in export_dir.glob("*.safetensors")}
    copied = set(complete_export_from_base(bridge, export_dir, export_dtype))
    assert copied == vision_tower | {MTP_HEAD}
    assert keys_transformers_misses(export_dir) == set()

    # The table sits in a module the bridge converts tensors in, where the trainer holds the current values.
    exported = _load(export_dir)
    assert set(exported) == set(base) - {UNMAPPED_TABLE}
    for key, tensor in exported.items():
        expected = bridge.trained.get(key, base[key])
        torch.testing.assert_close(tensor, expected.to(export_dtype or expected.dtype), rtol=0, atol=0, msg=key)

    shard_of = _shard_of(export_dir)
    if (base_dir / SAFETENSORS_INDEX_NAME).exists():
        # One more shard holds the copied tensors, the index lists it, and the bridge's shards are as written.
        assert {shard_of[key] for key in copied} == {BASE_MODULES_SHARD_NAME}
        index = json.loads((export_dir / SAFETENSORS_INDEX_NAME).read_text())
        assert index["weight_map"] == shard_of
        assert index["metadata"]["total_size"] == _num_bytes(exported)
        assert all((export_dir / name).read_bytes() == data for name, data in written.items())
    else:
        assert set(shard_of.values()) == {"model.safetensors"}

    # The export is a base checkpoint in turn: an export of a run that starts from it is complete as well.
    next_bridge = _Bridge(export_dir, converted=LANGUAGE_MODEL, exported=LANGUAGE_MODEL)
    next_bridge.save_hf_weights(tmp_path / "next_export")
    assert set(complete_export_from_base(next_bridge, tmp_path / "next_export")) == copied
    assert keys_transformers_misses(tmp_path / "next_export") == set()


@pytest.mark.parametrize("exported", [("model.", "lm_head.", "mtp."), LANGUAGE_MODEL], ids=["all", "language_model"])
def test_export_of_a_bridge_that_converts_every_module_is_left_as_written(base_dir, tmp_path, exported):
    """Whatever such a bridge exports, no tensor of the base checkpoint is added to it."""
    bridge = _Bridge(base_dir, converted=("model.", "lm_head.", "mtp."), exported=exported)
    bridge.save_hf_weights(tmp_path / "bridge_only")
    bridge.save_hf_weights(tmp_path / "export")

    assert complete_export_from_base(bridge, tmp_path / "export") == []
    files = sorted(path.name for path in (tmp_path / "bridge_only").iterdir())
    assert sorted(path.name for path in (tmp_path / "export").iterdir()) == files
    for name in files:
        assert (tmp_path / "export" / name).read_bytes() == (tmp_path / "bridge_only" / name).read_bytes(), name


def test_export_of_a_bridge_without_a_checkpoint_is_left_as_written(tmp_path):
    """A bridge built from a config alone has no base checkpoint to copy from."""
    bridge = SimpleNamespace(hf_pretrained=Qwen3_5Config())
    assert complete_export_from_base(bridge, tmp_path) == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.megatron
def test_megatron_strategy_export_through_the_text_only_qwen35_bridge(base_dir, config, tmp_path, monkeypatch):
    """``MegatronStrategy.save_hf_model`` with Megatron-Bridge's ``AutoBridge``, mapping registry and safetensors
    writer, as ``language_model_only`` sets them up for Qwen3.5. Only the Megatron model is replaced: the
    bridge streams the base checkpoint's language model, as if trained (+1)."""
    pytest.importorskip("megatron.bridge", reason="requires the megatron extra")
    from megatron.bridge import AutoBridge

    from skyrl.backends.skyrl_train.distributed.megatron import megatron_strategy
    from skyrl.backends.skyrl_train.workers.megatron.model_bridges import (
        maybe_force_qwen35_text_bridge,
    )

    bridge = AutoBridge.from_hf_pretrained(str(base_dir))
    assert maybe_force_qwen35_text_bridge(bridge, bridge.hf_pretrained.config)
    base = _load(base_dir)
    trained = {
        key: tensor + 1 for key, tensor in base.items() if key.startswith(LANGUAGE_MODEL) and key != UNMAPPED_TABLE
    }

    def save_hf_weights(megatron_model, path, strict, distributed_save, save_every_n_ranks, weight_dtype):
        # What AutoBridge.save_hf_weights passes to its writer for a model built without an MTP head.
        bridge.hf_pretrained.state.source.save_generator(
            iter(trained.items()),
            path,
            strict=strict,
            distributed_save=distributed_save,
            save_every_n_ranks=save_every_n_ranks,
            ignored_source_key_prefixes=("mtp.",),
        )

    monkeypatch.setattr(bridge, "save_hf_weights", save_hf_weights)
    monkeypatch.setattr(bridge.hf_pretrained, "save_artifacts", lambda path: None)
    monkeypatch.setattr(megatron_strategy.dist, "barrier", lambda: None)
    strategy = megatron_strategy.MegatronStrategy.__new__(megatron_strategy.MegatronStrategy)
    strategy.hf_config = config
    strategy.is_rank_0 = lambda: True
    strategy.save_hf_configs = lambda model_config, path, tokenizer: model_config.save_pretrained(path)

    export_dir = tmp_path / "export"
    strategy.save_hf_model(bridge, SimpleNamespace(actor_module=None), str(export_dir))

    exported = _load(export_dir)
    assert set(exported) == set(base) - {UNMAPPED_TABLE}
    for key, tensor in exported.items():
        torch.testing.assert_close(tensor, trained.get(key, base[key]), rtol=0, atol=0, msg=key)
    _, info = Qwen3_5ForConditionalGeneration.from_pretrained(export_dir, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
