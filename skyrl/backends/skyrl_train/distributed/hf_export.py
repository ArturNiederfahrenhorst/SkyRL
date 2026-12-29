"""Completes a Megatron Hugging Face export with the modules the bridge does not convert.

Megatron-Bridge exports the tensors of the Megatron model. When that model is only a part of the
checkpoint's architecture (``language_model_only`` on a vision-language checkpoint builds no vision
tower), the export holds a subset of the base checkpoint's tensors, next to a ``config.json`` that
still describes the whole architecture. Training does not change the modules outside the bridge, so
their tensors are copied from the base checkpoint.

No megatron imports: the Megatron-Bridge objects are duck-typed, so this runs in CPU tests.
"""

import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Set, Tuple, Union

import torch
from loguru import logger
from safetensors import safe_open
from safetensors.torch import load_file, save_file

SAFETENSORS_INDEX_NAME = "model.safetensors.index.json"
BASE_MODULES_SHARD_NAME = "model-base-modules.safetensors"
"""The shard of an export that holds the tensors copied from the base checkpoint."""


def _read_shard_header(shard: Path) -> Tuple[Set[str], Optional[Dict[str, str]]]:
    """The tensor names and metadata of a safetensors file; empty for a file that does not exist."""
    if not shard.exists():
        return set(), None
    with safe_open(shard, framework="pt") as f:
        return set(f.keys()), f.metadata()


def _replace_file(path: Path, write: Callable[[Path], None]) -> None:
    """Write ``path`` through a sibling temporary file, so a reader never sees a partial one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    write(temporary_path)
    os.replace(temporary_path, path)


def copy_base_weights(
    export_dir: Union[str, Path],
    base_dir: Union[str, Path],
    base_weight_map: Mapping[str, str],
    export_dtype: Optional[torch.dtype] = None,
) -> List[str]:
    """Copy from the base checkpoint the tensors of ``base_weight_map`` that ``export_dir`` lacks.

    An export with an index gets them in one more shard, ``BASE_MODULES_SHARD_NAME``, listed in the index:
    the shards the bridge wrote are not rewritten. An export without an index is a single file that
    loaders read on its own, so the tensors are added to that file.

    Args:
        export_dir: The export, as written by ``AutoBridge.save_hf_weights``.
        base_dir: The checkpoint the bridge loaded from.
        base_weight_map: Tensor name -> shard file name in ``base_dir``.
        export_dtype: Floating-point tensors are cast to it, like the exported ones. ``None`` keeps the
            base checkpoint's dtype.

    Returns:
        The names of the copied tensors.
    """
    export_dir, base_dir = Path(export_dir), Path(base_dir)
    index_path = export_dir / SAFETENSORS_INDEX_NAME
    index = json.loads(index_path.read_text()) if index_path.exists() else None
    keys_by_base_shard = defaultdict(list)
    for key, filename in base_weight_map.items():
        keys_by_base_shard[filename].append(key)

    tensors_by_shard: Dict[str, Dict[str, torch.Tensor]] = defaultdict(dict)
    copied_bytes = 0
    for filename, keys in sorted(keys_by_base_shard.items()):
        shard_name = filename if index is None else BASE_MODULES_SHARD_NAME
        exported_keys = _read_shard_header(export_dir / shard_name)[0] if index is None else index["weight_map"]
        keys = [key for key in keys if key not in exported_keys]
        if not keys:
            continue
        with safe_open(base_dir / filename, framework="pt") as base:
            for key in keys:
                tensor = base.get_tensor(key)
                if export_dtype is not None and tensor.is_floating_point():
                    tensor = tensor.to(export_dtype)
                tensors_by_shard[shard_name][key] = tensor
                copied_bytes += tensor.numel() * tensor.element_size()

    for shard_name, tensors in tensors_by_shard.items():
        shard = export_dir / shard_name
        exported_keys, metadata = _read_shard_header(shard)
        merged = {**load_file(shard), **tensors} if exported_keys else tensors
        _replace_file(shard, lambda path: save_file(merged, path, metadata=metadata))

    copied = {key: shard_name for shard_name, tensors in tensors_by_shard.items() for key in tensors}
    if index is not None and copied:
        index["weight_map"].update(copied)
        index_metadata = index.setdefault("metadata", {})
        index_metadata["total_size"] = int(index_metadata.get("total_size", 0)) + copied_bytes
        _replace_file(index_path, lambda path: path.write_text(json.dumps(index, indent=4)))
    return sorted(copied)


def _converted_module_prefixes(mapping_registry) -> Tuple[str, ...]:
    """Name prefixes of the checkpoint modules a bridge converts tensors in.

    A mapping for ``model.language_model.layers.*.mlp.down_proj.weight`` gives
    ``model.language_model.layers.``, and one for ``lm_head.weight`` gives ``lm_head.``.
    """
    prefixes = set()
    for mapping in mapping_registry.get_all_mappings():
        patterns = [mapping.hf_param] if isinstance(mapping.hf_param, str) else mapping.hf_param.values()
        for pattern in patterns:
            before_wildcard = pattern.split("*", 1)[0]
            prefixes.add(before_wildcard[: before_wildcard.rfind(".") + 1])
    return tuple(prefixes)


def _outermost_unconverted_module(key: str, converted_prefixes: Tuple[str, ...]) -> str:
    """The outermost module holding ``key`` that the bridge converts no tensor in (``model.visual``)."""
    parts = key.split(".")
    for depth in range(1, len(parts)):
        module = ".".join(parts[:depth])
        if not any(prefix.startswith(f"{module}.") for prefix in converted_prefixes):
            return module
    return key


def complete_export_from_base(
    bridge, export_dir: Union[str, Path], export_dtype: Optional[torch.dtype] = None
) -> List[str]:
    """Copy into ``export_dir`` the base checkpoint's tensors of the modules ``bridge`` does not convert.

    Only whole modules outside the bridge are copied (the vision tower of a vision-language checkpoint
    whose language model alone is bridged). In a module the bridge converts tensors in, the trainer holds
    the current values, so a tensor the bridge did not export there is not replaced by the base
    checkpoint's, which could be stale.

    Args:
        bridge: The Megatron-Bridge ``AutoBridge`` that wrote ``export_dir`` with ``save_hf_weights``.
        export_dir: The export.
        export_dtype: The ``weight_dtype`` of that export.

    Returns:
        The names of the copied tensors. Empty for a bridge that converts every module of its
        checkpoint, and for one without a safetensors checkpoint under the checkpoint's own tensor names.
    """
    source = getattr(getattr(bridge.hf_pretrained, "state", None), "source", None)
    weight_map = getattr(source, "key_to_filename_map", None)
    if not weight_map or getattr(source, "key_prefix", None) is not None:
        return []
    # `_model_bridge` builds a new model bridge from the raw HF config. Some bridges' `mapping_registry`
    # read the checkpoint through `hf_pretrained`, which only the AutoBridge holds.
    model_bridge = bridge._model_bridge
    model_bridge.hf_pretrained = bridge.hf_pretrained
    converted_prefixes = _converted_module_prefixes(model_bridge.mapping_registry())
    # Modules the bridge declares absent from its exports stay out as well.
    skipped_prefixes = converted_prefixes + tuple(getattr(model_bridge, "HF_EXPORT_IGNORED_SOURCE_PREFIXES", ()))
    base_weight_map = {key: name for key, name in weight_map.items() if not key.startswith(skipped_prefixes)}
    copied = copy_base_weights(export_dir, source.path, base_weight_map, export_dtype)
    if copied:
        modules = Counter(_outermost_unconverted_module(key, converted_prefixes) for key in copied)
        logger.info(
            f"HF export: copied {len(copied)} tensors of modules the trainer does not build from the base "
            f"checkpoint {source.path}: " + ", ".join(f"{name} ({count})" for name, count in sorted(modules.items()))
        )
    return copied
