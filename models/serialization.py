"""Serialization helpers for custom Trainer-compatible models."""
import torch


def make_state_dict_contiguous(state_dict):
    """Pack non-contiguous tensors so safetensors checkpointing can serialize them."""
    for key, value in list(state_dict.items()):
        if isinstance(value, torch.Tensor) and not value.is_contiguous():
            state_dict[key] = value.contiguous()
    return state_dict


class SafeStateDictMixin:
    """Return a safetensors-compatible state dict from custom nn.Module wrappers."""

    def state_dict(self, *args, **kwargs):
        return make_state_dict_contiguous(super().state_dict(*args, **kwargs))
