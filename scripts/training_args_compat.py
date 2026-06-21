"""Compatibility helpers for Hugging Face training API signatures."""
from inspect import Parameter, signature


_REMOVED_COMPAT_KWARGS = {"save_safetensors"}


def _accepted_kwargs(training_arguments_cls):
    parameters = signature(training_arguments_cls.__init__).parameters
    if any(p.kind == Parameter.VAR_KEYWORD for p in parameters.values()):
        return None
    return {
        name
        for name, param in parameters.items()
        if name != "self"
        and param.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
    }


def normalize_training_arguments(training_arguments_cls, kwargs):
    """Adapt known TrainingArguments keyword changes across Transformers versions."""
    normalized = dict(kwargs)
    accepted = _accepted_kwargs(training_arguments_cls)
    if accepted is None:
        return normalized

    if "eval_strategy" not in accepted and "evaluation_strategy" in accepted:
        if "eval_strategy" in normalized:
            normalized["evaluation_strategy"] = normalized.pop("eval_strategy")
    elif "evaluation_strategy" not in accepted and "eval_strategy" in accepted:
        if "evaluation_strategy" in normalized:
            normalized["eval_strategy"] = normalized.pop("evaluation_strategy")

    for key in _REMOVED_COMPAT_KWARGS:
        if key not in accepted:
            normalized.pop(key, None)

    unsupported = sorted(key for key in normalized if key not in accepted)
    if unsupported:
        names = ", ".join(unsupported)
        raise TypeError(f"Unsupported TrainingArguments keyword(s): {names}")

    return normalized


def build_training_arguments(training_arguments_cls, **kwargs):
    return training_arguments_cls(**normalize_training_arguments(training_arguments_cls, kwargs))


def normalize_trainer_kwargs(trainer_cls, kwargs):
    """Adapt Trainer keyword changes across Transformers versions."""
    normalized = dict(kwargs)
    accepted = _accepted_kwargs(trainer_cls)
    if accepted is None:
        return normalized

    if "tokenizer" not in accepted and "processing_class" in accepted:
        if "tokenizer" in normalized:
            normalized["processing_class"] = normalized.pop("tokenizer")
    elif "processing_class" not in accepted and "tokenizer" in accepted:
        if "processing_class" in normalized:
            normalized["tokenizer"] = normalized.pop("processing_class")

    unsupported = sorted(key for key in normalized if key not in accepted)
    if unsupported:
        names = ", ".join(unsupported)
        raise TypeError(f"Unsupported Trainer keyword(s): {names}")

    return normalized


def build_trainer(trainer_cls, **kwargs):
    return trainer_cls(**normalize_trainer_kwargs(trainer_cls, kwargs))
