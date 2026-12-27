"""Utilities for resolving modules and replacement targets."""

from typing import Any

from torch import nn


def resolve_module(root: nn.Module, path: str) -> nn.Module:
    """Resolve a dotted module path from a torch module root.

    Args:
        root: Root torch module.
        path: Dotted module path relative to the root.

    Returns:
        Resolved torch module.

    Raises:
        AttributeError: If the module path cannot be resolved.
        TypeError: If the resolved path is not a torch module.
        ValueError: If the module path contains an empty component.
    """
    if path == "":
        return root

    current: Any = root
    for name in path.split("."):
        if not name:
            raise ValueError(f"invalid module path: {path!r}")
        if not hasattr(current, name):
            raise AttributeError(f"cannot resolve module path {path!r} at {name!r}")
        current = getattr(current, name)
        if not isinstance(current, nn.Module):
            raise TypeError(f"module path {path!r} resolves to {type(current).__name__}")
    return current


def resolve_parent(root: nn.Module, path: str) -> tuple[nn.Module, str]:
    """Resolve the parent and attribute name for a replacement module.

    Args:
        root: Root torch module.
        path: Dotted module path to replace.

    Returns:
        Parent module and child attribute name.

    Raises:
        AttributeError: If the parent or replacement path cannot be resolved.
        TypeError: If the replacement path is not a torch module.
        ValueError: If the module path is invalid.
    """
    if "." not in path:
        if not hasattr(root, path):
            raise AttributeError(f"cannot resolve module path {path!r}")
        child = getattr(root, path)
        if not isinstance(child, nn.Module):
            raise TypeError(f"module path {path!r} does not resolve to an nn.Module")
        return root, path

    parent_path, child_name = path.rsplit(".", 1)
    parent = resolve_module(root, parent_path)
    if not child_name:
        raise ValueError(f"invalid module path: {path!r}")
    if not hasattr(parent, child_name):
        raise AttributeError(f"cannot resolve module path {path!r}")
    child = getattr(parent, child_name)
    if not isinstance(child, nn.Module):
        raise TypeError(f"module path {path!r} does not resolve to an nn.Module")
    return parent, child_name
