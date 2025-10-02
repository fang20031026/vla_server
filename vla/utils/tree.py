from typing import Any, Callable, Mapping, TypeVar

T = TypeVar("T")
S = TypeVar("S")


def flatten_dict(tree: Mapping[str, Any], parent_key: str = "", sep: str = "/") -> dict:
    """Flatten a nested dictionary using a separator (default '/')."""
    flat: dict[str, Any] = {}
    for k, v in tree.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, Mapping):
            flat.update(flatten_dict(v, new_key, sep))
        else:
            flat[new_key] = v
    return flat


def unflatten_dict(tree: Mapping[str, Any], sep: str = "/") -> dict:
    """Unflatten a dict produced by flatten_dict."""
    out: dict[str, Any] = {}
    for key, value in tree.items():
        parts = key.split(sep)
        d = out
        for part in parts[:-1]:
            if part not in d or not isinstance(d[part], dict):
                d[part] = {}
            d = d[part]
        d[parts[-1]] = value
    return out


def tree_map(fn: Callable[[Any], Any], tree: Any) -> Any:
    """Recursively apply fn to leaves of a Python container (dict/list/tuple)."""
    if isinstance(tree, Mapping):
        return {k: tree_map(fn, v) for k, v in tree.items()}
    if isinstance(tree, list):
        return [tree_map(fn, v) for v in tree]
    if isinstance(tree, tuple):
        return tuple(tree_map(fn, v) for v in tree)
    return fn(tree)


U = TypeVar("U")
V = TypeVar("V")


def apply_tree(
    tree: Any, selector: Any, fn: Callable[[U, V], U], *, strict: bool = False
) -> Any:
    """Apply a binary function to tree leaves selected by selector (by flattened keys).

    - Flattens tree and selector, applies fn(value, selector_value) for matching keys,
      then unflattens back to original structure. If strict, raises on missing keys.
    """
    tree_flat = flatten_dict(tree)
    selector_flat = flatten_dict(selector)

    def transform(k: str, v: U) -> U:
        if k in selector_flat:
            return fn(v, selector_flat[k])
        return v

    if strict:
        for k in selector_flat:
            if k not in tree_flat:
                raise ValueError(f"Selector key {k} not found in tree")

    return unflatten_dict({k: transform(k, v) for k, v in tree_flat.items()})


