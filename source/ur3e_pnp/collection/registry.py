from __future__ import annotations

from typing import Any, Callable


class CollectorRegistry:
    _registry: dict[str, type] = {}

    @classmethod
    def register(cls, name: str) -> Callable[[type], type]:
        def decorator(collector_cls: type) -> type:
            cls._registry[name] = collector_cls
            return collector_cls

        return decorator

    @classmethod
    def create(cls, name: str, **kwargs: Any) -> Any:
        if name not in cls._registry:
            available = ", ".join(sorted(cls._registry))
            raise KeyError(f"Unknown collector mode '{name}'. Available modes: {available}")
        return cls._registry[name](**kwargs)

    @classmethod
    def list_modes(cls) -> list[str]:
        return sorted(cls._registry)


register_collector = CollectorRegistry.register
