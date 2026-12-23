"""Explicit raw-layout registration with fail-closed lookup."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from geoproof.contracts.v1_4_1 import RawLayoutVariant
from geoproof.exceptions import ContractValidationError, UnknownRawLayoutError

LayoutValidator = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class RegisteredLayout:
    descriptor: RawLayoutVariant
    adapter_id: str
    validator: LayoutValidator | None = None


class RawLayoutRegistry:
    def __init__(self) -> None:
        self._layouts: dict[str, RegisteredLayout] = {}

    def register(
        self,
        descriptor: RawLayoutVariant,
        *,
        adapter_id: str,
        validator: LayoutValidator | None = None,
    ) -> None:
        if descriptor.layout_id in self._layouts:
            raise ContractValidationError(
                f"Raw layout {descriptor.layout_id!r} is already registered"
            )
        self._layouts[descriptor.layout_id] = RegisteredLayout(
            descriptor=descriptor,
            adapter_id=adapter_id,
            validator=validator,
        )

    def require(self, layout_id: str, *, adapter_id: str) -> RegisteredLayout:
        try:
            registered = self._layouts[layout_id]
        except KeyError as error:
            raise UnknownRawLayoutError(
                f"Raw layout {layout_id!r} is not registered"
            ) from error
        if registered.adapter_id != adapter_id:
            raise UnknownRawLayoutError(
                f"Raw layout {layout_id!r} belongs to {registered.adapter_id!r}, "
                f"not {adapter_id!r}"
            )
        return registered

    def descriptors(self) -> tuple[RawLayoutVariant, ...]:
        return tuple(
            self._layouts[key].descriptor for key in sorted(self._layouts)
        )
