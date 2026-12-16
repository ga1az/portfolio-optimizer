from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType


def _empty_details() -> Mapping[str, object]:
    return MappingProxyType({})


@dataclass(frozen=True)
class DomainError:
    code: str
    details: Mapping[str, object] = field(default_factory=_empty_details)

    def __post_init__(self) -> None:
        if not self.code or not self.code.strip():
            raise ValueError("DomainError.code must be a non-empty string")
        object.__setattr__(self, "details", MappingProxyType(dict(self.details)))


@dataclass(frozen=True)
class InvalidInputError(DomainError):
    pass


@dataclass(frozen=True)
class InvalidReturnsDataError(DomainError):
    pass


@dataclass(frozen=True)
class InfeasiblePortfolioError(DomainError):
    pass


@dataclass(frozen=True)
class SolverTimeoutError(DomainError):
    code: str = "solver_time_limit_exceeded"
