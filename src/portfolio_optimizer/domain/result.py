from dataclasses import dataclass

from portfolio_optimizer.domain.errors import DomainError


@dataclass(frozen=True, slots=True)
class Ok[T]:
    value: T


@dataclass(frozen=True, slots=True)
class Err[E]:
    error: E


type Result[T, E] = Ok[T] | Err[E]
type DomainResult[T] = Result[T, DomainError]
