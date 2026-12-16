from typing import Protocol

from portfolio_optimizer.domain.models import (
    OptimalPortfolio,
    OptimizationConstraints,
    ReturnsMatrix,
)
from portfolio_optimizer.domain.result import DomainResult


class ReturnsParser(Protocol):
    def parse(self, raw_csv: bytes) -> DomainResult[ReturnsMatrix]: ...


class PortfolioOptimizer(Protocol):
    def optimize(
        self,
        returns: ReturnsMatrix,
        constraints: OptimizationConstraints,
    ) -> DomainResult[OptimalPortfolio]: ...
