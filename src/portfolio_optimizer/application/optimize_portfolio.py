from dataclasses import dataclass

from portfolio_optimizer.domain.models import OptimalPortfolio, OptimizationConstraints
from portfolio_optimizer.domain.ports import PortfolioOptimizer, ReturnsParser
from portfolio_optimizer.domain.result import DomainResult, Err


@dataclass(frozen=True)
class OptimizePortfolio:
    parser: ReturnsParser
    optimizer: PortfolioOptimizer

    def execute(
        self,
        *,
        raw_csv: bytes,
        risk_level: float,
        max_weight: float,
    ) -> DomainResult[OptimalPortfolio]:
        constraints_result = OptimizationConstraints.create(
            risk_level=risk_level,
            max_weight=max_weight,
        )
        if isinstance(constraints_result, Err):
            return constraints_result

        returns_result = self.parser.parse(raw_csv)
        if isinstance(returns_result, Err):
            return returns_result

        return self.optimizer.optimize(returns_result.value, constraints_result.value)
