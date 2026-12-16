from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PORTFOLIO_", extra="ignore")

    app_name: str = "Portfolio Optimizer API"
    app_version: str = "0.1.0"
    environment: str = "development"
    debug: bool = False
    log_level: str = "INFO"

    cvar_alpha: float = Field(default=0.95, gt=0.0, lt=1.0, allow_inf_nan=False)
    wasserstein_epsilon_multiplier: float = Field(default=0.05, ge=0.0, allow_inf_nan=False)
    max_csv_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    max_csv_rows: int = Field(default=10_000, gt=1)
    max_csv_assets: int = Field(default=250, gt=0)
    solver_time_limit_seconds: float = Field(default=5.0, gt=0.0, allow_inf_nan=False)
    max_concurrent_solves: int = Field(default=8, ge=1)
