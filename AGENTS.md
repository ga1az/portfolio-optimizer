# AGENTS.md — Portfolio Optimizer

Guía operativa para humanos y agentes en este repositorio. Prioridad: código pequeño, verificable mecánicamente y sin maquinaria innecesaria.

## Fuente de Verdad

- Arquitectura para producción: [`docs/architecture.md`](docs/architecture.md)
- Dataset de ejemplo: [`data/sample_returns.csv`](data/sample_returns.csv)
- Investigación cuantitativa y benchmark: [`research/literature_review.md`](research/literature_review.md) y [`research/results/benchmark_report.md`](research/results/benchmark_report.md)
- Blueprints para extender el sistema: [`.agents/skills/portfolio-architect/SKILL.md`](.agents/skills/portfolio-architect/SKILL.md)

## Arquitectura (4 Capas Hexagonales)

Las fronteras se validan mecánicamente con `tests/structure/test_layer_dependencies.py` (AST) y `ruff.toml` (`TID252`: prohibidos los imports relativos en todo `src/portfolio_optimizer/`).

| Capa | Ruta | Contenido | Imports permitidos |
|---|---|---|---|
| **Domain** | `src/portfolio_optimizer/domain/` | `result.py` (`Ok`, `Err`, `DomainResult`), `errors.py` (jerarquía cerrada `DomainError`), `models.py` (`ReturnsMatrix`, `OptimizationConstraints`, `OptimalPortfolio`), `ports.py` (`ReturnsParser`, `PortfolioOptimizer`). | **Solo Python stdlib.** Cero dependencias externas ni otras capas. |
| **Application** | `src/portfolio_optimizer/application/` | `optimize_portfolio.py` (`OptimizePortfolio`): caso de uso puro que valida restricciones y orquesta `ReturnsParser` y `PortfolioOptimizer`. | Stdlib + `domain`. |
| **Infrastructure** | `src/portfolio_optimizer/infrastructure/` | `settings.py` (`AppSettings`, prefijo `PORTFOLIO_`), `csv_returns_parser.py` (`CsvReturnsParser`), `optimizers/wasserstein_dro_cvar.py` (`WassersteinDROCVaROptimizer`, LP disperso HiGHS con presupuesto `time_limit` compartido). | Stdlib + `domain` + librerías externas. Nunca `application` ni `presentation`. |
| **Presentation** | `src/portfolio_optimizer/presentation/` | FastAPI/ASGI: `middleware.py` (`MaxBodySizeMiddleware` streaming `413` + cabeceras de seguridad), `factory.py` (única raíz DI + logging `portfolio_optimizer` + handler `RequestValidationError`), `error_mapper.py`, `health.py` (`async def /health`), `docs.py` (Scalar `/docs`), `portfolio.py` (`POST /optimize-portfolio` con semáforo de admisión + `run_in_threadpool`), `static/` (UI en `/` vía `app.frontend()`). Entrypoint: `main.py`. | Stdlib + `domain` + `application` + Starlette/FastAPI/Pydantic/Scalar (`infrastructure` solo en `factory.py`). |

## Principios Arquitectónicos

1. **Cada decisión tiene un dueño.** Parsing, I/O y solvers viven en `infrastructure`; invariantes en `domain`; orquestación en `application`; contratos HTTP/ASGI/OpenAPI en `presentation`.
2. **Nada se fabrica sus colaboradores.** Toda inyección de dependencias ocurre únicamente en `presentation/factory.py`. Prohibido instanciar adaptadores o leer env vars en rutas o casos de uso.
3. **Lo crudo se convierte en el borde.** Bytes en streaming, CSV y parámetros HTTP se acotan y normalizan en el borde; dentro del dominio solo circulan value objects inmutables y válidos por construcción.
4. **Dominio 100% stdlib y mudo sobre HTTP.** El dominio jamás importa librerías de terceros ni conoce status codes, headers o textos de UI.
5. **Errores esperados como valores; lo inesperado falla ruidoso.** Todo error de validación, admisión, timeout o negocio retorna `Err(DomainError)`. Prohibido envolver puertos en `try/except Exception` defensivos: un fallo inesperado propaga como HTTP `500` visible.
6. **Fail-closed financiero y defensivo.** Nunca devolver pesos `NaN`/infinitos ni soluciones que violen `sum(w) = 1`, `0 <= w_i <= max_weight` o `risk <= risk_level`. Cuerpo sobredimensionado -> `413` antes de parsear multipart; datos/parámetros inválidos o infactibles -> `422` estructurado; saturación o timeout -> `503` con `Retry-After`.
7. **Lo más pequeño que coloque el dato gana a la maquinaria.** Evitar wrappers triviales, abstracciones especulativas y código muerto.

## Contrato de API Activo

Endpoints activos: `POST /optimize-portfolio`, `GET /health` (`async def` en *event loop*, nunca bloqueado detrás del *threadpool* LP), `GET /` (UI *Tie-Out Rule Sheet* vía `app.frontend()`), `GET /docs` (Scalar) y `GET /openapi.json`. Todas las respuestas incluyen `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY` y `Referrer-Policy: no-referrer`.

- **Endpoint:** `POST /optimize-portfolio` (`multipart/form-data`), protegido por `MaxBodySizeMiddleware` ASGI puro en streaming (rechaza cuerpos `> PORTFOLIO_MAX_CSV_BYTES + 64 KiB` con `413` antes del parseo multipart o buffering en `/tmp`, tanto por `Content-Length` como contando chunks), control de admisión concurrente y ejecución CPU-bound vía `starlette.concurrency.run_in_threadpool`.
- **Campos y límites (`PORTFOLIO_*`):** `file` (chequeo exacto `PORTFOLIO_MAX_CSV_BYTES` = `10 MiB`, `PORTFOLIO_MAX_CSV_ROWS` = `10000`, `PORTFOLIO_MAX_CSV_ASSETS` = `250`), `risk_level` (`float > 0`, finito), `max_weight` (`0 < float <= 1.0`, finito), concurrencia máxima `PORTFOLIO_MAX_CONCURRENT_SOLVES` = `8`, *deadline* compartido del solver `PORTFOLIO_SOLVER_TIME_LIMIT_SECONDS` = `5.0` (LP primario + LP complementario min-CVaR) y logging en `portfolio_optimizer` vía `PORTFOLIO_LOG_LEVEL`.
- **Modelo:** Type-1 Wasserstein DRO Mean-CVaR ($\alpha = 0.95$, $`\epsilon = 0.05 \times \text{median\_daily\_vol}`$, anualizado por $\sqrt{252}$), maximizando $`\hat{\mu}^\top w - \epsilon \|w\|_\infty`$ sujeto a $`\text{CVaR}_{0.95}^{\text{wc}}(w) \le \text{risk\_level}`$ con verificación independiente post-solve usando tolerancia relativa `min(1e-4, max(1e-15, 1e-4 * risk_limit_daily))` (`risk_metric = "annualized_wasserstein_cvar_95"`).
- **Respuestas:**
  - `200 OK`: `{"optimal_portfolio": {"ticker": weight, ...}}`.
  - `413 Payload Too Large`: `{"error": {"code": "file_too_large", "details": {...}}}` (corte en streaming ASGI o CSV `> 10 MiB`).
  - `422 Unprocessable Entity`: envelope unificado `{"error": {"code": "...", "details": {...}}}`. `NaN`/`Inf` en `risk_level`/`max_weight` parsean como `float` y son rechazados por validación de dominio (`invalid_risk_level` / `invalid_max_weight`); strings no parseables (ej. `"abc"`) o campos faltantes disparan `RequestValidationError` (`request_validation_error`); presupuestos infactibles retornan `risk_level_infeasible` con `min_achievable_risk` (o `infeasible_max_weight`).
  - `503 Service Unavailable`: saturación de concurrencia (`code = "server_busy"`, `Retry-After: 2`) o timeout del solver (`code = "solver_time_limit_exceeded"`, `Retry-After: 5`).
- **Validación CSV (`CsvReturnsParser`):** limpia filas totalmente vacías (artefacto `pct_change()`), exige fechas o datetimes ISO 8601 (`YYYY-MM-DD`, con hora/zona opcional) únicas y en orden ascendente, soporta tickers con espacios (ej. `SPY US Equity`) y rechaza `NaN` parciales, infinitos, no-numéricos y retornos diarios fuera de **`-1.0 <= r <= 4.0`** (`r < -1.0` físicamente imposible en *long-only*; `r > 4.0` >+400% diario o CSV codificado en porcentaje).

## Filosofía de Testing y Comandos de Verificación

- **E2E real (`tests/e2e/`):** contra la app ASGI real de `create_app()` (caso feliz, riesgo activo, `413` streaming sobredimensionado, `422` infactible/dominio/`RequestValidationError`, `503` saturación/timeout y CSVs malformados).
- **Guardarraíl estructural (`tests/structure/test_layer_dependencies.py`) e invariantes (`tests/unit/`):** dependencias AST + propiedades Hypothesis (suma, cotas, techo de riesgo, determinismo, invariancia por permutación, monotonicidad). Cero mocks vacíos (`--cov-fail-under=95`).

```bash
./scripts/ci/run-linter.sh                           # ruff (incl. TID252) + basedpyright (soporta --fix)
./scripts/ci/run-tests.sh                            # pytest + coverage >= 95% (structure + unit + e2e)
./scripts/ci/smoke-test.sh                           # build Docker + E2E (/health, /, /docs, /openapi.json, POST 200 y 422)
uv run --group research python research/benchmark.py # reproduce determinísticamente research/results/benchmark_report.md
```

## Extensión y Reglas Operativas

- Antes de agregar un optimizador, caso de uso, endpoint o error de dominio, seguir [`.agents/skills/portfolio-architect/SKILL.md`](.agents/skills/portfolio-architect/SKILL.md).
- Nunca commitear secretos, credenciales ni archivos temporales; no afirmar comportamiento sin tests o scripts ejecutados; mantener este archivo sincronizado con capas, scripts y contrato público.
