# Portfolio Optimization Service

Servicio HTTP en Python para optimización cuantitativa de portafolios *long-only* bajo presupuesto de riesgo de cola sobre retornos diarios históricos (`POST /optimize-portfolio`), acompañado de su propuesta de arquitectura productiva ([`docs/architecture.md`](docs/architecture.md)).

- **Interfaz interactiva (*Tie-Out Rule Sheet*):** `/` (UI estática *zero-build* servida por FastAPI `app.frontend()`, sin Node ni CORS)
- **OpenAPI y operación:** `/docs` (Scalar UI), `/openapi.json` y `/health` (`async def` directo en el *event loop*, aislado del *threadpool* LP)
- **Verificación:** fronteras hexagonales AST, `ruff` (`TID252`), `basedpyright`, tests unitarios + propiedades Hypothesis + E2E ASGI (`cov >= 95%`) y *smoke test* Docker.

![Tie-Out Rule Sheet UI — Portfolio Optimizer](docs/assets/tie-out-workbench.png)

---

## Uso de la API (`POST /optimize-portfolio`)

Recibe un CSV (`multipart/form-data`) con retornos diarios en decimal, un techo anualizado `risk_level` (`> 0`, finito) y un tope por activo `max_weight` (`0 < w <= 1`, finito). Resuelve un LP disperso en SciPy HiGHS fuera del *event loop* (`starlette.concurrency.run_in_threadpool`), maximizando $\hat{\mu}^\top w - \epsilon \|w\|_\infty$ sujeto a $\text{CVaR}_{0.95}^{\text{wc}}(w) \le \text{risk\_level}$, $\sum_i w_i = 1$ y $0 \le w_i \le \text{max\_weight}$, con verificación independiente post-solve (tolerancia relativa `min(1e-4, max(1e-15, 1e-4 * risk_limit_daily))`) y cabeceras de seguridad (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`) en toda respuesta.

### 1. Presupuesto amplio no vinculante (`risk_level=1.0`, `max_weight=0.15`)

Sobre [`data/sample_returns.csv`](data/sample_returns.csv), `risk_level=1.0` es **no vinculante** (el CVaR95 *worst-case* anualizado del portafolio resultante es `0.4820 < 1.0`). El LP asigna `0.15` a los 6 ETFs de mayor retorno medio muestral (`SOXX`, `VUG`, `FTEC`, `QQQM`, `IAUM`, `XLY`), `0.10` a `SPY US Equity` y `0.0` al resto:

```bash
curl -X POST http://localhost:8000/optimize-portfolio \
  -F "file=@data/sample_returns.csv" \
  -F "risk_level=1.0" \
  -F "max_weight=0.15"
```

```json
{
  "optimal_portfolio": {
    "SPY US Equity": 0.10000000000000003,
    "FTEC US Equity": 0.15,
    "KOMP US Equity": 0.0,
    "QQQM US Equity": 0.15,
    "SOXX US Equity": 0.15,
    "FLCH US Equity": 0.0,
    "VUG US Equity": 0.15,
    "IAUM US Equity": 0.15,
    "FLIN US Equity": 0.0,
    "XLY US Equity": 0.15,
    "BIL US Equity": 0.0,
    "CEMB US Equity": 0.0
  }
}
```

### 2. Presupuesto de riesgo activo (`risk_level=0.25`, `max_weight=0.15`)

Con restricción de cola activa, `FTEC`, `SOXX` y `XLY` salen a `0.0`, mientras `BIL`, `CEMB` y `FLIN` entran al `14.54%` (`FLCH` al `2.12%`, `SPY` sube a `14.54%` y `QQQM` baja a `10.63%`). La penalización Wasserstein $\ell_\infty$ actúa además como *soft-cap* endógeno (`14.54% < 15.00%`):

```bash
curl -X POST http://localhost:8000/optimize-portfolio \
  -F "file=@data/sample_returns.csv" \
  -F "risk_level=0.25" \
  -F "max_weight=0.15"
```

```json
{
  "optimal_portfolio": {
    "SPY US Equity": 0.1454175590656801,
    "FTEC US Equity": 0.0,
    "KOMP US Equity": 0.0,
    "QQQM US Equity": 0.10633567515526936,
    "SOXX US Equity": 0.0,
    "FLCH US Equity": 0.0211589704506501,
    "VUG US Equity": 0.14541755906568005,
    "IAUM US Equity": 0.14541755906568016,
    "FLIN US Equity": 0.14541755906568016,
    "XLY US Equity": 0.0,
    "BIL US Equity": 0.14541755906568013,
    "CEMB US Equity": 0.1454175590656801
  }
}
```

### 3. Contrato *Fail-Closed* de Errores (`413` / `422` / `503`)

Todos los errores retornan el envelope unificado `{"error": {"code": "...", "details": {...}}}` sin emitir jamás pesos parciales ni relajar restricciones:

- **`413 Payload Too Large` (`file_too_large`):** `MaxBodySizeMiddleware` (ASGI puro en streaming) aborta cuerpos `> 10 MiB + 64 KiB` **antes** del parseo multipart o buffering en `/tmp` (tanto por `Content-Length` como contando chunks en vuelo), complementado por el chequeo exacto `PORTFOLIO_MAX_CSV_BYTES` (`10 MiB`) sobre el CSV.
- **`422 Unprocessable Entity` (invariantes de dominio y formulario):**
  - *Infactibilidad:* con `risk_level=0.05` y `max_weight=0.15`, el LP complementario de mínimo CVaR devuelve `code = "risk_level_infeasible"` con `min_achievable_risk = 0.230952` (`risk_metric = "annualized_wasserstein_cvar_95"`). Si `N * max_weight < 1`, retorna `infeasible_max_weight`.
  - *Parámetros numéricos vs. sintaxis:* valores `NaN` o `Inf` en `risk_level`/`max_weight` parsean como `float` IEEE-754 y son rechazados por validación de dominio (`invalid_risk_level` / `invalid_max_weight`); cadenas no parseables (ej. `"abc"`) o campos faltantes son capturados por `RequestValidationError` (`request_validation_error`), compartiendo ambos el mismo envelope `422`.
  - *Sanidad de CSV (`CsvReturnsParser`):* exige fechas o datetimes ISO 8601 (`YYYY-MM-DD`, con hora/zona opcional) únicas y ascendentes, limpia filas vacías iniciales (artefacto `pct_change()`), rechaza `NaN` parciales/infinitos y exige retornos diarios decimales en **`-1.0 <= r <= 4.0`** (bloqueando pérdidas `<-100%` imposibles en *long-only* y retornos `>+400%` diarios o CSVs codificados en porcentaje).
- **`503 Service Unavailable` (admisión y *deadline*):** control de concurrencia acotado (`PORTFOLIO_MAX_CONCURRENT_SOLVES = 8`) devuelve `503` con `code = "server_busy"` y `Retry-After: 2`; si el presupuesto compartido `PORTFOLIO_SOLVER_TIME_LIMIT_SECONDS` (`5.0 s` entre LP primario y LP de mínimo CVaR) se agota, devuelve `503` con `code = "solver_time_limit_exceeded"` y `Retry-After: 5`.

---

## Método Cuantitativo, Evidencia Empírica y Limitaciones Reales

El motor implementa **Type-1 Wasserstein DRO Mean-CVaR** (Mohajerin Esfahani & Kuhn, 2018; Rockafellar & Uryasev, 2000) con $\alpha = 0.95$ y $\epsilon = 0.05 \times \text{median\_daily\_vol}$, como un **motor conservador de presupuesto de riesgo de cola** (no un generador de *alpha*):

$$\max_{w} \; \hat{\mu}^\top w - \epsilon \|w\|_\infty \quad \text{s.a.} \quad \widehat{\text{CVaR}}_{0.95}(w) + \frac{\epsilon}{1-0.95}\|w\|_\infty \le \frac{\text{risk\_level}}{\sqrt{252}}, \quad \sum_i w_i = 1, \quad 0 \le w_i \le \text{max\_weight}$$

1. **Diagnóstico empírico de `data/sample_returns.csv` (`501` días válidos × `12` ETFs, `2023-05-16`..`2025-05-14`):** curtosis en exceso mediana de `8.49` (máxima `22.73` en `SPY US Equity`), ratios empíricos CVaR(95%)/Vol entre **`2.063x` (`FLCH US Equity`) y `4.184x` (`BIL US Equity`)** (vs `2.063x` gaussiano) y correlación máxima por pares de `0.9871`.
2. **Hallazgo crítico de datos reales (retornos de precio vs. *total return*):** en `sample_returns.csv`, `BIL US Equity` (US T-Bills 1–3m) registra un retorno anualizado de **`-0.01%`** durante `2023–2025` (periodo con tasa Fed ~5%), demostrando que el archivo contiene **retornos de precio sin dividendos ni cupones**. En producción, optimizar renta fija/liquidez junto a acciones exige series *total-return* ajustadas por cupones y dividendos.
3. **Honestidad sobre `1/N` en muestra corta alcista:** en el backtest *walk-forward* expansivo sobre `sample_returns.csv` (`2024–2025`), `equal_weight (1/N)` supera a `dro_cvar_wasserstein` en Sharpe neto *out-of-sample* (**`1.034` vs `0.832`**), consistente con DeMiguel et al. (2009) cuando el error de estimación de medias domina en una ventana alcista de ~2 años. Sin embargo, **`1/N` no puede cumplir un mandato `risk_level`** (entrega un CVaR95 fijo de `33.50%` en muestra completa y `38.09%` OOS, violando mandatos conservadores/moderados en vez de fallar cerrado).
4. **Qué garantiza `risk_level` y qué es $\epsilon$:** `risk_level` es una **cota *worst-case in-sample*** sobre la bola Wasserstein escalada por $\sqrt{252}$ (bajo supuesto i.i.d.), **no** una garantía de cero violaciones *out-of-sample*. Asimismo, $\epsilon = 0.05 \times \text{median\_daily\_vol}$ es una **heurística calibrada empíricamente** (`seed=1042`), no un radio de concentración libre de distribución de muestra finita ($\mathcal{O}(T^{-1/N})$, que sería vacuo en $N=12, T=501$).
5. **Latencia reconciliada (`src/` vs `research/`):** el solver productivo en `src/` mide **`6.1–6.4 ms` p50 / `6.7–6.9 ms` p95** en `12×501` (`~11 ms` p95 incluyendo parsing/validación CSV) y **`~47 ms` p95** en universos `100×1000` (frente a `~36 ms` p95 en [`research/benchmark.py`](research/benchmark.py), que opera sobre matrices NumPy en memoria sin overhead de validación/CSV).

### Benchmark de Estrés en Colas Pesadas (Student-$t_4$, 500 *trials*, `10 bps`)

| Modelo | Cumple `risk_level` | Fat-Tail $t_4$ Net Sharpe | CVaR95 OOS | Tasa Breach OOS (>0.309) | Factibilidad (`200 OK`) |
|---|:---:|---:|---:|---:|---:|
| **`dro_cvar_wasserstein` (elegido)** | **PASS** | **1.331** | **31.89%** | **48.8%** | **74.6%** (`25.4%` -> `422`) |
| `cvar_standard` ($\epsilon = 0$) | PASS | 1.348 | 33.85% | 57.2% | 89.8% |
| `shrunk_mvo_l2` | PASS | 1.335 | 40.33% | 79.6% | 98.0% |
| `markowitz_classic` | PASS | 1.328 | 42.65% | 78.6% | 97.0% |
| `1/N` (`equal_weight`) | FAIL | 1.154 | 40.79% | 90.6% | 100.0% |
| `herc_cvar` | FAIL | 1.152 | 35.17% | 65.6% | 100.0% |

Bajo colas pesadas ($t_4$), `dro_cvar_wasserstein` reduce la tasa de violación OOS del techo de CVaR95 desde `78.6%` (`markowitz_classic`) y `57.2%` (`cvar_standard`) a **`48.8%`**, pagando explícitamente una tasa de infactibilidad conservadora de **`25.4%`** (rechazo *fail-closed* `422`). En *paired bootstrap* (`B = 10,000`) sobre los `373/500` *trials* conjuntamente factibles, reduce el CVaR95 realizado en `-332 bps` vs `cvar_standard` y `-1,399 bps` vs `markowitz_classic` (`p < 0.0001`). Ver detalle completo en [`research/results/benchmark_report.md`](research/results/benchmark_report.md) y [`research/literature_review.md`](research/literature_review.md).

---

## Arquitectura para Producción

Detallada en [`docs/architecture.md`](docs/architecture.md): mapeo de `risk_level` a **mandatos de fondos/perfiles** con política operativa ante infactibilidad `422` (sin relajación silenciosa hacia OMS); ***gate* previo de calidad de *market data* y *total return*** (dividendos/cupones/`splits`, motivado por el hallazgo de `BIL -0.01%`); ruta síncrona (`N <= 250, T <= 10,000`) + cola asíncrona (`N > 250` o `T > 10,000` o lotes); **PostgreSQL administrado con particionamiento temporal nativo** (sin Redis innecesario sobre un LP de ~6 ms ni TimescaleDB no soportado en RDS/Cloud SQL); SLOs por `N × T` y estimación de costos mensuales.

---

## Estructura Hexagonal, Quickstart y Configuración

`src/portfolio_optimizer/` aplica arquitectura hexagonal de 4 capas validada por AST ([`tests/structure/test_layer_dependencies.py`](tests/structure/test_layer_dependencies.py)): `domain/` (100% stdlib), `application/` (`OptimizePortfolio`), `infrastructure/` (`AppSettings`, `CsvReturnsParser`, `WassersteinDROCVaROptimizer`) y `presentation/` (`middleware.py`, `factory.py`, `error_mapper.py`, `health.py`, `portfolio.py`, `docs.py`, `static/`).

```bash
# 1. Ejecución local (Python 3.12+ y uv) o en Docker (non-root, puerto 8080)
uv sync && uv run uvicorn portfolio_optimizer.main:app --reload
docker build -t portfolio-optimizer . && docker run --rm -p 8080:8080 portfolio-optimizer

# 2. Verificación CI y reproducción determinista del benchmark
./scripts/ci/run-linter.sh                           # ruff (incl. TID252) + basedpyright
./scripts/ci/run-tests.sh                            # AST + unit + Hypothesis + E2E (cov >= 95%)
./scripts/ci/smoke-test.sh                           # build Docker + E2E (/health, /, /docs, POST 200/422)
uv run --group research python research/benchmark.py # regenera research/results/benchmark_report.md
```

### Variables de Entorno (`PORTFOLIO_*`)

| Variable | Por defecto | Descripción |
|---|---|---|
| `PORTFOLIO_CVAR_ALPHA` | `0.95` | Nivel de confianza $\alpha \in (0, 1)$ del CVaR. |
| `PORTFOLIO_WASSERSTEIN_EPSILON_MULTIPLIER` | `0.05` | Multiplicador $\ge 0$ de $\text{median\_daily\_vol}$ para $\epsilon$. |
| `PORTFOLIO_MAX_CSV_BYTES` | `10485760` | Límite CSV (`10 MiB`; streaming ASGI `413` en `10 MiB + 64 KiB` + corte exacto `10 MiB`). |
| `PORTFOLIO_MAX_CSV_ROWS` / `PORTFOLIO_MAX_CSV_ASSETS` | `10000` / `250` | Máximo de filas válidas y activos por CSV en ruta síncrona (`422`). |
| `PORTFOLIO_MAX_CONCURRENT_SOLVES` | `8` | Cupos máximos de LP concurrentes; al saturarse responde `503` (`Retry-After: 2`). |
| `PORTFOLIO_SOLVER_TIME_LIMIT_SECONDS` | `5.0` | *Deadline* compartido (LP primario + min-CVaR); al expirar responde `503` (`Retry-After: 5`). |
| `PORTFOLIO_LOG_LEVEL` | `INFO` | Nivel de logging aplicado al logger `portfolio_optimizer`. |
| `PORTFOLIO_ENVIRONMENT` / `PORTFOLIO_DEBUG` | `development` / `false` | Entorno reportado en `/health` y flag debug de FastAPI. |
| `PORTFOLIO_APP_NAME` / `PORTFOLIO_APP_VERSION` | `Portfolio Optimizer API` / `0.1.0` | Metadatos expuestos en OpenAPI y `/health`. |
| `PORT` *(solo Docker)* | `8080` | Puerto de escucha de Uvicorn dentro del contenedor. |

---

## Referencias

- Arquitectura para producción: [`docs/architecture.md`](docs/architecture.md)
- Dataset de ejemplo: [`data/sample_returns.csv`](data/sample_returns.csv)
- Investigación cuantitativa y guía operativa: [`research/literature_review.md`](research/literature_review.md), [`research/results/benchmark_report.md`](research/results/benchmark_report.md), [`AGENTS.md`](AGENTS.md)
