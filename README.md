# Portfolio Optimization Service

API HTTP en Python 3.12 para optimización cuantitativa de portafolios *long-only* sobre retornos diarios históricos (`POST /optimize-portfolio`), junto a su propuesta de arquitectura productiva ([`docs/architecture.md`](docs/architecture.md)).

- **Servicio desplegado (UI + API):** https://portfolio-optimizer-production-24fbccab.up.railway.app
- **Documentación OpenAPI (Scalar):** https://portfolio-optimizer-production-24fbccab.up.railway.app/docs
- **Healthcheck:** https://portfolio-optimizer-production-24fbccab.up.railway.app/health

![Interfaz interactiva — Portfolio Optimizer](docs/assets/tie-out-workbench.png)

## Quickstart

**Local (Python 3.12+ y `uv`):**

```bash
uv sync && uv run uvicorn portfolio_optimizer.main:app --reload
```

**Docker (`non-root`, puerto `8080`):**

```bash
docker build -t portfolio-optimizer . && docker run --rm -p 8080:8080 portfolio-optimizer
```

## Uso de la API (`POST /optimize-portfolio`)

Recibe `multipart/form-data` con `file` (CSV de retornos diarios en decimal, fechas/datetimes ISO 8601), `risk_level` (techo anualizado de riesgo `> 0`) y `max_weight` (tope por activo en `(0, 1]`):

```bash
curl -X POST https://portfolio-optimizer-production-24fbccab.up.railway.app/optimize-portfolio \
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

*(Nota: con `risk_level=1.0` y `max_weight=0.15` sobre `sample_returns.csv`, el techo de riesgo no resulta activo —`CVaR95 = 0.482 < 1.0`— y el LP asigna `0.15` a los 6 ETFs de mayor media muestral y `0.10` a `SPY`. Con `risk_level=0.25` arriba, la restricción sí activa rotación defensiva).*

- **Manejo estricto de errores:** todos los errores HTTP usan `{"error": {"code": "...", "details": {...}}}` sin relajar restricciones ni emitir pesos parciales:
  - `413` (`file_too_large`): corte en streaming ASGI antes del parseo multipart (`> 10 MiB`).
  - `422`: parámetros inválidos (`NaN`/`Inf`, sintaxis), CSV malformado o fuera de `-1.0 <= r <= 4.0`, o presupuesto infactible (`risk_level_infeasible` incluye `min_achievable_risk`, p. ej. `0.230952` con `risk_level=0.05`).
  - `503` (`Retry-After`): saturación de concurrencia (`server_busy`) o *deadline* del solver (`solver_time_limit_exceeded`).

## Método de Optimización y Por Qué

El motor resuelve un problema lineal disperso (**SciPy HiGHS**) de **Type-1 Wasserstein DRO Mean-CVaR** ($\alpha = 0.95$, $\epsilon = 0.05 \cdot \tilde{\sigma}$ donde $\tilde{\sigma}$ es la volatilidad diaria mediana, anualizado por $\sqrt{252}$):

```math
\max_{w} \; \hat{\mu}^\top w - \epsilon \|w\|_\infty \quad \text{s.a.} \quad \widehat{\text{CVaR}}_{0.95}(w) + \frac{\epsilon}{1 - 0.95}\|w\|_\infty \le \frac{\text{risk\_level}}{\sqrt{252}}, \quad \sum_i w_i = 1, \quad 0 \le w_i \le \text{max\_weight}
```

- **Colas pesadas reales en `data/sample_returns.csv` (`501×12`):** curtosis en exceso mediana de `8.49` (máx. `22.73` en `SPY`) y ratios CVaR(95%)/Vol de `2.063x` (`FLCH`) a `4.184x` (`BIL`). La varianza de Markowitz subestima sistemáticamente el riesgo de cola.
- **Robustez ante error de estimación sin complejidad innecesaria:** el radio de Wasserstein penaliza la concentración ($\ell_\infty$) tanto en retorno esperado como en CVaR, resolviéndose de forma exacta y determinista en **`~5.5–6.6 ms` p50** (`12×501`) y **`~35–38 ms` p95** (`100×1000`) solo con `numpy` y `scipy`.
- **Evidencia empírica (Student-t con $\nu = 4$, 500 ensayos):** sobre los 500 ensayos totales, ambos modelos entregan ~38% de portafolios factibles dentro del techo CVaR95 (`38.2%` DRO vs `38.4%` CVaR estándar), pero DRO convierte violaciones silenciosas de cola (`36.4%` vs `51.4%`) en rechazos explícitos *fail-closed* `422` (`25.4%` vs `10.2%`) — reduciendo las violaciones condicionales a `48.8%` (vs `57.2%` CVaR y `78.6%` Markowitz) y bajando el CVaR realizado en `-332 bps` sobre pares factibles (`p < 0.0001`). Ver detalle completo en [`research/results/benchmark_report.md`](research/results/benchmark_report.md).

## Decisiones, Trade-offs y Limitaciones Conocidas

- **Motor de riesgo, no generador de *alpha*:** sobre la ventana alcista corta de `sample_returns.csv` (`2023–2025`), `1/N` logra mayor Sharpe OOS (`1.034` vs `0.832`, consistente con DeMiguel et al., 2009), pero `1/N` no puede hacer cumplir un presupuesto `risk_level`.
- **Cota *in-sample* y tasa de rechazo conservadora:** `risk_level` acota el CVaR *worst-case* sobre la muestra histórica (escalado por $\sqrt{252}$ bajo supuesto i.i.d.) y $\epsilon$ es una calibración empírica; bajo colas $t_4$ extremas, DRO rechaza *fail-closed* (`422`) un `25.4%` de los escenarios.
- **Retornos de precio vs *total return*:** en `sample_returns.csv`, `BIL` rinde `-0.01%` anual porque el archivo excluye dividendos/cupones; en producción el pipeline exige series *total return*.
- **Alcance deliberado:** el servicio expone el endpoint abierto para pruebas directas (sin auth ni Redis delante del LP de `~5.5–6.6 ms`); la arquitectura con gateway, acceso interno separado, cola y persistencia privada se detalla en [`docs/architecture.md`](docs/architecture.md).

## Verificación y Documentación

```bash
./scripts/ci/run-linter.sh                           # ruff (TID252) + basedpyright
./scripts/ci/run-tests.sh                            # AST hexagonal + unit + Hypothesis + E2E (cov >= 95%)
./scripts/ci/smoke-test.sh                           # build Docker + smoke E2E
uv run --group research python research/benchmark.py # regenera benchmark_report.md
```

- **Arquitectura para producción:** [`docs/architecture.md`](docs/architecture.md)
- **Investigación cuantitativa y benchmark:** [`research/literature_review.md`](research/literature_review.md) · [`research/results/benchmark_report.md`](research/results/benchmark_report.md)
- **Configuración (`PORTFOLIO_*`) y arquitectura interna:** [`.devcontainer/.env.example`](.devcontainer/.env.example) · [`AGENTS.md`](AGENTS.md)
