# Reporte de Benchmark Cuantitativo — Optimización de Portafolios

> **Reproducibilidad:** Generado de forma determinista mediante `uv run --group research python research/benchmark.py` (semilla maestra MC `42`, semilla de calibración `1042`, semilla de *bootstrap* `4242`, semilla de latencia `9001`). Cada estadístico resumen de este documento se calcula dinámicamente a partir de `research/results/benchmark_results.json`.

## 1. Diagnóstico Empírico de `data/sample_returns.csv`

- **Dimensiones:** `501` observaciones diarias válidas (`2023-05-16` a `2025-05-14`) x `12` ETFs (fila 0 completamente `NaN` descartada limpiamente).
- **No-Normalidad Severa (Colas Pesadas):** Curtosis en exceso mediana = **8.49** (máxima **22.73** en `SPY US Equity`). En los `12` activos, los cocientes empíricos CVaR(95%)/Vol oscilan entre `2.063x` (`FLCH US Equity`) y `4.184x` (`BIL US Equity`; `2.452x` en `CEMB US Equity` excluyendo el ETF de T-Bills) frente al referente gaussiano i.i.d. de media cero de `2.063x`.
- **Cuasi-Colinealidad:** Correlación máxima por pares = **0.9871** (`QQQM US Equity` vs `VUG US Equity`; media fuera de la diagonal = `0.4436`), lo que provoca mal condicionamiento al invertir la covarianza muestral sin regularizar.
- **Parámetro de Escala:** Volatilidad diaria mediana por activo = `0.013279` (`21.08%` anualizada), utilizada como unidad adimensional de escala en el radio heurístico $`\epsilon = \text{mult} \times \text{median\_daily\_vol}`$.
- **Hallazgo de Retornos Solo de Precio (`BIL US Equity` = `-0.01%` anualizado):** La inspección dinámica del activo de menor volatilidad (`BIL US Equity`, ETF de US T-Bills 1-3 meses, volatilidad anualizada `1.39%`) revela un retorno medio aritmético anualizado de **`-0.01%`** (CAGR `-0.02%`) entre `2023-05-16` y `2025-05-14` pese a tasas Fed / rendimientos de T-Bills de ~5% en dicho periodo, acompañado de `24` caídas diarias `< -20 bps` (ajustes mensuales de precio ex-dividendo; asimetría `-4.08`, CVaR(95%)/Vol `4.184x`). Esto confirma que `data/sample_returns.csv` contiene **retornos de precio sin reinversión de dividendos ni cupones** en lugar de retornos totales (*total return*), subestimando el retorno esperado de renta fija (`BIL US Equity` `-0.01%`, `CEMB US Equity` `+1.48%`) frente a renta variable y generando colas izquierdas artificiales en cada corte mensual ex-dividendo. Un pipeline productivo de inversiones debe ingerir series ***total-return*** ajustadas por distribuciones.

### Resumen Empírico por Activo (`data/sample_returns.csv`)

| Ticker | Ret. Medio Anual | CAGR | Vol. Anual | CVaR95 Anual | CVaR95 / Vol | Asimetría | Curtosis Exc. |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SPY US Equity` | +19.10% | +19.41% | 16.53% | 36.79% | 2.225x | +1.14 | 22.73 |
| `FTEC US Equity` | +26.51% | +26.31% | 25.15% | 57.29% | 2.278x | +0.68 | 12.22 |
| `KOMP US Equity` | +13.35% | +11.26% | 23.20% | 49.35% | 2.127x | +0.26 | 4.27 |
| `QQQM US Equity` | +25.43% | +26.10% | 21.20% | 47.76% | 2.253x | +0.72 | 12.29 |
| `SOXX US Equity` | +27.98% | +23.53% | 37.15% | 84.03% | 2.262x | +0.53 | 8.85 |
| `FLCH US Equity` | +11.24% | +7.10% | 29.61% | 61.07% | 2.063x | +0.11 | 5.53 |
| `VUG US Equity` | +26.54% | +27.57% | 20.96% | 47.81% | 2.281x | +0.66 | 12.74 |
| `IAUM US Equity` | +23.90% | +25.52% | 15.23% | 33.30% | 2.187x | -0.04 | 1.36 |
| `FLIN US Equity` | +15.25% | +15.23% | 14.64% | 34.27% | 2.341x | -0.72 | 6.37 |
| `XLY US Equity` | +21.52% | +21.08% | 21.92% | 48.31% | 2.204x | +0.54 | 8.12 |
| `BIL US Equity` | -0.01% | -0.02% | 1.39% | 5.83% | 4.184x | -4.08 | 15.55 |
| `CEMB US Equity` | +1.48% | +1.37% | 4.85% | 11.88% | 2.452x | -0.66 | 3.66 |

## 2. Matriz Uniforme de Criterios de Decisión (Gates 1-5)

Las 7 configuraciones candidatas se evalúan bajo **una única rúbrica uniforme y agnóstica al modelo**, sin ramas específicas por candidato. Multiplicador calibrado del radio de Wasserstein (seleccionado *out-of-sample* sobre la semilla independiente de calibración `1042`): **`epsilon_multiplier = 0.050`**.

| Modelo | Gate 1: Contrato y Fail-Closed | Gate 2: SLA de Latencia | Gate 3: Riesgo de Cola vs MVO | Gate 4: Sharpe OOS (6 Eval.) | Gate 5: Diversificación y Rotación | Resumen de Gates |
|---|---|---|---|---|---|---|
| `equal_weight` | FAIL | PASS | PARTIAL | PARTIAL (3/6) | PASS | Descalificado (falla Gate 1; 2/5 PASS) |
| `markowitz_classic` | PASS | PASS | FAIL | PARTIAL (3/6) | FAIL | 2/5 PASS, 1 PARTIAL |
| `shrunk_mvo_l2` | PASS | PASS | PARTIAL | PARTIAL (2/6) | FAIL | 2/5 PASS, 2 PARTIAL |
| `cvar_standard` | PASS | PASS | PARTIAL | FAIL (1/6) | FAIL | 2/5 PASS, 1 PARTIAL |
| `dro_cvar_wasserstein` | PASS | PASS | PASS | PARTIAL (2/6) | FAIL | 3/5 PASS, 1 PARTIAL |
| `dro_cvar_bayes_stein` | PASS | PASS | PASS | FAIL (0/6) | PARTIAL | 3/5 PASS, 1 PARTIAL |
| `herc_cvar` | FAIL | PASS | PASS | PARTIAL (3/6) | PASS | Descalificado (falla Gate 1; 3/5 PASS) |

**Definiciones Uniformes de los Gates y Transparencia de *Trade-Offs*:**
- **Gate 1 (Contrato y *Fail-Closed*):** Suma exacta en el simplex, cotas por activo, pesos finitos, cumplimiento ex-ante `risk <= risk_level` en todo presupuesto factible, rechazo *fail-closed* `422` ante presupuestos o topes infactibles y determinismo exacto (`<= 1e-12`).
- **Gate 2 (SLA de Latencia):** p95 `< 50 ms` en `12x501` y `< 500 ms` en `100x1000`.
- **Gate 3 (Control de Riesgo de Cola OOS):** CVaR(95%) realizado *out-of-sample* estrictamente menor que `markowitz_classic` tanto en *Walk-Forward* Expansivo Mensual como en los 3 regímenes Monte Carlo, más menor tasa de violación de CVaR(95%) en Colas Pesadas (`PASS` = 5/5; `PARTIAL` = subconjunto).
- **Gate 4 (Rúbrica Uniforme de Sharpe Neto OOS en 6 Evaluaciones):** Cuenta en cuántas de las 6 evaluaciones OOS principales (*Walk-Forward* Expansivo Mensual, Expansivo Semanal y Móvil 180d Mensual; Monte Carlo Normal, Colas Pesadas $t_4$ y Crisis) un modelo alcanza Sharpe neto `>= max(equal_weight, markowitz_classic)`. `PASS` exige `>= 5/6` victorias (dominancia conjunta en muestra real y pruebas sintéticas); `PARTIAL` exige `2/6`-`4/6`; `FAIL` corresponde a `<= 1/6`. **Ningún modelo obtiene `PASS` en el Gate 4**: en la muestra real alcista de 2 años, `herc_cvar` (`1.054`) y `equal_weight` (`1.034`) superan a todos los optimizadores que maximizan retorno (`markowitz_classic` `0.966`, `dro_cvar_wasserstein` `0.832`), reproduciendo a DeMiguel et al. (2009), mientras que bajo Monte Carlo sintético con presupuestos de riesgo equiparados (`Normal` y `Colas Pesadas`), `equal_weight` y `herc_cvar` quedan `0.18`-`0.20` puntos de Sharpe por debajo de `dro_cvar_wasserstein` y fallan el Gate 1 al no imponer `risk_level`.
- **Gate 5 (Diversificación y Rotación):** Exige $N_{\text{eff}}$ `>= 7.3` tanto en *Walk-Forward* como en MC de Colas Pesadas, además de una rotación anualizada `< 0.92x` / `< 0.90x` respecto a `markowitz_classic` y `cvar_standard` en MC de Colas Pesadas y Crisis.

## 3. Calibración del Radio de Wasserstein ($\epsilon$) y Barrido de Ablación

Para evitar sobreajustar hiperparámetros sobre los escenarios de prueba del Experimento C, el multiplicador heurístico en $`\epsilon = \text{mult} \times \text{median\_daily\_vol}`$ se barrió sobre `[0.0, 0.01, 0.025, 0.05, 0.1, 0.25]` **tanto** en el backtest *Walk-Forward* expansivo (`cvar_budget=0.248`, mensual) como en un **conjunto Monte Carlo independiente de calibración** (`seed=1042`, `150` ensayos x `3` regímenes = `450` ensayos/punto, `cvar_budget=0.309`). Fijar `mult = 0.000` recupera exactamente `cvar_standard` de Rockafellar-Uryasev. Obsérvese la frontera explícita entre factibilidad y robustez: incrementar `eps_mult` reduce monótonamente el CVaR(95%) OOS realizado a cambio de reducir la factibilidad mínima por régimen cuando el riesgo de peor caso supera presupuestos ajustados.

| Variante | `eps_mult` | WF Sharpe | WF CVaR95 | WF Rot. Anual | WF $N_{\text{eff}}$ | WF Infact. | Cal-MC Normal Sh | Cal-MC Colas Pes. Sh | Cal-MC Crisis Ret. | Cal-MC Colas Pes. CVaR95 | Fact. Mín. (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dro_cvar_wasserstein` | `0.000` | 0.848 | 0.3825 | 1.038 | 7.01 | 0 | 1.281 | 1.425 | -5.50% | 0.3390 | 90.7% |
| `dro_cvar_wasserstein` | `0.010` | 0.859 | 0.3739 | 1.051 | 7.02 | 0 | 1.289 | 1.432 | -5.45% | 0.3325 | 90.0% |
| `dro_cvar_wasserstein` | `0.025` | 0.874 | 0.3622 | 1.086 | 7.04 | 0 | 1.301 | 1.430 | -5.25% | 0.3252 | 85.3% |
| `dro_cvar_wasserstein` | `0.050` | 0.832 | 0.3506 | 1.242 | 7.35 | 0 | 1.317 | 1.472 | -5.05% | 0.3140 | 76.7% |
| `dro_cvar_wasserstein` | `0.100` | 0.977 | 0.3214 | 0.730 | 8.45 | 2 | 1.302 | 1.367 | -5.10% | 0.3079 | 47.3% |
| `dro_cvar_wasserstein` | `0.250` | INFACT. | - | - | - | inicio | 1.587 | INFACT. | -4.52% | INFACT. | 0.0% |
| `dro_cvar_bayes_stein` | `0.000` | 0.848 | 0.3825 | 1.038 | 7.01 | 0 | 1.281 | 1.425 | -5.50% | 0.3390 | 90.7% |
| `dro_cvar_bayes_stein` | `0.010` | 0.859 | 0.3739 | 1.051 | 7.02 | 0 | 1.289 | 1.432 | -5.41% | 0.3325 | 90.0% |
| `dro_cvar_bayes_stein` | `0.025` | 0.877 | 0.3623 | 1.136 | 7.08 | 0 | 1.300 | 1.426 | -5.23% | 0.3254 | 85.3% |
| `dro_cvar_bayes_stein` | `0.050` | 0.856 | 0.3500 | 1.072 | 8.08 | 0 | 1.308 | 1.457 | -5.20% | 0.3151 | 76.7% |
| `dro_cvar_bayes_stein` | `0.100` | 0.966 | 0.3206 | 0.766 | 8.61 | 2 | 1.273 | 1.357 | -4.94% | 0.3093 | 47.3% |
| `dro_cvar_bayes_stein` | `0.250` | INFACT. | - | - | - | inicio | 1.630 | INFACT. | -4.52% | INFACT. | 0.0% |

## 4. Experimento A — Barrido Directo del Contrato de API e Integridad del Gate 1

Asignaciones de un solo paso sobre la muestra completa `data/sample_returns.csv` (`501 x 12`, `max_weight = 0.15`) recorriendo `risk_level` en `[0.05, 0.10, 0.15, 0.25, 0.35, 1.00]`.

| Modelo | `0.05` | `0.10` | `0.15` | `0.25` | `0.35` | `1.00` (No vinculante) | Gate 1 |
|---|---|---|---|---|---|---|---|
| `equal_weight` | vol=0.151, cvar=0.335, N_eff=12.00 **INCUMPLE** | vol=0.151, cvar=0.335, N_eff=12.00 **INCUMPLE** | vol=0.151, cvar=0.335, N_eff=12.00 **INCUMPLE** | vol=0.151, cvar=0.335, N_eff=12.00 | vol=0.151, cvar=0.335, N_eff=12.00 | vol=0.151, cvar=0.335, N_eff=12.00 | FAIL |
| `markowitz_classic` | 422 Infact. (mín=0.095) | vol=0.100, cvar=0.219, N_eff=6.95 | vol=0.150, cvar=0.333, N_eff=7.34 | vol=0.200, cvar=0.450, N_eff=6.90 | vol=0.200, cvar=0.450, N_eff=6.90 | vol=0.200, cvar=0.450, N_eff=6.90 | PASS |
| `shrunk_mvo_l2` | 422 Infact. (mín=0.094) | vol=0.101, cvar=0.221, N_eff=6.95 | vol=0.152, cvar=0.338, N_eff=7.26 | vol=0.200, cvar=0.450, N_eff=6.90 | vol=0.200, cvar=0.450, N_eff=6.90 | vol=0.200, cvar=0.450, N_eff=6.90 | PASS |
| `cvar_standard` | 422 Infact. (mín=0.199) | 422 Infact. (mín=0.199) | 422 Infact. (mín=0.199) | vol=0.115, cvar=0.250, N_eff=7.15 | vol=0.158, cvar=0.350, N_eff=6.92 | vol=0.200, cvar=0.450, N_eff=6.90 | PASS |
| `dro_cvar_wasserstein` | 422 Infact. (mín=0.231) | 422 Infact. (mín=0.231) | 422 Infact. (mín=0.231) | vol=0.101, cvar=0.219, N_eff=7.21 | vol=0.145, cvar=0.318, N_eff=7.20 | vol=0.200, cvar=0.450, N_eff=6.90 | PASS |
| `dro_cvar_bayes_stein` | 422 Infact. (mín=0.231) | 422 Infact. (mín=0.231) | 422 Infact. (mín=0.231) | vol=0.102, cvar=0.220, N_eff=7.52 | vol=0.151, cvar=0.325, N_eff=8.65 | vol=0.198, cvar=0.446, N_eff=7.00 | PASS |
| `herc_cvar` | vol=0.125, cvar=0.275, N_eff=10.54 **INCUMPLE** | vol=0.125, cvar=0.275, N_eff=10.54 **INCUMPLE** | vol=0.125, cvar=0.275, N_eff=10.54 **INCUMPLE** | vol=0.125, cvar=0.275, N_eff=10.54 **INCUMPLE** | vol=0.125, cvar=0.275, N_eff=10.54 | vol=0.125, cvar=0.275, N_eff=10.54 | FAIL |

### Pesos Exactos — Referencia No Vinculante (`risk_level = 1.0`, `max_weight = 0.15`)

| Ticker | `equal_weight` | `markowitz_classic` | `shrunk_mvo_l2` | `cvar_standard` | `dro_cvar_wasserstein` | `dro_cvar_bayes_stein` | `herc_cvar` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SPY US Equity` | 0.0833 | 0.1000 | 0.1000 | 0.1000 | 0.1000 | 0.1429 | 0.0701 |
| `FTEC US Equity` | 0.0833 | 0.1500 | 0.1500 | 0.1500 | 0.1500 | 0.1429 | 0.0524 |
| `KOMP US Equity` | 0.0833 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0803 |
| `QQQM US Equity` | 0.0833 | 0.1500 | 0.1500 | 0.1500 | 0.1500 | 0.1429 | 0.0488 |
| `SOXX US Equity` | 0.0833 | 0.1500 | 0.1500 | 0.1500 | 0.1500 | 0.1429 | 0.0685 |
| `FLCH US Equity` | 0.0833 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0863 |
| `VUG US Equity` | 0.0833 | 0.1500 | 0.1500 | 0.1500 | 0.1500 | 0.1429 | 0.0488 |
| `IAUM US Equity` | 0.0833 | 0.1500 | 0.1500 | 0.1500 | 0.1500 | 0.1429 | 0.0776 |
| `FLIN US Equity` | 0.0833 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0970 |
| `XLY US Equity` | 0.0833 | 0.1500 | 0.1500 | 0.1500 | 0.1500 | 0.1429 | 0.0811 |
| `BIL US Equity` | 0.0833 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1500 |
| `CEMB US Equity` | 0.0833 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1391 |

### Verificación Matemática Estricta y Casos Borde del Gate 1

| Modelo | Máx `|sum(w)-1|` | Máx Err. Cota | Riesgo Ex-Ante OK | Fail-Closed (`rl=0.001`) | Fail-Closed (`cap=0.05`) | Dif. Determ. | Dif. Perm. | Gate 1 |
|---|---:|---:|:---:|:---:|:---:|---:|---:|:---:|
| `equal_weight` | `0.00e+00` | `0.00e+00` | NO | NO | SÍ | `0.00e+00` | `0.00e+00` | **FAIL** |
| `markowitz_classic` | `1.11e-16` | `0.00e+00` | SÍ | SÍ | SÍ | `0.00e+00` | `3.47e-16` | **PASS** |
| `shrunk_mvo_l2` | `3.33e-16` | `0.00e+00` | SÍ | SÍ | SÍ | `0.00e+00` | `3.89e-16` | **PASS** |
| `cvar_standard` | `1.11e-16` | `0.00e+00` | SÍ | SÍ | SÍ | `0.00e+00` | `6.25e-17` | **PASS** |
| `dro_cvar_wasserstein` | `4.44e-16` | `0.00e+00` | SÍ | SÍ | SÍ | `0.00e+00` | `3.09e-16` | **PASS** |
| `dro_cvar_bayes_stein` | `1.11e-16` | `0.00e+00` | SÍ | SÍ | SÍ | `0.00e+00` | `1.94e-16` | **PASS** |
| `herc_cvar` | `0.00e+00` | `0.00e+00` | NO | NO | SÍ | `0.00e+00` | `1.39e-17` | **FAIL** |

## 5. Experimento B — Backtest *Walk-Forward Out-of-Sample* (`data/sample_returns.csv`)

Evaluación *walk-forward* estrictamente causal sobre `321` días hábiles *out-of-sample* (`2024-02-02` a `2025-05-14`, tras una ventana inicial de entrenamiento de `180` días). Costo de transacción = `10 bps` por dólar transado (`0.0010 * sum(|w_target - w_drifted|)`) sobre pesos con deriva orgánica diaria. Los presupuestos de riesgo están equiparados bajo equivalencia gaussiana (`CVaR_95 = 2.063 * sigma`) para comparar modelos de Volatilidad frente a modelos de CVaR.

### 5.1 Principal: Ventana Expansiva (180d+), Mensual (21d) (`vol=0.12` / `cvar=0.248`)

| Modelo | Ret. Neto | Vol. Anual | Sharpe Neto | Sortino Neto | CVaR95 Realizado | Max DD | Rot. Anual 1-Vía | $N_{\text{eff}}$ | Rebal. Infact. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `equal_weight` | 17.34% | 16.77% | **1.034** | 1.548 | 38.09% | -16.05% | 0.21 | 12.00 | 0/16 |
| `markowitz_classic` | 16.04% | 16.61% | **0.966** | 1.412 | 38.65% | -15.68% | 0.83 | 7.17 | 0/16 |
| `shrunk_mvo_l2` | 16.16% | 16.74% | **0.966** | 1.412 | 38.94% | -15.79% | 0.80 | 7.20 | 0/16 |
| `cvar_standard` | 13.63% | 16.07% | **0.848** | 1.212 | 38.25% | -14.80% | 1.04 | 7.01 | 0/16 |
| `dro_cvar_wasserstein` | 12.09% | 14.52% | **0.832** | 1.180 | 35.06% | -13.54% | 1.24 | 7.35 | 0/16 |
| `dro_cvar_bayes_stein` | 12.58% | 14.69% | **0.856** | 1.218 | 35.00% | -14.49% | 1.07 | 8.08 | 0/16 |
| `herc_cvar` | 14.36% | 13.62% | **1.054** | 1.581 | 30.73% | -12.85% | 0.30 | 10.34 | 0/16 |

### 5.2 Rebalanceo Semanal: Ventana Expansiva (180d+), Semanal (5d) (`vol=0.12` / `cvar=0.248`)

| Modelo | Ret. Neto | Vol. Anual | Sharpe Neto | Sortino Neto | CVaR95 Realizado | Max DD | Rot. Anual 1-Vía | $N_{\text{eff}}$ | Rebal. Infact. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `equal_weight` | 17.01% | 16.77% | **1.014** | 1.514 | 38.20% | -16.25% | 0.40 | 12.00 | 0/65 |
| `markowitz_classic` | 15.04% | 16.45% | **0.914** | 1.332 | 38.32% | -16.67% | 1.70 | 7.19 | 0/65 |
| `shrunk_mvo_l2` | 15.23% | 16.57% | **0.919** | 1.340 | 38.62% | -16.73% | 1.64 | 7.20 | 0/65 |
| `cvar_standard` | 13.31% | 15.84% | **0.841** | 1.201 | 37.43% | -16.29% | 1.93 | 7.05 | 0/65 |
| `dro_cvar_wasserstein` | 12.41% | 14.18% | **0.876** | 1.247 | 33.55% | -14.43% | 2.46 | 7.45 | 0/65 |
| `dro_cvar_bayes_stein` | 13.29% | 14.41% | **0.922** | 1.316 | 33.94% | -14.01% | 1.60 | 8.17 | 0/65 |
| `herc_cvar` | 14.07% | 13.68% | **1.028** | 1.540 | 30.81% | -13.00% | 0.56 | 10.37 | 0/65 |

### 5.3 Conservador Estricto: Ventana Expansiva (180d+), Mensual (21d) (`vol=0.08` / `cvar=0.165`)

| Modelo | Ret. Neto | Vol. Anual | Sharpe Neto | Sortino Neto | CVaR95 Realizado | Max DD | Rot. Anual 1-Vía | $N_{\text{eff}}$ | Rebal. Infact. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `equal_weight` | 17.34% | 16.77% | **1.034** | 1.548 | 38.09% | -16.05% | 0.21 | 12.00 | 0/16 |
| `markowitz_classic` | 13.67% | 10.92% | **1.251** | 1.861 | 24.59% | -9.59% | 0.54 | 7.11 | 2/16 |
| `shrunk_mvo_l2` | 13.54% | 10.97% | **1.234** | 1.834 | 24.75% | -9.68% | 0.52 | 7.11 | 2/16 |
| `cvar_standard` | 14.57% | 10.98% | **1.327** | 1.980 | 24.65% | -8.65% | 0.93 | 7.15 | 5/16 |
| `dro_cvar_wasserstein` | INFACTIBLE AL INICIO | - | - | - | - | - | - | - | 1 |
| `dro_cvar_bayes_stein` | INFACTIBLE AL INICIO | - | - | - | - | - | - | - | 1 |
| `herc_cvar` | 14.36% | 13.62% | **1.054** | 1.581 | 30.73% | -12.85% | 0.30 | 10.34 | 0/16 |

### 5.4 Régimen No Vinculante: Ventana Expansiva (180d+), Mensual (21d) (`risk_level=1.0`)

| Modelo | Ret. Neto | Vol. Anual | Sharpe Neto | Sortino Neto | CVaR95 Realizado | Max DD | Rot. Anual 1-Vía | $N_{\text{eff}}$ | Rebal. Infact. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `equal_weight` | 17.34% | 16.77% | **1.034** | 1.548 | 38.09% | -16.05% | 0.21 | 12.00 | 0/16 |
| `markowitz_classic` | 16.49% | 22.44% | **0.735** | 1.084 | 52.14% | -21.37% | 0.67 | 6.90 | 0/16 |
| `shrunk_mvo_l2` | 16.52% | 22.46% | **0.736** | 1.086 | 52.15% | -21.52% | 0.67 | 6.92 | 0/16 |
| `cvar_standard` | 16.49% | 22.44% | **0.735** | 1.084 | 52.14% | -21.37% | 0.67 | 6.90 | 0/16 |
| `dro_cvar_wasserstein` | 16.49% | 22.44% | **0.735** | 1.084 | 52.14% | -21.37% | 0.67 | 6.90 | 0/16 |
| `dro_cvar_bayes_stein` | 15.77% | 21.83% | **0.722** | 1.048 | 51.76% | -21.19% | 0.82 | 6.98 | 0/16 |
| `herc_cvar` | 14.36% | 13.62% | **1.054** | 1.581 | 30.73% | -12.85% | 0.30 | 10.34 | 0/16 |

### 5.5 Robustez en Ventana Móvil: Móvil 180d, Mensual (21d) (`vol=0.12` / `cvar=0.248`)

| Modelo | Ret. Neto | Vol. Anual | Sharpe Neto | Sortino Neto | CVaR95 Realizado | Max DD | Rot. Anual 1-Vía | $N_{\text{eff}}$ | Rebal. Infact. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `equal_weight` | 17.34% | 16.77% | **1.034** | 1.548 | 38.09% | -16.05% | 0.21 | 12.00 | 0/16 |
| `markowitz_classic` | 12.53% | 15.17% | **0.826** | 1.183 | 35.30% | -14.74% | 1.74 | 7.18 | 0/16 |
| `shrunk_mvo_l2` | 12.60% | 15.36% | **0.820** | 1.173 | 35.76% | -14.94% | 1.72 | 7.26 | 0/16 |
| `cvar_standard` | 15.83% | 15.34% | **1.032** | 1.502 | 35.96% | -12.96% | 1.32 | 7.08 | 2/16 |
| `dro_cvar_wasserstein` | 13.89% | 13.84% | **1.004** | 1.463 | 32.36% | -11.42% | 1.38 | 7.11 | 2/16 |
| `dro_cvar_bayes_stein` | 13.69% | 13.91% | **0.984** | 1.431 | 32.53% | -11.43% | 1.36 | 7.33 | 2/16 |
| `herc_cvar` | 14.46% | 13.45% | **1.075** | 1.626 | 30.08% | -12.31% | 0.35 | 10.28 | 0/16 |

## 6. Experimento C — Prueba de Estrés Monte Carlo de 1,500 Ensayos (500 x 3 Regímenes)

Calibrado sobre `data/sample_returns.csv` (`N=12`, `T_train=500`, `T_test=252`, `seed=42`, `max_weight=0.15`, presupuesto activo equiparado `vol=0.15` vs equivalente gaussiano `cvar=0.309`, costos de transacción de `10 bps` en el rebalanceo al mes 1 con deriva orgánica). Para evitar cualquier sesgo de selección oculto cuando ocurren escenarios infactibles, separamos explícitamente tres vistas contables:
1. **Tasa de Factibilidad (`Fact. %`):** Fracción del total de ensayos cuya optimización en $t=0$ resulta factible (su complemento es la tasa de rechazo *fail-closed* `HTTP 422`).
2. **Resúmenes Condicionales a Factibilidad (Secciones 6.1-6.3):** Promedios calculados sobre los `n_feasible` ensayos desplegados de cada modelo. Cuando `Fact. % < 100%` (especialmente en la Sección 6.2 de Colas Pesadas $t_4$), las medias marginales entre modelos condicionan sobre subconjuntos distintos de escenarios.
3. **Contabilidad Incondicional sobre los 500 Ensayos (Sección 6.4) y *Bootstrap* Pareado Condicional a Factibilidad Conjunta (Sección 6.5):** La Sección 6.4 contabiliza de forma incondicional los `500/500` escenarios de Colas Pesadas (reportando conteos infactibles y métricas con *fallback* a caja al `0%`), mientras que la Sección 6.5 evalúa diferencias pareadas estrictamente **condicionadas a factibilidad conjunta** (`n_pairs` escenarios comunes factibles, reportando explícitamente los ensayos `422` excluidos).

### 6.1 Régimen Normal (500 Ensayos — Gaussiana Multivariada Estacionaria)

| Modelo | Ret. Neto Cond. | Sharpe Medio Cond. | Sharpe Med. | Sortino | CVaR95 Cond. | Max DD | Viol. Cond. CVaR>0.309 | Viol. Propia Cond. | $N_{\text{eff}}$ | Rot. Anual | Fact. % (n) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `equal_weight` | 17.39% | **1.111** | 1.126 | 1.741 | 30.37% | -11.75% | 42.8% | 68.0% | 12.00 | 0.19 | 100.0% (500) |
| `markowitz_classic` | 19.84% | **1.304** | 1.323 | 2.055 | 29.58% | -10.94% | 30.0% | 56.8% | 7.11 | 1.05 | 100.0% (500) |
| `shrunk_mvo_l2` | 19.89% | **1.304** | 1.319 | 2.054 | 29.68% | -10.98% | 31.8% | 58.0% | 7.15 | 1.03 | 100.0% (500) |
| `cvar_standard` | 20.53% | **1.280** | 1.300 | 2.015 | 31.19% | -11.56% | 54.4% | 54.4% | 7.09 | 1.03 | 100.0% (500) |
| `dro_cvar_wasserstein` | 19.18% | **1.309** | 1.312 | 2.063 | 28.43% | -10.51% | 20.0% | 20.0% | 7.28 | 1.09 | 100.0% (500) |
| `dro_cvar_bayes_stein` | 19.10% | **1.297** | 1.305 | 2.043 | 28.61% | -10.61% | 21.4% | 21.4% | 7.68 | 1.02 | 100.0% (500) |
| `herc_cvar` | 14.97% | **1.105** | 1.132 | 1.731 | 26.20% | -10.19% | 1.6% | 1.6% | 10.88 | 0.25 | 100.0% (500) |

### 6.2 Régimen de Colas Pesadas (500 Ensayos — Student-t Multivariada Asimétrica, $\nu=4$; Condicional a Factibilidad)

| Modelo | Ret. Neto Cond. | Sharpe Medio Cond. | Sharpe Med. | Sortino | CVaR95 Cond. | Max DD | Viol. Cond. CVaR>0.309 | Viol. Propia Cond. | $N_{\text{eff}}$ | Rot. Anual | Fact. % (n) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `equal_weight` | 17.54% | **1.154** | 1.128 | 1.697 | 40.79% | -13.20% | 90.6% | 66.0% | 12.00 | 0.20 | 100.0% (500) |
| `markowitz_classic` | 17.08% | **1.328** | 1.309 | 1.948 | 42.65% | -11.98% | 78.6% | 49.1% | 7.10 | 0.99 | 97.0% (485) |
| `shrunk_mvo_l2` | 19.48% | **1.335** | 1.315 | 1.959 | 40.33% | -12.08% | 79.6% | 52.7% | 7.16 | 0.97 | 98.0% (490) |
| `cvar_standard` | 16.90% | **1.348** | 1.307 | 1.978 | 33.85% | -10.60% | 57.2% | 57.2% | 7.12 | 1.00 | 89.8% (449) |
| `dro_cvar_wasserstein` | 15.65% | **1.331** | 1.232 | 1.944 | 31.89% | -10.12% | 48.8% | 48.8% | 7.29 | 0.93 | 74.6% (373) |
| `dro_cvar_bayes_stein` | 15.61% | **1.324** | 1.221 | 1.933 | 31.99% | -10.17% | 49.3% | 49.3% | 7.50 | 0.90 | 74.6% (373) |
| `herc_cvar` | 15.15% | **1.152** | 1.115 | 1.692 | 35.17% | -11.36% | 65.6% | 65.6% | 10.72 | 0.29 | 100.0% (500) |

### 6.3 Cambio de Régimen a Crisis / Salto de Correlación (500 Ensayos — Entrenamiento Calmo → Prueba en Crisis 2x Vol + 0.75 Corr)

| Modelo | Ret. Neto Cond. | Sharpe Medio Cond. | Sharpe Med. | Sortino | CVaR95 Cond. | Max DD | Viol. Cond. CVaR>0.309 | Viol. Propia Cond. | $N_{\text{eff}}$ | Rot. Anual | Fact. % (n) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `equal_weight` | -4.21% | **-0.141** | -0.085 | -0.107 | 85.21% | -34.89% | 100.0% | 100.0% | 12.00 | 0.35 | 100.0% (500) |
| `markowitz_classic` | -3.73% | **-0.134** | -0.111 | -0.095 | 78.19% | -32.38% | 100.0% | 100.0% | 7.10 | 1.57 | 100.0% (500) |
| `shrunk_mvo_l2` | -3.72% | **-0.133** | -0.109 | -0.094 | 78.55% | -32.51% | 100.0% | 100.0% | 7.14 | 1.53 | 100.0% (500) |
| `cvar_standard` | -3.73% | **-0.138** | -0.117 | -0.101 | 80.25% | -33.09% | 100.0% | 100.0% | 7.08 | 1.78 | 100.0% (500) |
| `dro_cvar_wasserstein` | -3.55% | **-0.148** | -0.124 | -0.114 | 72.91% | -30.53% | 100.0% | 100.0% | 7.31 | 1.79 | 100.0% (500) |
| `dro_cvar_bayes_stein` | -3.59% | **-0.148** | -0.114 | -0.115 | 73.26% | -30.65% | 100.0% | 100.0% | 7.72 | 1.80 | 100.0% (500) |
| `herc_cvar` | -3.63% | **-0.162** | -0.104 | -0.134 | 72.25% | -30.36% | 100.0% | 100.0% | 10.81 | 0.48 | 100.0% (500) |

### 6.4 Contabilidad Incondicional sobre los 500 Ensayos — Régimen de Colas Pesadas ($t_4$)

Descomposición exhaustiva de los `500` ensayos de Colas Pesadas ($t_4$) en tres resultados mutuamente excluyentes (`Factible y Dentro de CVaR`, `Factible con Violación CVaR OOS`, `Infactible Fail-Closed HTTP 422`), junto con el retorno y Sharpe incondicionales sobre los `500` ensayos bajo la política *fail-closed* de mantener `0%` en caja ante rechazos `HTTP 422`:

| Modelo | Factible y Dentro de CVaR | Factible con Viol. CVaR OOS | Infactible Fail-Closed 422 | Total Infact. o Violación | Ret. Incond. (Caja en 422) | Sharpe Incond. (Caja en 422) |
|---|---:|---:|---:|---:|---:|---:|
| `equal_weight` | 47/500 (9.4%) | 453/500 (90.6%) | 0/500 (0.0%) | 453/500 (90.6%) | 17.54% | 1.154 |
| `markowitz_classic` | 104/500 (20.8%) | 381/500 (76.2%) | 15/500 (3.0%) | 396/500 (79.2%) | 16.56% | 1.288 |
| `shrunk_mvo_l2` | 100/500 (20.0%) | 390/500 (78.0%) | 10/500 (2.0%) | 400/500 (80.0%) | 19.09% | 1.308 |
| `cvar_standard` | 192/500 (38.4%) | 257/500 (51.4%) | 51/500 (10.2%) | 308/500 (61.6%) | 15.18% | 1.211 |
| `dro_cvar_wasserstein` | 191/500 (38.2%) | 182/500 (36.4%) | 127/500 (25.4%) | 309/500 (61.8%) | 11.67% | 0.993 |
| `dro_cvar_bayes_stein` | 189/500 (37.8%) | 184/500 (36.8%) | 127/500 (25.4%) | 311/500 (62.2%) | 11.64% | 0.988 |
| `herc_cvar` | 172/500 (34.4%) | 328/500 (65.6%) | 0/500 (0.0%) | 328/500 (65.6%) | 15.15% | 1.152 |

### 6.5 Pruebas de Significancia por *Bootstrap* Pareado (`B = 10,000` Remuestreos, Condicional a Factibilidad Conjunta)

Calculadas sobre los `n_pairs` ensayos donde **ambos** modelos comparados resultan simultáneamente factibles en $t=0$ (`Excluidos 422` reporta los ensayos omitidos porque al menos un modelo devolvió `422` *fail-closed*; estas comparaciones son **condicionales a factibilidad conjunta**, no incondicionales sobre los `500` escenarios). Valores positivos de $\Delta\text{Sharpe}$, $\Delta\text{NetRet}$ y $\Delta\text{MaxDD}$ (*drawdown* menos profundo) favorecen al modelo DRO; valores negativos de $\Delta\text{CVaR95}$ y $\Delta\text{AnnTO}$ favorecen al modelo DRO.

| Comparación | Régimen | Pares Conjuntos | Excluidos 422 | $\Delta$ Sharpe (p-val) | $\Delta$ NetRet (p-val) | $\Delta$ CVaR95 (p-val) | $\Delta$ MaxDD (p-val) | $\Delta$ Ann TO (p-val) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dro_cvar_wasserstein` vs `markowitz_classic` | `normal_regime` | 500 | 0 | +0.0046 (`0.1650`) | -0.0066 (`<0.0001`) | -0.0115 (`<0.0001`) | +0.0043 (`<0.0001`) | +0.042 (`0.1402`) |
| `dro_cvar_wasserstein` vs `markowitz_classic` | `fat_tail_t4` | 373 | 127 | +0.0490 (`<0.0001`) | -0.0102 (`0.5192`) | -0.1399 (`<0.0001`) | +0.0265 (`<0.0001`) | -0.023 (`0.6098`) |
| `dro_cvar_wasserstein` vs `markowitz_classic` | `crash_regime_shift` | 500 | 0 | -0.0139 (`<0.0001`) | +0.0019 (`0.2268`) | -0.0528 (`<0.0001`) | +0.0186 (`<0.0001`) | +0.225 (`<0.0001`) |
| `dro_cvar_wasserstein` vs `cvar_standard` | `normal_regime` | 500 | 0 | +0.0286 (`<0.0001`) | -0.0135 (`<0.0001`) | -0.0276 (`<0.0001`) | +0.0105 (`<0.0001`) | +0.059 (`0.0588`) |
| `dro_cvar_wasserstein` vs `cvar_standard` | `fat_tail_t4` | 373 | 127 | +0.0322 (`<0.0001`) | -0.0123 (`<0.0001`) | -0.0332 (`<0.0001`) | +0.0106 (`<0.0001`) | -0.088 (`0.0104`) |
| `dro_cvar_wasserstein` vs `cvar_standard` | `crash_regime_shift` | 500 | 0 | -0.0092 (`0.0004`) | +0.0019 (`0.2528`) | -0.0734 (`<0.0001`) | +0.0256 (`<0.0001`) | +0.012 (`0.7044`) |
| `dro_cvar_wasserstein` vs `equal_weight` | `normal_regime` | 500 | 0 | +0.1979 (`<0.0001`) | +0.0179 (`<0.0001`) | -0.0194 (`<0.0001`) | +0.0124 (`<0.0001`) | +0.895 (`<0.0001`) |
| `dro_cvar_wasserstein` vs `equal_weight` | `fat_tail_t4` | 373 | 127 | +0.2328 (`<0.0001`) | -0.0102 (`0.0010`) | -0.0965 (`<0.0001`) | +0.0348 (`<0.0001`) | +0.734 (`<0.0001`) |
| `dro_cvar_wasserstein` vs `equal_weight` | `crash_regime_shift` | 500 | 0 | -0.0063 (`0.4224`) | +0.0067 (`0.0570`) | -0.1229 (`<0.0001`) | +0.0436 (`<0.0001`) | +1.442 (`<0.0001`) |
| `dro_cvar_bayes_stein` vs `markowitz_classic` | `normal_regime` | 500 | 0 | -0.0075 (`0.0410`) | -0.0074 (`<0.0001`) | -0.0098 (`<0.0001`) | +0.0033 (`<0.0001`) | -0.023 (`0.4852`) |
| `dro_cvar_bayes_stein` vs `markowitz_classic` | `fat_tail_t4` | 373 | 127 | +0.0424 (`<0.0001`) | -0.0105 (`0.5192`) | -0.1389 (`<0.0001`) | +0.0260 (`<0.0001`) | -0.053 (`0.2562`) |
| `dro_cvar_bayes_stein` vs `markowitz_classic` | `crash_regime_shift` | 500 | 0 | -0.0145 (`<0.0001`) | +0.0014 (`0.3752`) | -0.0493 (`<0.0001`) | +0.0173 (`<0.0001`) | +0.227 (`<0.0001`) |
| `dro_cvar_bayes_stein` vs `cvar_standard` | `normal_regime` | 500 | 0 | +0.0165 (`<0.0001`) | -0.0143 (`<0.0001`) | -0.0258 (`<0.0001`) | +0.0095 (`<0.0001`) | -0.007 (`0.8426`) |
| `dro_cvar_bayes_stein` vs `cvar_standard` | `fat_tail_t4` | 373 | 127 | +0.0255 (`<0.0001`) | -0.0127 (`<0.0001`) | -0.0321 (`<0.0001`) | +0.0101 (`<0.0001`) | -0.117 (`0.0022`) |
| `dro_cvar_bayes_stein` vs `cvar_standard` | `crash_regime_shift` | 500 | 0 | -0.0099 (`0.0008`) | +0.0014 (`0.3986`) | -0.0699 (`<0.0001`) | +0.0244 (`<0.0001`) | +0.015 (`0.6824`) |
| `dro_cvar_bayes_stein` vs `equal_weight` | `normal_regime` | 500 | 0 | +0.1858 (`<0.0001`) | +0.0171 (`<0.0001`) | -0.0176 (`<0.0001`) | +0.0114 (`<0.0001`) | +0.830 (`<0.0001`) |
| `dro_cvar_bayes_stein` vs `equal_weight` | `fat_tail_t4` | 373 | 127 | +0.2261 (`<0.0001`) | -0.0106 (`0.0002`) | -0.0954 (`<0.0001`) | +0.0344 (`<0.0001`) | +0.705 (`<0.0001`) |
| `dro_cvar_bayes_stein` vs `equal_weight` | `crash_regime_shift` | 500 | 0 | -0.0069 (`0.3464`) | +0.0062 (`0.0682`) | -0.1194 (`<0.0001`) | +0.0423 (`<0.0001`) | +1.445 (`<0.0001`) |

## 7. Experimento D — Escalabilidad y Benchmark de Latencia de API (SLA Gate 2)

Evaluado sobre universos multiactivo correlacionados con restricción de riesgo activa. SLA del Gate 2: p95 `< 50 ms` en `12 x 501` y p95 `< 500 ms` en `100 x 1000`.

> **Nota de Implementación de Solvers:** `cvar_standard`, `dro_cvar_wasserstein` y `dro_cvar_bayes_stein` delegan programas lineales dispersos al solver compilado en C++ **HiGHS** (`scipy.optimize.linprog`). En contraste, `markowitz_classic` y `shrunk_mvo_l2` en `research/models.py` utilizan `scipy.optimize.minimize(method='SLSQP')` para $N \le 35$ (donde MVO es más rápido que HiGHS en `12x501`) y recurren a una rutina propia en Python/NumPy puro de bisección dual lagrangiana + gradiente proyectado acelerado FISTA (`_solve_capped_qp_fista`) para $N > 35$ (`50x501` y `100x1000`), en lugar de un solver QP/SOCP comercial u *open-source* de punto interior compilado en C++. En consecuencia, los tiempos de MVO para $N$ grande reflejan nuestro *baseline* FISTA en Python y no constituyen un benchmark de solvers QP dedicados.

| Modelo | `12x501` p50 (ms) | `12x501` p95 (ms) | `50x501` p50 (ms) | `50x501` p95 (ms) | `100x1000` p50 (ms) | `100x1000` p95 (ms) | SLA Gate 2 |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `equal_weight` | 0.02 | 0.02 | 0.03 | 0.03 | 0.05 | 0.06 | **PASS** |
| `markowitz_classic` | 1.69 | 2.73 | 96.49 | 100.33 | 129.06 | 162.14 | **PASS** |
| `shrunk_mvo_l2` | 2.28 | 3.02 | 115.53 | 123.91 | 139.75 | 144.39 | **PASS** |
| `cvar_standard` | 4.96 | 5.57 | 11.24 | 42.40 | 36.34 | 38.25 | **PASS** |
| `dro_cvar_wasserstein` | 5.51 | 6.07 | 10.71 | 12.49 | 36.30 | 38.20 | **PASS** |
| `dro_cvar_bayes_stein` | 5.78 | 6.32 | 12.63 | 15.34 | 40.35 | 44.53 | **PASS** |
| `herc_cvar` | 0.59 | 0.84 | 2.55 | 3.25 | 7.52 | 7.69 | **PASS** |

## 8. Síntesis Empírica, Pérdidas Explícitas y *Trade-Offs* de Producción

1. **Resultado de DeMiguel et al. (2009) en Muestra Real vs. Cumplimiento Contractual del Gate 1:** En la ventana *walk-forward* alcista real de `321` días (`2024-02-02` a `2025-05-14`), la estrategia libre de estimación `equal_weight` (`1/N`) alcanza un Sharpe neto de **`1.034`** (y `herc_cvar` alcanza **`1.054`**), superando a `dro_cvar_wasserstein` (`0.832`), `cvar_standard` (`0.848`) y `markowitz_classic` (`0.966`). Esto reproduce directamente a DeMiguel, Garlappi & Uppal (2009): en muestras alcistas cortas (`T=501`) donde los datos solo de precio asignan un retorno de `-0.01%` a la liquidez (`BIL US Equity`), la equiponderación evita el error de estimación en medias muestrales. Sin embargo, ni `equal_weight` (`vol=15.14%`, `cvar95=33.50%`) ni `herc_cvar` (`cvar95=27.47%`) pueden imponer un techo arbitrario `risk_level` definido por el cliente ni fallar cerrado con HTTP `422`, quedando ambos descalificados en el **Gate 1**.
2. **Dónde Gana Wasserstein DRO-CVaR (`epsilon_multiplier = 0.050`) — Control de Riesgo de Cola y Violaciones bajo `risk_level`:** Cuando un presupuesto explícito de riesgo está activo a lo largo de `1,500` ensayos sintéticos OOS, los optimizadores basados únicamente en varianza (`markowitz_classic`, `shrunk_mvo_l2`) ignoran el riesgo de cola de momentos superiores (`ExKurt` de hasta `22.73`), sufriendo tasas de violación OOS de CVaR(95%) en Colas Pesadas ($t_4$) de `78.6%` y `79.6%` (incondicionales: `76.2%` y `78.0%`). Por su parte, `cvar_standard` sin regularizar ($\epsilon = 0$) sobreajusta las `25.1` peores observaciones de entrenamiento con `T=501`, violando el presupuesto de CVaR OOS en el `57.2%` de los ensayos factibles de Colas Pesadas (`51.4%` incondicional) y en el `54.4%` de los ensayos Normales. `dro_cvar_wasserstein` reduce las violaciones condicionales de CVaR(95%) OOS a **`48.8%`** en Colas Pesadas (`36.4%` incondicional) y a **`20.0%`** en el régimen Normal, reduciendo simultáneamente el CVaR(95%) realizado pareado frente a `cvar_standard` entre `-276` y `-734 bps` (`p < 0.0001`) e incrementando el Sharpe condicional pareado frente a `cvar_standard` tanto en Normal (`+0.0286`, `p < 0.0001`) como en Colas Pesadas (`+0.0322`, `p < 0.0001` sobre `373` ensayos conjuntamente factibles).
3. **Dónde Pierde Wasserstein DRO-CVaR (*Trade-Offs* Empíricos Explícitos):**
   - *Sharpe en Muestra Real Expansiva Mensual y Móvil:* Queda por debajo de `equal_weight` (`0.832` vs `1.034`) y `markowitz_classic` (`0.966`) en Ventana Expansiva Mensual (sacrificando beta accionario a cambio de `-359 bps` menos de CVaR95 realizado y `+214 bps` menos de MaxDD), y queda detrás de `equal_weight` (`1.034`) y `cvar_standard` (`1.032`) en Ventana Móvil de 180d Mensual (`1.004`, aunque superando a `markowitz_classic` `0.826` por `+0.178`).
   - *Sharpe y Rotación en Rebalanceo Semanal sobre Muestra Real:* En Ventana Expansiva Semanal, `dro_cvar_wasserstein` queda por debajo de `markowitz_classic` (`0.876` vs `0.914`) y `equal_weight` (`1.014`), con mayor rotación anualizada (`2.46` vs MVO `1.70`).
   - *Costo de Infactibilidad Fail-Closed en Colas Pesadas ($t_4$) (`25.4%`):* Incorporar la penalización de peor caso $`+\frac{\epsilon}{1-\alpha}\|w\|_\infty`$ hace que `dro_cvar_wasserstein` rechace **`127/500` (`25.4%`)** ensayos de Colas Pesadas con HTTP `422` (`74.6%` de factibilidad frente a `89.8%` en `cvar_standard` y `97.0%` en `markowitz_classic`). Bajo una política de mantener `0%` en caja ante rechazos `422`, el Sharpe incondicional sobre los `500` ensayos es menor (`0.993` vs `cvar_standard` `1.211` y `markowitz_classic` `1.288`), y el Sharpe marginal condicional (`1.331`) queda levemente por debajo de `cvar_standard` (`1.348`) y `shrunk_mvo_l2` (`1.335`). En el *walk-forward* Conservador Estricto (`cvar=0.165`, Sección 5.3), DRO-CVaR resulta inmediatamente infactible en $t=0$.
   - *Sharpe Negativo Crudo en Crisis Sintética y Rotación al Rebalancear (`FAIL` en Gate 5):* En `crash_regime_shift`, `dro_cvar_wasserstein` pierde en Sharpe negativo crudo frente a `markowitz_classic` (`-0.148` vs `-0.134`, diferencia pareada `-0.0139`) y presenta mayor rotación anualizada en la transición a crisis del día 21 (`1.79` vs MVO `1.57`), aun cuando pierde menos retorno neto (`-3.55%` vs `-3.73%`), reduce el CVaR95 realizado en `-528 bps` y reduce el MaxDD en `+186 bps` (debido a que una menor volatilidad del portafolio encoge el denominador cuando el ratio de Sharpe es negativo).
4. **Ablación con *Shrinkage* de Medias Bayes-Stein (`dro_cvar_bayes_stein`):** Reemplazar las medias muestrales por medias contraídas de Bayes-Stein (Jorion, 1986) dentro del mismo LP de Wasserstein mejora la diversificación (`PARTIAL` en el Gate 5; $N_{\text{eff}}$ en *Walk-Forward* `8.08` vs `7.35`) y reduce la rotación semanal *walk-forward* (`1.60` vs `2.46`, elevando el Sharpe semanal a `0.922`) y la rotación en Colas Pesadas (`0.90` vs `0.93`) con latencia HiGHS comparable (`6.32 ms` vs `6.07 ms` en `12x501`; `44.53 ms` vs `38.20 ms` en `100x1000`), quedando `0.007`-`0.012` puntos de Sharpe por debajo de `dro_cvar_wasserstein` puro en los regímenes sintéticos de Colas Pesadas y Normal. Incrementar `eps_mult` a `0.100` reduce de forma similar la rotación mensual *walk-forward* a `0.73` ($N_{\text{eff}}$ `8.45`), pero desploma la factibilidad de calibración en Colas Pesadas a `47.3%`.
5. **Alcance Teórico y Recomendación para Producción:** Aprobando **3/5** *gates* (`Gates 1, 2, 3`, más `PARTIAL` en el Gate 4 —empatado con `dro_cvar_bayes_stein` en el mayor puntaje entre los modelos que cumplen el Gate 1—), se recomienda `dro_cvar_wasserstein` (`eps_mult = 0.050`, LP en HiGHS con p95 de `6.07 ms` en `12x501` y `38.20 ms` en `100x1000`) para el endpoint productivo `POST /optimize-portfolio` **específicamente para protección de riesgo de cola sujeta a presupuesto**, bajo tres salvedades explícitas de ingeniería: (i) $`\epsilon = 0.05 \times \text{median\_daily\_vol}`$ es un regularizador empírico invariante de escala y no una garantía formal en muestra finita de Esfahani & Kuhn (2018) (la cual exige colas ligeras con momentos exponenciales finitos); (ii) escalar el CVaR diario por $\sqrt{252}$ es una convención i.i.d. de media cero y no el riesgo exacto compuesto multi-periodo; y (iii) dado que el margen conservador de Wasserstein dispara rechazos *fail-closed* HTTP `422` con mayor frecuencia ante presupuestos estrechos, la API debe retornar siempre `min_achievable_risk` en su respuesta `422` y alimentarse en producción con series *total-return* ajustadas por dividendos y cupones.
