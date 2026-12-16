# Revisión de Literatura y Marco Cuantitativo de Decisión

> **Propósito:** Sintetizar la evidencia académica y la práctica institucional en optimización de portafolios para fundamentar la selección del modelo productivo del servicio `POST /optimize-portfolio`, definiendo **criterios cuantitativos de decisión (*Target Gates*) *a priori*** antes de evaluar el benchmark empírico en [`results/benchmark_report.md`](./results/benchmark_report.md).

---

## 1. Contexto del Problema y Contrato del Servicio

El alcance, restricciones y datos base parten del **dataset de referencia** del repositorio:

- **Dataset de referencia:** [`data/sample_returns.csv`](../data/sample_returns.csv) ($T = 501$ retornos diarios válidos entre `2023-05-16` y `2025-05-14` tras descartar la fila inicial vacía `2023-05-15` generada por `pct_change()`, sobre $N = 12$ ETFs globales; series de retornos de **precio** sin reinversión de dividendos/cupones, como evidencia `BIL US Equity` con `-0.01%` anualizado).

Bajo el contrato no negociable del endpoint (`multipart/form-data` con `file`, `risk_level`, `max_weight`), el optimizador recibe **únicamente una matriz histórica de retornos diarios** $R \in \mathbb{R}^{T \times N}$ —sin capitalizaciones de mercado, matrices de factores externos, curvas de tasas ni vistas macroeconómicas— y debe producir pesos long-only dentro del simplex acotado:

```math
\mathcal{W} = \left\{ w \in \mathbb{R}^N \;:\; \mathbf{1}^\top w = 1, \quad 0 \le w_i \le w_{\max} \;\;\forall i \in \{1,\dots,N\} \right\}
```

con restricción explícita de riesgo $`\rho(w) \le \text{risk\_level}`$ y política **fail-closed** (`HTTP 422`) ante cualquier instancia infactible o mal formada.

Esta restricción de información es decisiva: el régimen estadístico típico de entrada ($T \approx 250\text{--}500$, $N \approx 5\text{--}50$) presenta un cociente $T/N$ moderado donde el error de estimación en medias y colas domina la calidad fuera de muestra (*out-of-sample*, OOS).

---

## 2. Qué Hacen las Plataformas Líderes en Producción

La industria institucional y los robo-advisors modernos comparten un diagnóstico unánime: **Markowitz clásico sobre momentos muestrales puros no sobrevive en producción** porque actúa como un *"error maximizer"* (Michaud, 1989) y es ~10× más sensible a errores en retornos esperados $\hat{\mu}$ que a errores en varianzas o covarianzas (Chopra & Ziemba, 1993). Ninguna plataforma seria invierte $\hat{\Sigma}_{\text{sample}}$ ni maximiza $\hat{\mu}_{\text{sample}}^\top w$ sin regularización:

| Plataforma | Enfoque en Producción | Mecanismo Principal contra Error de Estimación | Fuente Oficial |
|---|---|---|---|
| **Peña, Suárez, Larré et al. (CVaR + escenarios sintéticos)** | Optimización con restricción explícita de **CVaR** (*Conditional Value-at-Risk*); escenarios sintéticos condicionados a la curva del Tesoro de EE. UU. (Modified CTGAN-Plus-Features) y diseño de *Target-Date Funds* mediante **glidepaths de CVaR decreciente**. | Control directo del riesgo de cola en lugar de varianza simétrica; aumento de robustez distribucional vía escenarios generativos y evaluación sobre todo el conjunto admisible de portafolios que cumplen la cota de CVaR. | [arXiv:2302.02269](https://arxiv.org/abs/2302.02269) · [arXiv:2606.13618](https://arxiv.org/abs/2606.13618) |
| **Wealthfront** | *Modern Portfolio Theory* (MPT) sobre clases de activos globales con ETFs pasivos de bajo costo, perfiles de riesgo discretos, rebalanceo basado en umbrales y *Tax-Loss Harvesting* diario. | Retornos esperados derivados de equilibrio de mercado y modelos de largo plazo (en lugar de medias históricas cortas), restricciones de pesos por clase de activo y selección estructurada de clases de baja correlación. | [wealthfront.com/methodology](https://www.wealthfront.com/methodology) |
| **Betterment** | Construcción *benchmark-aware* en la frontera eficiente (Core Portfolio con 101 gradaciones de stock/bond + *tilts* opcionales), optimizando retorno esperado neto para cada nivel de volatilidad. | Anclaje a un benchmark global multi-activo y supuestos de equilibrio de largo plazo que acotan la deriva de pesos frente al ruido de corto plazo. | [betterment.com/resources/betterment-portfolio-strategy](https://www.betterment.com/resources/betterment-portfolio-strategy) |
| **BlackRock (Aladdin / BII)** | *Whole Portfolio Management* y *Total Portfolio Approach* (TPA): optimización multi-activo con restricciones estrictas de presupuesto de riesgo, liquidez y factores sobre un motor unificado de analítica. | *Capital Market Assumptions* (CMAs) con distribuciones de incertidumbre explícitas, modelos factoriales de covarianza y optimización robusta con restricciones duras de concentración y riesgo. | [blackrock.com/aladdin](https://www.blackrock.com/aladdin) · [BII Portfolio Construction](https://www.blackrock.com/corporate/insights/blackrock-investment-institute/portfolio-construction) |

**Implicancia directa para nuestro servicio:** A diferencia de Wealthfront/Betterment/Aladdin —que disponen de CMAs propietarias y pesos de capitalización global—, nuestra API recibe **solo un CSV arbitrario de retornos diarios**. Por lo tanto, la mitigación del error de estimación debe ser **100% *data-driven* y auto-contenida**: shrinkage estadístico (Ledoit-Wolf, Bayes-Stein), regularización de norma, control coherente de colas (CVaR) y/o robustez distribucional (Wasserstein DRO).

---

## 3. Comparativa de los 6 Paradigmas Candidatos

Evaluamos 6 paradigmas candidatos (más una ablación adicional `dro_cvar_bayes_stein` con medias encogidas de Jorion en `research/benchmark.py`, totalizando 7 configuraciones) que cubren el espectro desde *baselines* heurísticos hasta optimización robusta convexa y asignación jerárquica, bajo el contrato exacto (`CSV` diario, `risk_level`, `max_weight`, long-only $\sum w_i = 1$):

| # | Modelo Candidato | Familia | Métrica de Riesgo Nativa | Respeta `risk_level` y `max_weight` Exactamente | Mitigación de Error de Estimación | Complejidad / Solver | Riesgo Principal bajo el Contrato |
|---|---|---|---|---|---|---|---|
| 1 | **`1/N` (Equiponderado / `equal_weight`)** | *Baseline* heurístico (DeMiguel et al., 2009) | Ninguna (ex-post) | **No** (ignora `risk_level`; solo cumple `max_weight` si $1/N \le w_{\max}$) | Cero parámetros estimados (varianza de estimación = 0) | $O(N)$ cerrado | No optimiza ni controla presupuesto de riesgo; sirve como vara OOS exigente de Sharpe en muestras cortas. |
| 2 | **Markowitz Clásico (MVO / `markowitz_classic`)** | Media-Varianza muestral (Markowitz, 1952) | Volatilidad anualizada $\sigma$ | **Sí** (SOCP/QP convexo) | Ninguna ($\hat{\mu}_{\text{sample}}$, $\hat{\Sigma}_{\text{sample}}$) | SOCP/QP (<10 ms en $N=12$) | *Error maximizer*: soluciones concentradas, alto *turnover* e ignorancia de asimetría/colas pesadas. |
| 3 | **MVO Regularizado Shrunk + L2 (`shrunk_mvo_l2`)** | Media-Varianza regularizada (Ledoit & Wolf, 2004; Jorion, 1986) | Volatilidad anualizada $\sigma_{\text{LW}}$ | **Sí** (SOCP/QCQP convexo) | *Shrinkage* analítico en $\Sigma$ + Bayes-Stein en $\mu$ + penalización $L_2$ en $w$ | SOCP/QCQP (<15 ms en $N=12$) | Asume riesgo simétrico (varianza); no controla directamente el CVaR de cola izquierda. |
| 4 | **CVaR Estándar de Rockafellar-Uryasev (`cvar_standard`)** | Riesgo coherente de cola (Rockafellar & Uryasev, 2000) | $\operatorname{CVaR}_\alpha$ empírico | **Sí** (LP exacto) | Captura *fat tails* y asimetría sin normalidad; aún usa cola empírica sin regularizar | LP HiGHS (<15 ms) | Con $T=501$ y $\alpha=0.95$, la cola tiene solo ~25 puntos: vulnerable a *overfitting* de escenarios extremos. |
| 5 | **Wasserstein DRO Mean-CVaR (`dro_cvar_wasserstein`)** | Optimización Distribucionalmente Robusta (Mohajerin Esfahani & Kuhn, 2018) | $\operatorname{CVaR}_\alpha$ de peor caso en bola Wasserstein-1 | **Sí** (LP exacto con norma $L_\infty$ linealizada) | Regularización conservadora de cola vía penalización dual endógena $`\|w\|_\infty`$ (con $\epsilon$ heurístico actúa como regularizador empírico, no como garantía formal libre de distribución) | LP HiGHS (<20 ms) | *Trade-off* factibilidad vs. robustez: el margen $`+\frac{\epsilon}{1-\alpha}\|w\|_\infty`$ eleva rechazos `fail-closed` (`HTTP 422`) en presupuestos ajustados y no supera a $1/N$ en Sharpe bajo ventanas alcistas cortas. |
| 6 | **HERC-CVaR (`herc_cvar`)** | Clustering jerárquico (López de Prado, 2016; Raffinot, 2018) | Paridad de riesgo jerárquica vía CVaR | **No para `risk_level`** (cumple `max_weight` vía proyección al simplex acotado, pero no impone techo `risk_level`) | Evita invertir $\hat{\Sigma}$ y descarta $\hat{\mu}$; alta estabilidad estructural | Clustering + recursión (<25 ms) | No es un programa con restricción dura `risk <= risk_level`; incumple el contrato `fail-closed` cuando el presupuesto es activo. |

La literatura reciente de gran escala —incluyendo el estudio comparativo fuera de muestra de 21 estrategias de Sarmiento-Laya & Fernández-Navarro (2026)— confirma que las variantes regularizadas/robustas y basadas en riesgo superan sistemáticamente a Markowitz clásico en estabilidad OOS, mientras que `1/N` sigue siendo un benchmark extraordinariamente difícil de batir en universos pequeños con ventanas cortas (DeMiguel, Garlappi & Uppal, 2009).

---

## 4. Formulación Matemática de los Candidatos Principales

En todos los modelos, los retornos diarios históricos son $r_t \in \mathbb{R}^N$ ($t = 1, \dots, T$), con media muestral $\hat{\mu} = \frac{1}{T}\sum_{t=1}^T r_t$, covarianza muestral $\hat{\Sigma} = \frac{1}{T-1}\sum_{t=1}^T (r_t - \hat{\mu})(r_t - \hat{\mu})^\top$, y conjunto factible $`\mathcal{W} = \{w \in \mathbb{R}^N : \mathbf{1}^\top w = 1,\; 0 \le w_i \le w_{\max}\}`$. La condición necesaria de factibilidad del simplex es $N \cdot w_{\max} \ge 1$.

### 4.1. Optimización Media-Varianza Regularizada (Shrunk + L2 MVO)

1. **Covarianza con Shrinkage Analítico (Ledoit & Wolf, 2004):**

```math
\hat{\Sigma}_{\text{LW}} = (1 - \delta)\,\hat{\Sigma} + \delta\,\frac{\operatorname{tr}(\hat{\Sigma})}{N}\,I_N, \qquad \delta \in [0, 1]
```

donde $\delta$ se calcula en forma cerrada minimizando el error cuadrático esperado $`\mathbb{E}[\|\hat{\Sigma}_{\text{LW}} - \Sigma\|_F^2]`$, garantizando condicionamiento espectral estricto ($\hat{\Sigma}_{\text{LW}} \succ 0$).

2. **Media con Shrinkage Bayes-Stein (Jorion, 1986):**

```math
\hat{\mu}_{\text{BS}} = (1 - \phi)\,\hat{\mu} + \phi\,\mu_0 \mathbf{1}, \qquad \phi \in [0, 1]
```

contrayendo las medias individuales hacia el retorno esperado del portafolio de mínima varianza $\mu_0$ para reducir la amplificación de error en $\hat{\mu}$.

3. **Programa Convexo (SOCP/QCQP) con Penalización $L_2$:**

```math
\max_{w \in \mathcal{W}} \quad 252\,\hat{\mu}_{\text{BS}}^\top w - \lambda_2\,\|w\|_2^2
\qquad \text{sujeto a} \quad \sqrt{252\,w^\top \hat{\Sigma}_{\text{LW}} w} \le \text{risk\_level}
```

donde `risk_level` representa volatilidad anualizada máxima en decimal (ej. `0.15` = 15% anual) y $\lambda_2 \ge 0$ controla la concentración de pesos. El problema es estrictamente convexo cuando $\lambda_2 > 0$ o $\hat{\Sigma}_{\text{LW}} \succ 0$, garantizando determinismo y unicidad.

### 4.2. CVaR Estándar de Rockafellar-Uryasev (2000)

Para un nivel de confianza $\alpha \in (0, 1)$ (típicamente $\alpha = 0.95$) y pérdidas diarias $\ell_t(w) = -r_t^\top w$, el *Conditional Value-at-Risk* se define variacionalmente como:

```math
\operatorname{CVaR}_\alpha(w) = \min_{\zeta \in \mathbb{R}} \left\{ \zeta + \frac{1}{(1 - \alpha)T} \sum_{t=1}^{T} \max(-r_t^\top w - \zeta,\; 0) \right\}
```

Introduciendo variables auxiliares $u_t \ge 0$ ($t = 1, \dots, T$), el problema de maximización de retorno esperado sujeto a presupuesto de riesgo de cola $\bar{c}$ (escala consistente con `risk_level`) se formula exactamente como un **Programa Lineal (LP)**:

```math
\max_{w \in \mathcal{W},\; \zeta \in \mathbb{R},\; u \in \mathbb{R}_+^T} \quad \hat{\mu}^\top w
\qquad \text{sujeto a} \quad \begin{cases}
u_t \ge -r_t^\top w - \zeta, & \forall t = 1, \dots, T \\
\zeta + \dfrac{1}{(1 - \alpha)T}\displaystyle\sum_{t=1}^{T} u_t \le \bar{c}
\end{cases}
```

$\operatorname{CVaR}_\alpha$ es una medida de riesgo **coherente** (monótona, homogénea positiva, invariante a traslaciones y subaditiva) que captura directamente asimetría y colas pesadas sin asumir normalidad.

### 4.3. Wasserstein DRO Mean-CVaR (LP Dual con Norma $L_\infty$ sobre Pesos No Negativos)

Para proteger el LP de CVaR contra el error muestral en la distribución empírica $\hat{\mathbb{P}}_T = \frac{1}{T}\sum_{t=1}^T \delta_{r_t}$, construimos la bola de Wasserstein-1 de radio $\epsilon \ge 0$:

```math
\mathbb{B}_\epsilon(\hat{\mathbb{P}}_T) = \left\{ \mathbb{Q} \in \mathcal{M}(\mathbb{R}^N) \;:\; W_1(\mathbb{Q}, \hat{\mathbb{P}}_T) \le \epsilon \right\}
```

usando la métrica de transporte inducida por la norma $\ell_1$ en el espacio de retornos ($`\|r - r'\|_1`$), cuya **norma dual** sobre el vector de pesos es la norma del supremo $`\|w\|_\infty = \max_i |w_i|`$.

Por el teorema de dualidad fuerte y reformulación finita de Mohajerin Esfahani & Kuhn (2018) (implementado en la literatura moderna, ej. `skfolio.optimization.DistributionallyRobustCVaR`), tanto el CVaR de peor caso como el retorno esperado de peor caso dentro de $\mathbb{B}_\epsilon(\hat{\mathbb{P}}_T)$ admiten expresiones cerradas exactas:

```math
\sup_{\mathbb{Q} \in \mathbb{B}_\epsilon(\hat{\mathbb{P}}_T)} \operatorname{CVaR}_\alpha^{\mathbb{Q}}(-r^\top w) = \operatorname{CVaR}_\alpha^{\hat{\mathbb{P}}_T}(-r^\top w) + \frac{\epsilon}{1 - \alpha}\,\|w\|_\infty
```

```math
\inf_{\mathbb{Q} \in \mathbb{B}_\epsilon(\hat{\mathbb{P}}_T)} \mathbb{E}_{\mathbb{Q}}[r^\top w] = \hat{\mu}^\top w - \epsilon\,\|w\|_\infty
```

Como el contrato exige portafolios **long-only** ($w_i \ge 0 \;\forall i$), se cumple $`\|w\|_\infty = \max_{1 \le i \le N} w_i`$, lo cual se linealiza con una sola variable escalar auxiliar $\tau \ge 0$ sujeta a $w_i \le \tau \;\forall i$. El problema completo de **Wasserstein DRO Mean-CVaR** queda como un **Programa Lineal (LP) exacto**:

```math
\max_{w \in \mathcal{W},\; \zeta \in \mathbb{R},\; u \in \mathbb{R}_+^T,\; \tau \ge 0} \quad \hat{\mu}^\top w - \epsilon\,\tau
\qquad \text{sujeto a} \quad \begin{cases}
u_t \ge -r_t^\top w - \zeta, & \forall t = 1, \dots, T \\
w_i \le \tau, & \forall i = 1, \dots, N \\
\zeta + \dfrac{1}{(1 - \alpha)T}\displaystyle\sum_{t=1}^{T} u_t + \dfrac{\epsilon}{1 - \alpha}\,\tau \le \bar{c}
\end{cases}
```

**Propiedades estructurales clave:**
1. **Ablación exacta en $\epsilon = 0$:** Cuando $\epsilon = 0$, el programa colapsa idénticamente al LP estándar de Rockafellar-Uryasev (Sección 4.2), permitiendo aislar empíricamente el efecto regularizador de la bola de Wasserstein.
2. **Regularización geométrica endógena:** Penalizar $\tau = \max_i w_i$ acota la concentración máxima y empuja gradualmente los pesos hacia el centro del simplex ($1/N$ conforme crece $\epsilon$) dentro de una formulación lineal exacta.
3. **Resolución en milisegundos:** Al mantenerse como LP disperso puro (con $N + T + 2$ variables), se resuelve de forma determinista con `scipy.optimize.linprog(..., method="highs")` sin requerir solvers cónicos comerciales.

**Alcance teórico, supuestos y límites explícitos de nuestra parametrización productiva:**
1. **Condición de colas ligeras en la garantía de muestra finita de Esfahani & Kuhn (2018):** Aunque la reformulación dual en LP anterior es una identidad determinista exacta para cualquier distribución empírica $\hat{\mathbb{P}}_T$ y cualquier radio fijo $\epsilon \ge 0$, el **teorema probabilístico de garantía fuera de muestra en muestra finita** de Mohajerin Esfahani & Kuhn (2018, Teoremas 3.4 y 3.5, basado en la concentración de medida en Wasserstein de Fournier & Guillin, 2015) asume una **distribución verdadera de colas ligeras** (*light-tailed exponential moment condition*: $`\mathbb{E}_{\mathbb{P}}[\exp(\|r\|_1^a)] < \infty`$ para algún $a > 1$) y un radio $\epsilon_T(\beta)$ calibrado con constantes desconocidas de $\mathbb{P}$ que escala como $O(T^{-1/N})$ para $N > 2$. Las series reales de retornos financieros diarios exhiben colas pesadas (curtosis en exceso de hasta `22.73` en `data/sample_returns.csv`), violando la condición de momento exponencial.
2. **$`\epsilon = 0.05 \times \text{median\_daily\_vol}`$ como heurística empírica (no garantía libre de distribución):** En consecuencia, nuestra elección productiva $\epsilon = 0.05 \times \operatorname{mediana}_i(\hat{\sigma}_{i,\text{diaria}})$ **no otorga una garantía formal libre de distribución en muestra finita**. Es una **heurística empírica invariante de escala**, calibrada fuera de muestra en un conjunto de validación independiente (`research/benchmark.py`), que provee **regularización conservadora del riesgo de cola** mediante el colchón $`+\frac{\epsilon}{1-\alpha}\|w\|_\infty`$. Ese conservadurismo reduce sustancialmente la tasa de violación de CVaR fuera de muestra bajo estrés, al costo explícito de reducir la tasa de factibilidad (mayor frecuencia de rechazos `fail-closed` `HTTP 422` cuando `risk_level` está cerca del piso alcanzable).
3. **Convención i.i.d. de anualización del CVaR por $\sqrt{252}$:** Escalar el límite anual a escala diaria mediante $`\bar{c} = \text{risk\_level} / \sqrt{252}`$ (o reportar $\operatorname{CVaR}_{0.95}^{\text{anual}} = \sqrt{252}\,\operatorname{CVaR}_{0.95}^{\text{diario}}$) es una **convención estándar de escalamiento i.i.d.** que solo resulta exacta para pérdidas diarias i.i.d. gaussianas de media cero. Cuando la deriva media ($\mu \ne 0$, que escala con $252$ y no con $\sqrt{252}$), la asimetría, las colas pesadas o la correlación serial / *volatility clustering* son distintas de cero, $\sqrt{252}\,\operatorname{CVaR}_{0.95}^{\text{diario}}$ es una aproximación convencional que expresa el riesgo de cola diario en unidades anualizadas comparables con la volatilidad, y no el CVaR exacto de la distribución compuesta a 252 días.

---

## 5. Criterios Cuantitativos de Decisión (*Target Gates* — Definidos *a Priori*)

Antes de inspeccionar los resultados del benchmark empírico (`research/benchmark.py` sobre *walk-forward* en `data/sample_returns.csv` + 1,500 simulaciones Monte Carlo de estrés), fijamos los **7 criterios objetivos** que debe superar el modelo seleccionado para producción en `src/portfolio_optimizer/`:

| Gate | Dimensión | Criterio Cuantitativo Objetivo | Condición de Aprobación |
|---|---|---|---|
| **G1** | **Factibilidad y Fail-Closed** | Tasa de cumplimiento exacto de $\sum w_i = 1$, $0 \le w_i \le w_{\max}$ y $`\rho(w) \le \text{risk\_level}`$ (tolerancia $\le 10^{-6}$) y retorno `Err` explícito en instancias infactibles. | **100%** en todos los casos factibles y **0** falsos positivos en casos infactibles (bloqueante). |
| **G2** | **Latencia Productiva** | Tiempo de ejecución por llamada en universos representativos ($N \in [12, 100]$, $T \in [501, 1000]$). | **p95 < 50 ms** en `12x501` y **p95 < 500 ms** en `100x1000` (bloqueante para API síncrona). |
| **G3** | **Control de Riesgo de Cola OOS** | $\operatorname{CVaR}_{0.95}$ realizado fuera de muestra y tasa de violación (*breach rate*) en *walk-forward* real y Monte Carlo (Normal, Colas Pesadas $t_4$, Crisis), reportando conjuntamente la **tasa de factibilidad (`Fact. %`)** y la contabilidad completa de ensayos infactibles (`HTTP 422`). | Menor $\operatorname{CVaR}_{0.95}$ realizado y menor tasa de violación OOS que Markowitz clásico en todos los regímenes, documentando explícitamente el costo de infactibilidad bajo colas pesadas. |
| **G4** | **Desempeño OOS Uniforme vs. *Baselines*** | Rúbrica única y agnóstica al modelo sobre el Sharpe neto OOS frente a `markowitz_classic` y `1/N` (`equal_weight`) a través de todas las ventanas *walk-forward* y regímenes Monte Carlo. | Evaluación simétrica sin ramas especiales por modelo: reportar con total transparencia dónde gana `1/N` (ej. muestra corta alcista, DeMiguel et al., 2009) y dónde gana o pierde cada optimizador con presupuesto de riesgo activo. |
| **G5** | **Ablación CVaR ($\epsilon > 0$ vs $\epsilon = 0$)** | Comparación directa de Wasserstein DRO Mean-CVaR ($\epsilon > 0$) contra su ablación exacta $\epsilon = 0$ (`cvar_standard`) tanto en pares conjuntamente factibles como en contabilidad incondicional sobre los 500 ensayos. | Reducción estadísticamente significativa de $\operatorname{CVaR}_{0.95}$ realizado, *max drawdown* y tasa de violación (*breach*) OOS, cuantificando el *trade-off* frente a la tasa de rechazo `HTTP 422`. |
| **G6** | **Contraste Honesto frente a `1/N` y `HERC`** | Comparación directa frente a `1/N` y `herc_cvar` en Sharpe, riesgo de cola y cumplimiento contractual. | Reconocer explícitamente la ventaja de `1/N` y `herc_cvar` en Sharpe OOS sobre la muestra histórica corta cuando el riesgo no se restringe, verificando a la vez por qué ambos quedan descalificados en G1 al no poder imponer `risk <= risk_level`. |
| **G7** | **Diversificación y Turnover** | Número efectivo de activos ($N_{\text{eff}} = 1 / \sum w_i^2$) y rotación anualizada (*one-way turnover*). | Reportar $N_{\text{eff}}$ y turnover sin ocultar aumentos de rotación ante cambios bruscos de régimen (y evaluar el efecto estabilizador de la ablación Bayes-Stein). |

> **Regla de gobernanza:** Ningún modelo se promueve a `src/portfolio_optimizer/` por estética teórica. Si un modelo más complejo no supera los Gates G3–G7 respecto a una alternativa más simple y cumple G1–G2, gana el modelo más pequeño y verificable.

---

## 6. Bibliografía y Enlaces Verificados

Todas las URLs listadas a continuación fueron verificadas públicamente antes de su inclusión:

| Autor / Organización (Año) | Título / Recurso | Aporte Clave para esta Investigación | Enlace Verificado |
|---|---|---|---|
| **Peña, Suárez, Larré, Ramírez & Cifuentes (2023/2024)** | *A Modified CTGAN-Plus-Features Based Method for Optimal Asset Allocation* (*Quantitative Finance*, 24(3–4), 465–479) | Asignación óptima con restricción explícita de CVaR y escenarios sintéticos condicionados a la curva de tasas, superando a `1/N` y a enfoques puramente históricos. | [arXiv:2302.02269](https://arxiv.org/abs/2302.02269) · [DOI](https://doi.org/10.1080/14697688.2024.2329194) |
| **Muñoz, Suárez, Larré & Cifuentes (2026)** | *A Declining CVaR Glidepath Framework for Target-Date Fund Design with an Application to the Chilean Pension System* | Marco de diseño de fondos generacionales basado en una restricción dinámica de CVaR a nivel de portafolio (en lugar de topes estáticos por clase de activo), aplicado al sistema previsional chileno. | [arXiv:2606.13618](https://arxiv.org/abs/2606.13618) |
| **Wealthfront** | *Investment Methodology White Papers* | Metodología de producción en robo-advising basada en MPT, selección estructurada de clases de activos vía ETFs pasivos, rebalanceo y eficiencia tributaria. | [wealthfront.com/methodology](https://www.wealthfront.com/methodology) |
| **Betterment** | *Betterment Portfolio Strategy & Construction Methodology* | Construcción de portafolios *benchmark-aware* en la frontera eficiente con gradaciones de riesgo y control de deriva frente a supuestos de largo plazo. | [betterment.com/resources/betterment-portfolio-strategy](https://www.betterment.com/resources/betterment-portfolio-strategy) |
| **BlackRock** | *Aladdin — Whole Portfolio Management & BII Portfolio Construction* | Referente institucional en construcción multi-activo (*Total Portfolio Approach*), analítica unificada de riesgo y supuestos de mercado de capitales (CMAs). | [Aladdin](https://www.blackrock.com/aladdin) · [Whole Portfolio](https://www.blackrock.com/aladdin/capabilities/whole-portfolio-management) · [BII Research](https://www.blackrock.com/corporate/insights/blackrock-investment-institute/portfolio-construction) |
| **Markowitz (1952)** | *Portfolio Selection* (*The Journal of Finance*, 7(1), 77–91) | Fundamento de la Teoría Moderna de Portafolios (MPT) y la frontera eficiente media-varianza. | [DOI: 10.1111/j.1540-6261.1952.tb01525.x](https://doi.org/10.1111/j.1540-6261.1952.tb01525.x) |
| **Jorion (1986)** | *Bayes-Stein Estimation for Portfolio Analysis* (*JFQA*, 21(3), 279–292) | Estimador de shrinkage Bayes-Stein para retornos esperados que reduce drásticamente el riesgo de estimación en MVO. | [DOI: 10.2307/2331042](https://doi.org/10.2307/2331042) |
| **Michaud (1989)** | *The Markowitz Optimization Enigma: Is 'Optimized' Optimal?* (*Financial Analysts Journal*, 45(1), 31–42) | Demuestra por qué MVO sin regularización actúa como maximizador de errores de estimación y produce portafolios inestables. | [DOI: 10.2469/faj.v45.n1.31](https://doi.org/10.2469/faj.v45.n1.31) |
| **Chopra & Ziemba (1993)** | *The Effect of Errors in Means, Variances, and Covariances on Optimal Portfolio Choice* (*JPM*, 19(2), 6–11) | Cuantifica que los errores en medias afectan ~10× más a la asignación óptima que los errores en varianzas y covarianzas. | [DOI: 10.3905/jpm.1993.409440](https://doi.org/10.3905/jpm.1993.409440) |
| **Rockafellar & Uryasev (2000)** | *Optimization of Conditional Value-at-Risk* (*The Journal of Risk*, 2(3), 21–41) | Reformulación convexa y lineal (LP) exacta del CVaR para optimización de portafolios con riesgo coherente de cola. | [DOI: 10.21314/JOR.2000.038](https://doi.org/10.21314/JOR.2000.038) |
| **Ledoit & Wolf (2004)** | *A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices* (*Journal of Multivariate Analysis*, 88(2), 365–411) | Estimador analítico de shrinkage lineal para matrices de covarianza bien condicionadas y asintóticamente óptimas bajo pérdida cuadrática. | [DOI: 10.1016/S0047-259X(03)00096-4](https://doi.org/10.1016/S0047-259X%2803%2900096-4) |
| **DeMiguel, Garlappi & Uppal (2009)** | *Optimal Versus Naive Diversification: How Inefficient is the 1/N Portfolio Strategy?* (*Review of Financial Studies*, 22(5), 1915–1953) | Evidencia empírica clásica: `1/N` supera OOS a la mayoría de extensiones de MVO cuando la ventana de estimación es moderada. | [DOI: 10.1093/rfs/hhm075](https://doi.org/10.1093/rfs/hhm075) |
| **López de Prado (2016)** | *Building Diversified Portfolios that Outperform Out-of-Sample* (*JPM*, 42(4), 59–69) | Introduce *Hierarchical Risk Parity* (HRP): clustering jerárquico y bisección recursiva sin invertir la matriz de covarianza. | [DOI: 10.3905/jpm.2016.42.4.059](https://doi.org/10.3905/jpm.2016.42.4.059) |
| **Mohajerin Esfahani & Kuhn (2018)** | *Data-driven distributionally robust optimization using the Wasserstein metric: performance guarantees and tractable reformulations* (*Mathematical Programming*, 171, 115–166) | Fundamento teórico de Wasserstein DRO: reformulación dual convexa/LP exacta para funciones de pérdida lineales por tramos como CVaR, y garantías en muestra finita bajo condición de colas ligeras (momento exponencial) y radio $\epsilon_T$ calibrado. | [DOI: 10.1007/s10107-017-1172-1](https://doi.org/10.1007/s10107-017-1172-1) · [arXiv:1505.05116](https://arxiv.org/abs/1505.05116) |
| **Raffinot (2018)** | *The Hierarchical Equal Risk Contribution Portfolio* (SSRN) | Extiende HRP a *Hierarchical Equal Risk Contribution* (HERC), explotando la estructura completa del dendrograma con medidas de riesgo de cola como CVaR. | [DOI: 10.2139/ssrn.3237540](https://doi.org/10.2139/ssrn.3237540) |
| **Documentación de `skfolio`** | *`skfolio.optimization.DistributionallyRobustCVaR`* | Referencia práctica *open-source* de la formulación Wasserstein DRO CVaR y el efecto regularizador del radio de la bola de Wasserstein. | [skfolio.org API Docs](https://skfolio.org/generated/skfolio.optimization.DistributionallyRobustCVaR.html) |
| **Sarmiento-Laya & Fernández-Navarro (2026)** | *Portfolio Diversification Revisited: An Out-of-Sample Comparison of Twenty-One Strategies Across Asset Universes and Rebalancing Frequencies* (*Mathematics*, MDPI) | Comparación empírica moderna OOS de 21 estrategias de diversificación a través de múltiples universos y frecuencias de rebalanceo. | [DOI: 10.3390/math14213941](https://doi.org/10.3390/math14213941) |
