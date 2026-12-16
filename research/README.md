# Espacio de Investigación Cuantitativa

Este directorio aísla la investigación cuantitativa exploratoria, la síntesis bibliográfica y los benchmarks empíricos respecto del servicio productivo en `src/portfolio_optimizer/`, de modo que los scripts experimentales y artefactos de simulación nunca contaminen el paquete de ejecución ni la imagen Docker.

## Dataset Fuente Inmutable

Toda la investigación, los supuestos de modelamiento y los benchmarks se fundamentan estrictamente en el **dataset fuente inmutable** (no modificar este archivo):

- **Dataset de ejemplo:** [`data/sample_returns.csv`](../data/sample_returns.csv)

## Índice de Investigación

| Artefacto | Propósito |
|---|---|
| [`literature_review.md`](./literature_review.md) | Revisión del estado del arte (robo-advisors de la industria + artículos cuantitativos fundacionales con URLs públicas verificadas), formulaciones matemáticas (Shrunk+L2 MVO, CVaR de Rockafellar-Uryasev, Wasserstein DRO Mean-CVaR) y criterios cuantitativos de decisión *a priori* (G1–G7). |
| [`models.py`](./models.py) | Implementaciones independientes de los 6 modelos candidatos de optimización de portafolios (`1/N`, Markowitz clásico, Shrunk+L2 MVO, CVaR estándar de Rockafellar-Uryasev, Wasserstein DRO Mean-CVaR —incluyendo su ablación Bayes-Stein— y HERC-CVaR) bajo el contrato exacto de la API. |
| [`benchmark.py`](./benchmark.py) | Evaluación reproducible *walk-forward out-of-sample* sobre `data/sample_returns.csv`, pruebas de estrés Monte Carlo de 1,500 ensayos (regímenes normal, colas pesadas y crisis) y perfilamiento de latencia. |
| [`results/benchmark_report.md`](./results/benchmark_report.md) | Reporte cuantitativo generado dinámicamente que compara todos los candidatos frente a los criterios de decisión definidos en `literature_review.md`. |

## Reproducción del Benchmark

Ejecutar la suite completa *walk-forward* + Monte Carlo con semillas aleatorias fijas mediante el grupo aislado de dependencias `research`:

```bash
uv run --group research python research/benchmark.py
```

## Reglas del Espacio de Investigación

- Mantener el código productivo estrictamente bajo `src/portfolio_optimizer/`.
- No importar desde `research/` dentro de `src/` ni `tests/`.
- Tratar `data/sample_returns.csv` como fuente de verdad inmutable de solo lectura.
- Registrar parámetros reproducibles y semillas aleatorias fijas en cada corrida de benchmark.
