---
name: portfolio-architect
description: Use when adding a new portfolio optimizer model, application use case, HTTP endpoint, domain value object, or domain error in this portfolio optimization repository, or when reviewing hexagonal layer boundaries and mathematical invariants.
---

# Portfolio Architect — Blueprints de Extensión

Guía paso a paso para escalar `src/portfolio_optimizer/` respetando las 4 capas hexagonales, la pureza de `domain` y los guardarraíles mecánicos (`ruff` `TID252`, `basedpyright`, `tests/structure/test_layer_dependencies.py`, `pytest --cov-fail-under=95`).

## Invariantes Globales (No Negociables)

- **Imports absolutos siempre:** `from portfolio_optimizer...` (prohibidos los imports relativos por `TID252`).
- **Dominio 100% stdlib:** ningún import de terceros ni de otras capas dentro de `domain/`.
- **Una sola raíz de composición:** todo cableado concreto de adaptadores, casos de uso y routers vive en `src/portfolio_optimizer/presentation/factory.py`.
- **Fail-closed:** errores esperados viajan como `Err(DomainError)`; excepciones imprevistas propagan como `500` ruidoso.

---

## Blueprint 1: Agregar un Nuevo Modelo de Optimización

1. **Crear el adaptador en `src/portfolio_optimizer/infrastructure/optimizers/<modelo>.py`.**
   - Implementar el Protocol `PortfolioOptimizer` definido en `src/portfolio_optimizer/domain/ports.py`.
   - Firma de entrada/salida estrictamente tipada sobre objetos de dominio (`optimize(self, returns: ReturnsMatrix, constraints: OptimizationConstraints) -> DomainResult[OptimalPortfolio]`).
   - Convertir los datos numéricos dentro del adaptador (NumPy/SciPy/CVXPY); jamás filtrar arrays o tipos de librerías de vuelta al dominio.
   - Devolver `Err(...)` (subtipo explícito de `DomainError`) ante problemas infactibles o mal condicionados esperados; no tragar excepciones inesperadas del solver.
   - Garantizar determinismo: sin aleatoriedad o con semilla fija determinista y tolerancias explícitas.

2. **Registrar el adaptador en `src/portfolio_optimizer/presentation/factory.py`.**
   - Instanciar el optimizador aquí (leyendo selección/parámetros desde `src/portfolio_optimizer/infrastructure/settings.py` si es configurable).
   - Nunca instanciar el optimizador dentro de `application/` ni de una ruta HTTP.

3. **Agregar suite de invariantes matemáticos en `tests/unit/`** (casos parametrizados y/o property-based):
   - **Presupuesto:** `abs(sum(weights.values()) - 1.0) <= tol`
   - **Cotas long-only y finitud:** `0.0 <= w <= max_weight + tol` y `math.isfinite(w)` para cada activo
   - **Restricción de riesgo:** `risk_metric(weights) <= risk_level + tol`
   - **Fail-closed ante infactibilidad:** retorna `Err(...)` cuando `N * max_weight < 1.0` o cuando `risk_level` es menor al riesgo mínimo alcanzable del universo
   - **Determinismo:** dos llamadas con las mismas entradas producen pesos idénticos
   - **Invarianza por permutación:** permutar el orden de tickers/columnas en `ReturnsMatrix` devuelve el mismo peso para cada ticker
   - **Monotonicidad de frontera eficiente:** para `risk_level_1 < risk_level_2`, el retorno esperado óptimo satisface `E[R(w_2)] >= E[R(w_1)] - tol`

---

## Blueprint 2: Agregar un Nuevo Caso de Uso

1. **Crear el módulo en `src/portfolio_optimizer/application/<caso_de_uso>.py`.**
   - Importar **únicamente** stdlib y `portfolio_optimizer.domain.*`.
   - Recibir todos los colaboradores por constructor usando Protocols de `domain/ports.py` (ej. `ReturnsParser`, `PortfolioOptimizer`).

2. **Componer sobre `DomainResult` sin `try/except` defensivos.**
   - Encadenar pasos validando `isinstance(res, Err)` y retornando temprano el `Err`.
   - Retornar `DomainResult[T]` (`Ok(...)` solo cuando el resultado satisface todos los invariantes de dominio).
   - No capturar `Exception` alrededor de llamadas a puertos: los fallos de negocio ya son `Err`; un fallo inesperado debe explotar como `500`.

3. **Cablear en `src/portfolio_optimizer/presentation/factory.py`** e inyectarlo en el router correspondiente.

4. **Probar el caso de uso** con tests unitarios en `tests/unit/` solo cuando aporte validación de lógica propia; priorizar tests E2E reales en `tests/e2e/` cuando el flujo sea una orquestación directa.

---

## Blueprint 3: Agregar un Nuevo Endpoint HTTP

1. **Definir contratos HTTP en `src/portfolio_optimizer/presentation/<recurso>.py`.**
   - Crear schemas Pydantic v2 para request/response con `Field(...)`, descripciones concisas y ejemplos reales (`examples` / `json_schema_extra`) para que Scalar (`/docs`) documente el endpoint sin ambigüedad.
   - Mantener los contratos no negociables exactos (en particular `POST /optimize-portfolio` -> `{"optimal_portfolio": {...}}`).

2. **Implementar el handler en exactamente 3 pasos: Preparar -> Ejecutar -> Mapear.**
   - **Preparar:** leer request/form/file y construir los argumentos o value objects de entrada (validación de borde).
   - **Ejecutar:** llamar al caso de uso inyectado desde `factory.py`.
   - **Mapear:** si `Ok(data)` -> devolver DTO de respuesta; si `Err(err)` -> delegar en `map_domain_error(err)` de `src/portfolio_optimizer/presentation/error_mapper.py` (retorna `(status_code, payload)` para `JSONResponse`). Prohibido mapear `DomainError` a `HTTPException` inline en la ruta.

3. **Exponer una función `create_<recurso>_router(...)`** y registrar el router y su wiring en `create_app()` dentro de `src/portfolio_optimizer/presentation/factory.py`.

4. **Agregar tests E2E en `tests/e2e/`** contra `create_app()` real:
   - Happy path (incluyendo `data/sample_returns.csv` para endpoints de optimización).
   - Errores esperados (`422` ante entrada inválida o infactible) verificando payload y status.
   - Compatibilidad de `Content-Type` / bordes HTTP documentados en `docs/requirements.md`.

---

## Blueprint 4: Agregar un Nuevo Error de Dominio

1. **Definir el error en `src/portfolio_optimizer/domain/errors.py`.**
   - Dataclass `@dataclass(frozen=True)` heredando de `DomainError` (con `code: str` machine-readable y `details: Mapping[str, object]`).
   - Solo datos de dominio relevantes al fallo (valores, límites, motivo técnico); cero códigos HTTP y cero frases de UI.

2. **Agregar rama explícita en `map_domain_error()` (`src/portfolio_optimizer/presentation/error_mapper.py`).**
   - Mapear el nuevo subtipo en el `match error:` al status HTTP correspondiente (ej. `422`) devolviendo `{"error": {"code": error.code, "details": dict(error.details)}}`.

3. **Agregar test de mapeo** (unitario sobre `error_mapper.py` o E2E) verificando status code y cuerpo JSON exacto.

---

## Checklist Final de Verificación

Antes de dar por terminada cualquier tarea, ejecutar y confirmar salida limpia:

```bash
./scripts/ci/run-linter.sh        # 0 errores en ruff (incl. TID252) y basedpyright
./scripts/ci/run-tests.sh         # structure + unit + e2e en verde, coverage >= 95%
./scripts/ci/smoke-test.sh        # requerido si cambiaron Dockerfile, deps o presentation/
```

Comprobar además:
- Ningún import prohibido entre capas ni imports relativos.
- Ningún adaptador instanciado fuera de `presentation/factory.py`.
- `README.md` y `AGENTS.md` actualizados si cambió un contrato público, comando o estado de fase.
