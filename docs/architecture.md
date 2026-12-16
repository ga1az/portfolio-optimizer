# Arquitectura de Producción — Servicio de Optimización de Portafolios

Propuesta evolutiva para operar y escalar `POST /optimize-portfolio` en producción: partir simple sin sobre-ingeniería y separar componentes recién cuando el volumen lo justifica.

![Arquitectura evolutiva del servicio](assets/architecture.png)

*(Fuente editable: [`docs/assets/architecture.excalidraw`](assets/architecture.excalidraw))*

---

## 1. Evolución Natural por Etapas

### Etapa 1 — Arranque simple (bajo volumen)
Con tráfico inicial o corridas por fondo/mandato (el LP `12×501` corre en `~6.4 ms`), **no hace falta meter colas ni Kubernetes**:
- **Frontend** → **Balanceador HTTPS** (única entrada pública) → **Backend API en Docker** (Cloud Run o ECS Fargate) con el optimizador fuera del *event loop*.
- **PostgreSQL administrado en red privada** (Cloud SQL o RDS, sin IP pública) para guardar retornos históricos y el historial de cada corrida.

### Etapa 2 — Escalamiento natural (alto volumen y separación por acceso)
Cuando crecen los usuarios, los universos de activos o las corridas batch/simulaciones:
- **Accesos separados por tipo de usuario:**
  - **Frontend Clientes (CDN) → API Gateway Clientes:** única puerta pública a internet; centraliza HTTPS, *rate limiting* y la validación de sesión (login), pasando un token firmado de vida corta hacia adentro.
  - **Frontend Admin (Inversiones) → Acceso Interno:** entra por una puerta separada con login corporativo + doble factor (2FA), sin exponer rutas `/admin` en el mismo gateway público de clientes.
- **Red privada / VPC (sin acceso directo desde internet):**
  - **Backend / APIs internas:** atienden lo síncrono y **validan los permisos por fondo o mandato dentro de cada servicio** (aunque el tráfico venga del gateway o de la red privada, ningún servicio confía a ciegas en la red).
  - **Cola de mensajes + Workers / Consumidores:** se agregan recién con alto volumen o cálculos pesados (rebalanceos multi-fondo, universos grandes, simulaciones) para no bloquear la API: el endpoint asíncrono responde `202 Accepted` con un `job_id` y el cliente consulta el estado y resultado al terminar el *worker*. La API solo publica en la cola y los *workers* solo consumen.
  - **PostgreSQL privado (sin internet):** series *total return* ajustadas por dividendos/cupones (en `data/sample_returns.csv`, `BIL` rinde `-0.01%` anual porque solo trae retornos de precio) e historial de auditoría de **solo escritura** (`snapshot_id`, versión del modelo, parámetros, pesos o `min_achievable_risk`).

---

## 2. Herramientas, Cloud y Justificación

| Componente | Etapa 1 (Simple) | Etapa 2 (Escala) | Justificación |
|---|---|---|---|
| **Contenedor y Deploy** | Docker (`non-root`) en Cloud Run / ECS Fargate | GKE Autopilot / Amazon EKS | Un solo `Dockerfile` multi-stage; Kubernetes entra solo cuando hay varios servicios y autoescalado fino de *workers*. |
| **Borde y Acceso** | Balanceador HTTPS (única entrada) | API Gateway clientes + puerta interna separada para Inversiones | Reduce la superficie pública y separa clientes retail del panel crítico de Inversiones. |
| **Asíncrono (alto volumen)** | No requerido | SQS / Cloud Pub-Sub (+ DLQ) + *Workers* | Desacopla cálculos pesados y absorbe picos sin timeouts HTTP. |
| **Base de Datos y Secretos** | Cloud SQL / RDS privado + Secret Manager | PostgreSQL HA particionado por fecha + Object Storage | Red 100% privada, sin contraseñas fijas en código y respaldo auditable. |
| **CI/CD** | GitHub Actions (`ruff`, `basedpyright`, `pytest >= 95%`, build Docker) | + escaneo de vulnerabilidades y despliegue gradual (*canary*) | Garantiza calidad, fronteras hexagonales e invariantes matemáticos en cada cambio. |
| **Monitoreo** | `/health` + logs JSON + métricas básicas | OpenTelemetry → Grafana (logs, métricas y trazas) | Visibilidad punta a punta (`Gateway → API → Solver → DB`) y alertas por latencia, `5xx` o mandatos infactibles (`422`). |

### Controles clave de negocio y seguridad
- **Por fondo/mandato y doble aprobación hacia ejecución:** se optimiza por perfil de riesgo (*Conservador*, *Moderado*, *Arriesgado*); ante `422 risk_level_infeasible`, **nunca se relaja el límite en silencio** — se frena el envío y se alerta a Inversiones con `min_achievable_risk`. Publicar pesos al sistema de órdenes (OMS) requiere aprobación de una segunda persona y queda registrado en un historial que nadie puede editar ni borrar.
- **Mínimo privilegio y pragmatismo:** cada servicio tiene sus propios permisos mínimos, el backend no tiene salida libre a internet (solo hacia proveedores de precios autorizados) y se omite Redis delante del LP síncrono (hashear `10 MiB` + red a Redis cuesta tanto o más que los `~6.4 ms` del solver).
