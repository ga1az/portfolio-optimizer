# Arquitectura de Producción — Servicio de Optimización de Portafolios

Propuesta evolutiva para operar y escalar `POST /optimize-portfolio` en producción: partir simple sin sobre-ingeniería y separar componentes recién cuando el volumen lo justifica.

![Arquitectura evolutiva del servicio](assets/architecture.png)

*(Fuente editable: [`docs/assets/architecture.excalidraw`](assets/architecture.excalidraw))*

---

## 1. Evolución Natural por Etapas

### Etapa 1 — Arranque simple (bajo volumen)
Con tráfico inicial o corridas por fondo/mandato (el LP `12×501` corre en `~5.5–6.1 ms`, p50 `5.51 ms` / p95 `6.07 ms`), **no hace falta meter colas ni Kubernetes**:
- **Frontend** → **Balanceador HTTPS** (única entrada pública) → **Backend API en Docker** (Cloud Run o ECS Fargate, `min-instances >= 1` en horario de mercado) con el optimizador fuera del *event loop*.
- **PostgreSQL administrado en red privada** (Cloud SQL o RDS, sin IP pública) para guardar retornos históricos y el historial de cada corrida.

### Etapa 2 — Escalamiento natural (alto volumen y separación por acceso)
Cuando crecen los usuarios, los universos de activos o las corridas batch/simulaciones:
- **Accesos separados por tipo de usuario:**
  - **Frontend Clientes (CDN) → API Gateway Clientes:** única puerta pública a internet; centraliza HTTPS, *rate limiting* y la validación de sesión (login), pasando un token firmado de vida corta hacia adentro.
  - **Frontend Admin (Inversiones) → Acceso Interno:** entra por una puerta separada con login corporativo + doble factor (2FA), sin exponer rutas `/admin` en el mismo gateway público de clientes.
- **Red privada / VPC (sin acceso directo desde internet):**
  - **Backend / APIs internas:** atienden lo síncrono y **validan los permisos por fondo o mandato dentro de cada servicio** (aunque el tráfico venga del gateway o de la red privada, ningún servicio confía a ciegas en la red).
  - **Cola de mensajes + Workers / Jobs serverless:** se agregan recién con alto volumen o cálculos pesados (rebalanceos multi-fondo, universos grandes, simulaciones) para no bloquear la API: el endpoint asíncrono responde `202 Accepted` con un `job_id` y el cliente consulta el estado y resultado al terminar el *worker* (**Cloud Run Jobs / ECS Fargate Workers**). La API solo publica en la cola y los *workers* solo consumen. Cada *job* lleva una `idempotency_key` (`mandato + snapshot_id + versión de modelo`) para tolerar entregas *at-least-once* sin duplicar resultados.
  - **PostgreSQL privado (sin internet):** series *total return* ajustadas por dividendos/cupones (en `data/sample_returns.csv`, `BIL` rinde `-0.01%` anual porque solo trae retornos de precio) e historial de auditoría **inmutable (*append-only*, sin `UPDATE`/`DELETE`)** (`snapshot_id`, versión del modelo, parámetros, pesos o `min_achievable_risk`).

---

## 2. Herramientas, Cloud y Justificación

| Componente | Etapa 1 (Simple) | Etapa 2 (Escala) | Justificación |
|---|---|---|---|
| **Contenedor y Deploy** | Docker (`non-root`) en Cloud Run / ECS Fargate (`min-instances >= 1`) | Cloud Run Jobs / ECS Fargate Workers | Un solo `Dockerfile` multi-stage; escala *workers* sin operar Kubernetes antes de tiempo. |
| **Borde y Acceso** | Balanceador HTTPS (única entrada) | API Gateway clientes + puerta interna separada para Inversiones | Reduce la superficie pública y separa clientes retail del panel crítico de Inversiones. |
| **Asíncrono (alto volumen)** | No requerido | SQS / Cloud Pub-Sub (+ DLQ) + *Workers* idempotentes | Desacopla cálculos pesados y absorbe picos sin timeouts HTTP ni corridas duplicadas. |
| **Base de Datos y Secretos** | Cloud SQL / RDS privado + Secret Manager | PostgreSQL HA particionado por fecha + Object Storage (retención WORM) | Red 100% privada, sin contraseñas fijas en código y respaldo inmutable auditable. |
| **Infraestructura (IaC)** | Terraform / OpenTofu (o Pulumi en Python) con estado remoto bloqueado (`dev`/`prod`) | Módulos reutilizables + `plan` en PR, *policy-as-code* y detección de *drift* | Elimina cambios manuales (*ClickOps*) y audita red, IAM y secretos en cada PR. |
| **CI/CD** | GitHub Actions (`ruff`, `basedpyright`, `pytest >= 95%`, build Docker) | + escaneo de vulnerabilidades y despliegue gradual (*canary*) | Garantiza calidad, fronteras hexagonales e invariantes matemáticos en cada cambio. |
| **Monitoreo** | `/health` + logs estructurados JSON (`stdout`) + métricas básicas | OpenTelemetry → Grafana (logs, métricas y trazas) | Visibilidad punta a punta (`Gateway → API → Solver → DB`) y alertas por latencia, `5xx` o mandatos infactibles (`422`). |

### Controles clave de negocio, seguridad y evolución
- **Por fondo/mandato y doble aprobación hacia ejecución:** se optimiza por perfil de riesgo (*Conservador*, *Moderado*, *Arriesgado*); ante `422 risk_level_infeasible`, **nunca se relaja el límite en silencio** — se frena el envío y se alerta a Inversiones con `min_achievable_risk`. Publicar pesos al sistema de órdenes (OMS) requiere aprobación de una segunda persona y queda registrado en un historial inmutable (*append-only*).
- **Mínimo privilegio y pragmatismo:** cada servicio tiene sus propios permisos mínimos, el backend no tiene salida libre a internet (solo hacia proveedores de precios autorizados) y se omite Redis delante del LP síncrono (hashear `10 MiB` + red a Redis cuesta tanto o más que los `~6 ms` del solver).
- **¿Cuándo entraría una eventual Etapa 3 con Kubernetes (GKE Autopilot / EKS)?** Solo si la organización ya opera múltiples servicios/equipos sobre una plataforma K8s compartida o requiere nodos especializados (p. ej. simulaciones Monte Carlo masivas / GPU); no por necesidad aislada de este optimizador.
