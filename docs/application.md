# Application design

## Service shape

The initial app is a static HTML dashboard backed by FastAPI. It deliberately
serves only precomputed, schema-validated forecast artifacts; model serving,
satellite downloads, alert dispatch, and authentication are out of scope until
data and operational partners are established.

### REST endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | Process liveness only; does not claim forecasts are ready. |
| `GET /v1/forecast` | Complete artifact metadata and 1/3/7-day forecast collection. |
| `GET /v1/forecast/{horizon_days}?min_probability=0.7` | Horizon-specific risk cells. Supported horizons: 1, 3, 7. |
| `GET /v1/alerts?threshold=0.7` | Threshold exceedances, labeled as model outputs and not official warnings. |

Errors are explicit: no configured/missing/invalid artifact yields HTTP 503;
unsupported configured horizon yields HTTP 404. The validated contract includes
issue time, model version, source-manifest version, probability, interval,
exposure fields, and uncertainty status. In a mature service, add OAuth/OIDC,
rate limits, request audit, observability, versioned artifacts, cache policy,
retention, and user/agency-specific authorization.

### Artifact

Set `AFRIFLOOD_FORECAST_PATH` to JSON matching
`afriflood.api.schemas.ForecastArtifact`. Every risk cell requires a probability
and interval whose bounds contain that probability. No default forecast exists.
Intervals must only be labeled `validated` after held-out coverage and
calibration checks; otherwise use `experimental` or `unavailable`.

## Dashboard wireframe

```text
+------------------------------------------------------------------+
| AFRIFLOOD · Cameroon case study       NOT AN OFFICIAL WARNING     |
| Issued at | source/model version | data availability / status     |
+------------------------------------------------------------------+
| [1 day] [3 days] [7 days]    [Region selector] [Load outlook]     |
+--------------------------------+---------------------------------+
| Risk map (risk + uncertainty)  | Risk summary / confidence        |
| legend, scale, valid date      | exposure estimates + provenance  |
| layer toggles: rivers, roads,  | historical event context          |
| settlements, observed water    | caveats, missing input indicators |
+--------------------------------+---------------------------------+
| Threshold exceedances (not official alerts) | Download GeoJSON/CSV |
+------------------------------------------------------------------+
| Limitations · source licenses · report issue · local authority link |
+------------------------------------------------------------------+
```

The starter dashboard has a minimal card view, not a geographic map; a map is
blocked on a licensed, versioned spatial artifact and a selected mapping stack.
Do not show unsupported exposure precision or a green “safe” state when inputs
are absent.

## Deployment

Local Docker:

```bash
docker compose up --build
```

Mount a validated forecast artifact into `data/serving/forecast.json` before
using forecast endpoints. The API container runs non-root and read-only. For
production, deploy behind TLS and identity-aware access control, store artifacts
in access-controlled object storage, monitor freshness and input completeness,
and define rollback and incident procedures. SMS/WhatsApp delivery is not
implemented; require consent, approved providers, delivery logging, opt-out,
local-language templates, rate limiting, false-alarm review, and authorization
from the relevant agency before adding it.


## AfriFlood Explorer (v0.3, December 2026)

The dashboard is now a map app over per-basin endpoints (`/v1/basins/...`).
Run it with `afriflood serve`, or `afriflood demo` for the synthetic basin. Each
basin is unpacked once into a memory-mapped cache (`data/serving/cache/`). A
per-basin AfriFlood-Net ensemble (`models/<basin>/`, trained with
`afriflood train`) gives hindcast probability grids, and the app shows them next
to what Sentinel-1 and Sentinel-2 actually observed.

Uncertainty is the ensemble min–max, labelled `experimental`. The `ForecastArtifact`
endpoints above still work: `afriflood forecast --out` writes a validated artifact.

Still out of scope:
- operational issue-time rainfall forecasts (GFS is phase 2);
- authentication;
- alert dispatch.
