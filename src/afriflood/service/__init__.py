"""AfriFlood as a service: basin data store, forecast models, and web app wiring.

The web app (``afriflood serve``) is a FastAPI backend plus a static map front
end. Everything here is a research hindcast tool: forecasts are replayed on
historical issue dates, compared against what Sentinel-1 (radar) and
Sentinel-2 (optical) actually observed. It is not an operational warning system.
"""

from afriflood.service.store import BasinStore, Settings

__all__ = ["BasinStore", "Settings"]
