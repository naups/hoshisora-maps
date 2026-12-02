# SafeLine WAF Setup Guide for Hoshisora Maps

This guide pairs SafeLine WAF (Zona 1) with Caddy's Zero-502 fallback so map traffic is protected without breaking live player streams or rapid map panning.

Generate a site-specific checklist at any time with:

```bash
hoshisora-maps proxy-config --target safeline --domain map.gapin.my.id --port 8125 --waf-port 19008
```

## 1. Register Application in SafeLine

- **Domain:** `map.gapin.my.id`
- **Listen Port:** `19008` (HTTP; TLS terminates at Caddy with `import cf_origin_tls`)
- **Upstream Server:** `http://127.0.0.1:8125`
- **Healthcheck Endpoint:** `GET /healthz` (or `GET /map/healthz` when `base_path = "/map"`)

## 2. Required SafeLine Rules

1. **WebSocket Pass-Through (`/api/v1/live/ws`)**
   - Enable WebSocket support on the application so `Upgrade: websocket` and `Connection: upgrade` headers pass to `127.0.0.1:8125`.
   - If a proxy still blocks upgrades, the frontend automatically falls back to SSE (`/api/v1/live/sse`) within `2500 ms`.

2. **Disable Response Buffering on SSE (`/api/v1/live/sse`)**
   - Disable proxy/response buffering for `/api/v1/live/sse` so `1 Hz` player snapshots flush immediately (`X-Accel-Buffering: no`).

3. **Rate-Limit Whitelist for Map Tiles (`/api/v1/tiles/*`, `/api/v1/chunk3d/*`)**
   - Panning/zooming a Slippy Map fires dozens of concurrent `GET /api/v1/tiles/...webp` requests per second.
   - Add an allow/relax rule in SafeLine CC/Rate-Limit protection for `GET` requests matching `/api/v1/tiles/*` and `/api/v1/chunk3d/*` to avoid false-positive `429`/`403` blocks while browsing.

4. **Preserve Client IP Headers**
   - Keep `Host`, `X-Real-IP`, `CF-Connecting-IP`, `X-Forwarded-For`, and `X-Forwarded-Proto` forwarded from Caddy (`import waf_proxy_settings`).

## 3. Caddy Zona 1 Zero-502 Fallback

Add the following block to `/etc/caddy/Caddyfile` (see `deploy/caddy/Caddyfile.safeline.example`):

```caddyfile
map.gapin.my.id {
	import cf_origin_tls
	reverse_proxy 127.0.0.1:19008 127.0.0.1:8125 {
		import waf_proxy_settings
		health_uri /healthz
		health_interval 10s
		health_timeout 2s
	}
}
```

If SafeLine restarts or becomes unhealthy, Caddy's `lb_policy first` + `unhealthy_status 502 503 504` routes requests directly to `127.0.0.1:8125` without serving HTTP `502`.

## 4. Verification

```bash
curl -fsS http://127.0.0.1:8125/healthz
```
