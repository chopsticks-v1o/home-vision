# Vercel remote view (v16) - source files

Built into a deploy folder by `python3 tools/build_vercel_remote.py <folder>` (adds the page under `public/`
and writes `vercel.json`). No framework, no build step on Vercel, no npm packages.

- `middleware.js` - password gate for everything except `/login`, `/api/login`, `/favicon.ico`
  (no cookie: pages -> 302 `/login`, `/api/...` -> 401).
- `api/login.js` - GET: the login page (`/login` is rewritten here). POST `{password}` -> `hv_session` cookie.
- `api/logout.js` - GET: clears the cookie.
- `api/hv.js` - `/api/hv/<route>` -> `HV_TUNNEL_URL/api/<route>` with `X-HV-Token`. Allowlisted GET routes only
  (`lib/allow.js`, same list as `REMOTE_PATHS` in server.py), JSON < 2 MB only.
- `lib/session.js` - the signed cookie (HMAC-SHA256, 30 days).

Environment variables (Production): `HV_PASSWORD`, `HV_SESSION_SECRET` (>= 32 chars), `HV_REMOTE_TOKEN`
(same as the laptop's `.env`, >= 32 chars), `HV_TUNNEL_URL` (set by `tools/update_tunnel.sh`).
Missing password / session secret -> everything answers 503.

Test: `node tools/test_vercel_remote.mjs`.
