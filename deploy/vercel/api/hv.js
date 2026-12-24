// api/hv.js - the JSON proxy: /api/hv/<route> (rewritten to /api/hv?p=<route>) -> HV_TUNNEL_URL/api/<route>
// with the secret X-HV-Token header. The browser never sees the tunnel address or the token.
//   - checks the session cookie itself (not only the middleware)
//   - GET only, and only the routes in lib/allow.js (anything else: 403, the home server is never called)
//   - the answer must be application/json, < 2 MB and parse as JSON, else 502 - so no picture can pass
//   - errors only ever say "home server offline" (never the tunnel address or the token)
import { ALLOWED_PATHS } from '../lib/allow.js';
import { configured, sessionOk, json } from '../lib/session.js';

const TIMEOUT_MS = 8000;
const MAX_BYTES = 2 * 1024 * 1024;
const MIN_TOKEN = 32;
const offline = (status = 502) => json({ error: 'home server offline' }, status);

// "/api/hv/events/recent" or "/api/hv?p=events/recent" -> "/api/events/recent" (or null)
export function upstreamPath(requestUrl) {
  const u = new URL(requestUrl);
  const rest = u.pathname.startsWith('/api/hv/') ? u.pathname.slice('/api/hv/'.length) : (u.searchParams.get('p') || '');
  if (!/^[a-z]+(\/[a-z]+)?$/.test(rest)) return null;
  const path = '/api/' + rest;
  return ALLOWED_PATHS.includes(path) ? path : null;
}

function tunnelBase(raw) {
  try {
    const u = new URL((raw || '').trim());
    if (u.protocol !== 'https:' || u.username || u.password || (u.pathname !== '/' && u.pathname !== '') || u.search) return null;
    return u.origin;
  } catch { return null; }
}

async function readLimited(body) {
  const reader = body.getReader();
  const parts = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.byteLength;
    if (size >= MAX_BYTES) { await reader.cancel().catch(() => {}); return null; }
    parts.push(value);
  }
  const all = new Uint8Array(size);
  let at = 0;
  for (const p of parts) { all.set(p, at); at += p.byteLength; }
  return new TextDecoder().decode(all);
}

export async function GET(request) {
  const env = process.env;
  if (!configured(env)) return json({ error: 'not configured' }, 503);
  if (!(await sessionOk(request.headers.get('cookie'), env.HV_SESSION_SECRET))) return json({ error: 'unauthorized' }, 401);
  const path = upstreamPath(request.url);
  if (!path) return json({ error: 'not available remotely' }, 403);
  const base = tunnelBase(env.HV_TUNNEL_URL), token = env.HV_REMOTE_TOKEN || '';
  if (!base || token.length < MIN_TOKEN) return offline(503);

  let r;
  try {
    r = await fetch(base + path, {
      method: 'GET', redirect: 'manual', cache: 'no-store', signal: AbortSignal.timeout(TIMEOUT_MS),
      headers: { 'X-HV-Token': token, Accept: 'application/json' },
    });
  } catch (e) {
    return offline(e?.name === 'TimeoutError' || e?.name === 'AbortError' ? 504 : 502);
  }
  const type = (r.headers.get('content-type') || '').split(';')[0].trim().toLowerCase();
  const len = Number(r.headers.get('content-length') || 0);
  if (type !== 'application/json' || len >= MAX_BYTES || !r.body) {
    r.body?.cancel().catch(() => {});
    // Cloudflare's own error pages (tunnel down) are HTML: that's "offline", not a blocked picture
    return r.ok && r.body ? json({ error: 'blocked non-JSON' }, 502) : offline();
  }
  if (r.status === 401) { r.body.cancel().catch(() => {}); return offline(); }    // token mismatch: say nothing more
  let data;
  try {
    const text = await readLimited(r.body);
    if (text === null) return json({ error: 'blocked non-JSON' }, 502);
    data = JSON.parse(text);
    if (typeof data !== 'object' || data === null) throw new Error('not an object');
  } catch {
    return json({ error: 'blocked non-JSON' }, 502);
  }
  return json(data, r.ok ? 200 : [403, 404, 405].includes(r.status) ? r.status : 502);
}

const notAllowed = () => json({ error: 'method not allowed' }, 405, { Allow: 'GET' });
export { notAllowed as POST, notAllowed as PUT, notAllowed as DELETE, notAllowed as PATCH };
