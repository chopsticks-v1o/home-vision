// api/login.js - GET: the login page (also at /login). POST {password} (form or JSON): right password ->
// hv_session cookie + 303 to /, wrong -> wait ~1 s + 303 to /login?e=1 (no cookie).
import { createHash, timingSafeEqual } from 'node:crypto';
import { configured, newSession, sessionCookie, json } from '../lib/session.js';

const WRONG_WAIT_MS = 1000;
const MAX_BODY = 4096;

const sha = (text) => createHash('sha256').update(String(text), 'utf8').digest();
export function samePassword(given, real) {
  return timingSafeEqual(sha(given), sha(real));        // same length always, compare in constant time
}

function page(error) {
  return `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow"><title>FSD 15 · Home</title><link rel="icon" href="data:,">
<style>
  html, body { margin: 0; height: 100%; background: #04060a; color: #d8e4f0; font: 14px system-ui, sans-serif; }
  body { display: flex; align-items: center; justify-content: center; }
  form { background: rgba(10, 16, 24, .88); border: 1px solid #1d2a38; border-radius: 10px; padding: 28px 30px; width: 260px; }
  h1 { margin: 0 0 4px; font-size: 20px; letter-spacing: 2px; } h1 b { color: #35e6ff; } .dim { color: #7d8ea0; font-size: 12px; }
  input, button { box-sizing: border-box; width: 100%; margin-top: 14px; padding: 10px; border-radius: 6px; font: inherit; }
  input { background: #0b121b; border: 1px solid #2a3b4e; color: #e6f2ff; }
  button { background: #123a66; border: 1px solid #35e6ff; color: #e6f2ff; cursor: pointer; letter-spacing: 1px; }
  .err { color: #ff7a6b; margin-top: 12px; font-size: 12px; }
</style></head>
<body><form method="post" action="/api/login">
  <h1>FSD <b>15</b> <span class="dim">· HOME</span></h1>
  <div class="dim">Remote view (no pictures)</div>
  <input type="password" name="password" placeholder="password" autocomplete="current-password" autofocus required>
  <button type="submit">ENTER</button>
  ${error ? '<div class="err">Wrong password.</div>' : ''}
</form></body></html>`;
}

const htmlHeaders = { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store', 'X-Robots-Tag': 'noindex' };

export async function GET(request) {
  if (!configured()) return new Response('not configured', { status: 503, headers: { 'Content-Type': 'text/plain', 'Cache-Control': 'no-store' } });
  const e = new URL(request.url).searchParams.get('e') === '1';
  return new Response(page(e), { status: 200, headers: htmlHeaders });
}

async function readPassword(request) {
  const n = Number(request.headers.get('content-length') || 0);
  if (n > MAX_BODY) return null;
  const text = await request.text();
  if (text.length > MAX_BODY) return null;
  const type = (request.headers.get('content-type') || '').split(';')[0].trim().toLowerCase();
  if (type === 'application/json') {
    try { const b = JSON.parse(text); return typeof b?.password === 'string' ? b.password : null; } catch { return null; }
  }
  if (type === 'application/x-www-form-urlencoded') return new URLSearchParams(text).get('password');
  return null;
}

const redirect = (to, cookie) => new Response(null, {
  status: 303, headers: { Location: to, 'Cache-Control': 'no-store', ...(cookie ? { 'Set-Cookie': cookie } : {}) },
});

// The origin(s) this site is really served from. On Vercel request.url carries an internal host, so the
// public one comes from x-forwarded-host / host (https unless x-forwarded-proto says http).
const first = (v) => (v || '').split(',')[0].trim().toLowerCase();
export function siteOrigins(request) {
  const out = [new URL(request.url).origin];
  const host = first(request.headers.get('x-forwarded-host')) || first(request.headers.get('host'));
  const proto = first(request.headers.get('x-forwarded-proto')) === 'http' ? 'http' : 'https';
  if (host) {
    try { out.push(new URL(`${proto}://${host}`).origin); } catch { /* bad host header: ignore */ }
  }
  return out;
}

// Browsers that send Sec-Fetch-Site are trusted on it: same-origin / none (typed in, bookmark) pass even with
// Origin 'null' (a no-referrer page makes Chrome send that); same-site / cross-site never do. A real Origin
// must still be this site. Without Sec-Fetch-Site: no Origin (curl, old browsers) is fine, 'null' is not.
export function originOk(request) {
  const origin = request.headers.get('origin');
  const fetchSite = request.headers.get('sec-fetch-site');
  if (fetchSite !== null) {
    if (fetchSite !== 'same-origin' && fetchSite !== 'none') return false;
    return origin === null || origin === 'null' || siteOrigins(request).includes(origin.toLowerCase());
  }
  if (origin === null) return true;
  return origin !== 'null' && siteOrigins(request).includes(origin.toLowerCase());
}

export async function POST(request) {
  const env = process.env;
  if (!configured(env)) return json({ error: 'not configured' }, 503);
  if (!originOk(request)) return json({ error: 'forbidden' }, 403);   // another site posting here
  const password = await readPassword(request);
  if (password && samePassword(password, env.HV_PASSWORD)) {
    return redirect('/', sessionCookie(await newSession(env.HV_SESSION_SECRET)));
  }
  await new Promise((r) => setTimeout(r, WRONG_WAIT_MS));       // slows down guessing
  return redirect('/login?e=1');
}
