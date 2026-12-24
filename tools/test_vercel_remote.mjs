// test_vercel_remote.mjs - v16 remote page on Vercel: password gate, login, proxy. No network, no npm deps.
//
//   node tools/test_vercel_remote.mjs
//
// Loads deploy/vercel/middleware.js, api/login.js, api/logout.js and api/hv.js with a fake fetch and fake env:
//   - secrets missing -> 503 everywhere (fail closed)
//   - no cookie -> pages 302 /login, /api/... 401; bad / tampered / expired / other-secret cookies don't work
//   - wrong password -> no cookie (and ~1 s wait); right password -> HttpOnly Secure SameSite=Strict cookie that works
//   - proxy: no cookie -> 401; routes off the allowlist -> 403 and fetch is never called; adds X-HV-Token; GET only
//   - proxy: upstream image/jpeg, HTML, JPEG bytes labelled JSON, > 2 MB -> 502 "blocked non-JSON"
//   - proxy: down / timeout / token refused -> 502 / 504 "home server offline"; upstream headers never forwarded
//   - no answer ever contains the tunnel address or the token
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const here = path.dirname(fileURLToPath(import.meta.url));
const V = path.join(here, '..', 'deploy', 'vercel');
const load = (p) => import(path.join(V, p));

const TUNNEL = 'https://quiet-fox-test-tunnel.trycloudflare.com';
const TOKEN = 'a1'.repeat(32);
const PASSWORD = 'correct horse battery staple';
const SECRET = 'session-secret-'.repeat(4);
const SITE = 'https://home-vision.example.vercel.app';

let failures = 0;
function check(what, ok) {
  console.log((ok ? 'ok   ' : 'FAIL ') + what);
  if (!ok) failures++;
}

// every answer is kept so we can look for leaks at the end
const answers = [];
async function keep(resPromise) {
  const r = await resPromise;
  const body = r.body ? await r.clone().text() : '';
  answers.push({ status: r.status, headers: [...r.headers.entries()].map(([k, v]) => `${k}: ${v}`).join('\n'), body });
  r.text_ = body;
  return r;
}

// ---- fake fetch -------------------------------------------------------------------
const calls = [];
let upstream = () => new Response('{}', { headers: { 'Content-Type': 'application/json' } });
globalThis.fetch = async (url, opts = {}) => {
  calls.push({ url: String(url), opts });
  return upstream(String(url), opts);
};

function setEnv(on) {
  for (const k of ['HV_PASSWORD', 'HV_SESSION_SECRET', 'HV_TUNNEL_URL', 'HV_REMOTE_TOKEN']) delete process.env[k];
  if (on) Object.assign(process.env, { HV_PASSWORD: PASSWORD, HV_SESSION_SECRET: SECRET, HV_TUNNEL_URL: TUNNEL, HV_REMOTE_TOKEN: TOKEN });
}

const req = (p, init = {}) => new Request(SITE + p, init);
const withCookie = (p, cookie, init = {}) => req(p, { ...init, headers: { ...(init.headers || {}), cookie } });

const mw = (await load('middleware.js')).default;
const { config } = await load('middleware.js');
const login = await load('api/login.js');
const logout = await load('api/logout.js');
const hv = await load('api/hv.js');
const S = await load('lib/session.js');

// ---- matcher ------------------------------------------------------------------------
const matcher = new RegExp('^' + config.matcher[0] + '$');
check('matcher: pages + proxy go through the gate', ['/', '/index.html', '/js/main.js', '/api/hv/reality', '/api/logout', '/house.json'].every((p) => matcher.test(p)));
check('matcher: /login, /api/login, /favicon.ico skip it', ['/login', '/api/login', '/favicon.ico'].every((p) => !matcher.test(p)));

// ---- not configured ---------------------------------------------------------------
setEnv(false);
check('no secrets: page -> 503', (await keep(mw(req('/')))).status === 503);
check('no secrets: api -> 503', (await keep(mw(req('/api/hv/status')))).status === 503);
check('no secrets: login page -> 503', (await keep(login.GET(req('/login')))).status === 503);
check('no secrets: proxy -> 503, fetch not called', (await keep(hv.GET(req('/api/hv/status')))).status === 503 && calls.length === 0);
Object.assign(process.env, { HV_PASSWORD: PASSWORD, HV_SESSION_SECRET: 'short' });
check('session secret too short -> still 503', (await keep(mw(req('/')))).status === 503);

// ---- the gate ---------------------------------------------------------------------
setEnv(true);
let r = await keep(mw(req('/')));
check('no cookie: page -> 302 /login', r.status === 302 && r.headers.get('location') === '/login');
r = await keep(mw(req('/js/main.js')));
check('no cookie: a script -> 302 /login', r.status === 302);
r = await keep(mw(req('/api/hv/reality')));
check('no cookie: /api/hv/reality -> 401 JSON', r.status === 401 && JSON.parse(r.text_).error === 'unauthorized');
r = await keep(login.GET(req('/login?e=1')));
check('login page: 200 HTML with a password field + error line', r.status === 200 && r.text_.includes('type="password"') && r.text_.includes('Wrong password'));

// ---- login ------------------------------------------------------------------------
const form = (pw) => ({ method: 'POST', headers: { 'Content-Type': 'application/x-www-form-urlencoded', Origin: SITE }, body: new URLSearchParams({ password: pw }).toString() });
let t0 = Date.now();
r = await keep(login.POST(req('/api/login', form('wrong password'))));
check('bad password -> 303 /login?e=1, no cookie', r.status === 303 && r.headers.get('location') === '/login?e=1' && !r.headers.get('set-cookie'));
check('bad password -> waited ~1 s', Date.now() - t0 >= 900);
r = await keep(login.POST(req('/api/login', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ password: '' }) })));
check('empty password -> no cookie', !r.headers.get('set-cookie'));
r = await keep(login.POST(req('/api/login', { ...form(PASSWORD), headers: { ...form(PASSWORD).headers, Origin: 'https://evil.example' } })));
check('login posted from another site -> 403, no cookie', r.status === 403 && !r.headers.get('set-cookie'));
// on Vercel request.url has an internal host; the public one is in x-forwarded-host / host
const INTERNAL = 'https://hv-abc123-internal.vercel.internal';
const behind = (origin, headers = {}) => new Request(INTERNAL + '/api/login', {
  ...form(PASSWORD), headers: { ...form(PASSWORD).headers, Origin: origin, ...headers },
});
const PUBLIC_HOST = new URL(SITE).host;
r = await keep(login.POST(behind(SITE, { 'x-forwarded-host': PUBLIC_HOST, 'x-forwarded-proto': 'https' })));
check('behind proxy: x-forwarded-host = public, Origin = public -> 303 / + cookie', r.status === 303 && r.headers.get('location') === '/' && !!r.headers.get('set-cookie'));
r = await keep(login.POST(behind(SITE, { host: PUBLIC_HOST })));
check('behind proxy: Host = public, Origin = public -> accepted', r.status === 303 && !!r.headers.get('set-cookie'));
r = await keep(login.POST(behind('https://evil.example', { 'x-forwarded-host': PUBLIC_HOST, host: PUBLIC_HOST })));
check('behind proxy: Origin from another site -> 403, no cookie', r.status === 403 && !r.headers.get('set-cookie'));
r = await keep(login.POST(behind('null', { 'x-forwarded-host': PUBLIC_HOST })));
check("behind proxy: Origin 'null' -> 403", r.status === 403);
r = await keep(login.POST(behind('http://' + PUBLIC_HOST, { 'x-forwarded-host': PUBLIC_HOST })));
check('behind proxy: http:// Origin when the site is https -> 403', r.status === 403);
r = await keep(login.POST(req('/api/login', { ...form(PASSWORD), headers: { ...form(PASSWORD).headers, Origin: 'null' } })));
check("Origin 'null' -> 403", r.status === 403 && !r.headers.get('set-cookie'));
// Sec-Fetch-Site (real browsers): Chrome sends Origin 'null' from a no-referrer page
const fetchSite = (origin, site) => req('/api/login', { ...form(PASSWORD), headers: { ...form(PASSWORD).headers, Origin: origin, 'Sec-Fetch-Site': site } });
r = await keep(login.POST(fetchSite('null', 'same-origin')));
check("Origin 'null' + Sec-Fetch-Site same-origin -> 303 / + cookie", r.status === 303 && r.headers.get('location') === '/' && !!r.headers.get('set-cookie'));
r = await keep(login.POST(fetchSite('null', 'none')));
check("Origin 'null' + Sec-Fetch-Site none -> accepted", r.status === 303 && !!r.headers.get('set-cookie'));
r = await keep(login.POST(fetchSite('null', 'cross-site')));
check("Origin 'null' + Sec-Fetch-Site cross-site -> 403, no cookie", r.status === 403 && !r.headers.get('set-cookie'));
r = await keep(login.POST(fetchSite('null', 'same-site')));
check("Origin 'null' + Sec-Fetch-Site same-site -> 403", r.status === 403);
r = await keep(login.POST(fetchSite(SITE, 'cross-site')));
check('right Origin + Sec-Fetch-Site cross-site -> 403', r.status === 403);
r = await keep(login.POST(fetchSite('https://evil.example', 'same-origin')));
check('evil Origin + Sec-Fetch-Site same-origin -> 403 (real Origin must match)', r.status === 403 && !r.headers.get('set-cookie'));
r = await keep(login.POST(fetchSite(SITE, 'same-origin')));
check('right Origin + Sec-Fetch-Site same-origin -> accepted', r.status === 303 && !!r.headers.get('set-cookie'));
r = await keep(login.POST(behind('null', { 'x-forwarded-host': PUBLIC_HOST, 'sec-fetch-site': 'same-origin' })));
check("behind proxy: Origin 'null' + same-origin -> accepted", r.status === 303 && !!r.headers.get('set-cookie'));
r = await keep(login.POST(behind(SITE)));
check('behind proxy, no forwarded/host header matching -> 403', r.status === 403);
r = await keep(login.POST(req('/api/login', form(PASSWORD))));
const setCookie = r.headers.get('set-cookie') || '';
check('good password -> 303 / + cookie', r.status === 303 && r.headers.get('location') === '/' && setCookie.startsWith('hv_session='));
check('cookie: HttpOnly, Secure, SameSite=Strict, Path=/, 30 days',
  ['HttpOnly', 'Secure', 'SameSite=Strict', 'Path=/', 'Max-Age=2592000'].every((x) => setCookie.includes(x)));
const cookie = setCookie.split(';')[0];
r = await keep(login.POST(req('/api/login', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ password: PASSWORD }) })));
check('good password as JSON -> cookie too', (r.headers.get('set-cookie') || '').startsWith('hv_session='));

r = await mw(withCookie('/', cookie));
check('with cookie: page -> go on (x-middleware-next)', r.headers.get('x-middleware-next') === '1');
r = await mw(withCookie('/api/hv/reality', cookie));
check('with cookie: api -> go on', r.headers.get('x-middleware-next') === '1');

const [e, s] = cookie.slice('hv_session='.length).split('.');
const flip = (x) => x.slice(0, -2) + (x.slice(-2) === 'AA' ? 'AB' : 'AA');
const bad = {
  'tampered signature': `hv_session=${e}.${flip(s)}`,
  'longer expiry, old signature': `hv_session=${S.b64url(new TextEncoder().encode('9999999999'))}.${s}`,
  'expired': `hv_session=${await S.newSession(SECRET, Date.now() - 31 * 24 * 3600 * 1000)}`,
  'signed with another secret': `hv_session=${await S.newSession('another-secret-'.repeat(4))}`,
  'garbage': 'hv_session=abc',
  'wrong cookie name': `other=${e}.${s}`,
};
for (const [what, c] of Object.entries(bad)) {
  r = await keep(mw(withCookie('/', c)));
  check(`${what} cookie -> 302 /login`, r.status === 302);
}
r = await keep(logout.GET(withCookie('/api/logout', cookie)));
check('logout -> 303 /login + cookie cleared', r.status === 303 && /hv_session=;.*Max-Age=0/.test(r.headers.get('set-cookie') || ''));

// ---- proxy ------------------------------------------------------------------------
calls.length = 0;
r = await keep(hv.GET(req('/api/hv/reality')));
check('proxy: no cookie -> 401, fetch not called', r.status === 401 && calls.length === 0);
r = await keep(hv.GET(withCookie('/api/hv/reality', bad['tampered signature'])));
check('proxy: bad cookie -> 401, fetch not called', r.status === 401 && calls.length === 0);

for (const p of ['/api/hv/cameras/abc/snapshot', '/api/hv/cameras/abc/snapshot?hq=1', '/api/hv/reality/crop/f1', '/api/hv/faces/crop/c1',
  '/api/hv/reality/cloud/ic01_foyer', '/api/hv/realism', '/api/hv/realism/frame', '/api/hv/realism/furniture/f1', '/api/hv/assets',
  '/api/hv/events/stream', '/api/hv/unifi/cameras', '/api/hv/faces/enroll', '/api/hv', '/api/hv/', '/api/hv?p=../reality',
  '/api/hv?p=reality/crop/f1', '/api/hv?p=%2Fapi%2Freality', '/api/hv/Reality', '/api/hv/..%2Freality']) {
  r = await keep(hv.GET(withCookie(p, cookie)));
  check(`proxy: ${p} -> 403, fetch not called`, r.status === 403 && calls.length === 0);
}
for (const m of ['POST', 'PUT', 'DELETE', 'PATCH']) {
  r = await keep(hv[m](withCookie('/api/hv/gamemode', cookie, { method: m, body: '{"mode":"ON"}' })));
  check(`proxy: ${m} -> 405, fetch not called`, r.status === 405 && calls.length === 0);
}

upstream = () => new Response(JSON.stringify({ people: [{ id: 'p1', x: 1, y: 2 }] }), {
  headers: { 'Content-Type': 'application/json; charset=utf-8', 'Set-Cookie': 'up=1', 'X-Upstream': 'leak', Server: 'cloudflare' } });
r = await keep(hv.GET(withCookie('/api/hv/reality?x=1&token=zz', cookie)));
const call = calls.at(-1);
check('proxy: allowlisted -> 200 JSON body', r.status === 200 && JSON.parse(r.text_).people[0].id === 'p1');
check('proxy: called TUNNEL/api/reality, no query string', calls.length === 1 && call.url === TUNNEL + '/api/reality');
check('proxy: sent X-HV-Token, GET, no redirects followed', call.opts.headers['X-HV-Token'] === TOKEN && call.opts.method === 'GET' && call.opts.redirect === 'manual');
check('proxy: Cache-Control no-store, application/json', r.headers.get('cache-control') === 'no-store' && r.headers.get('content-type').startsWith('application/json'));
check('proxy: upstream headers not forwarded', !r.headers.get('set-cookie') && !r.headers.get('x-upstream') && !r.headers.get('server'));
r = await keep(hv.GET(withCookie('/api/hv?p=events/recent', cookie)));
check('proxy: rewrite form ?p=events/recent -> /api/events/recent', r.status === 200 && calls.at(-1).url === TUNNEL + '/api/events/recent');

const blocked = async (what, fn, want = 'blocked non-JSON', status = 502) => {
  upstream = fn;
  const res = await keep(hv.GET(withCookie('/api/hv/status', cookie)));
  let err = null; try { err = JSON.parse(res.text_).error; } catch { /* not JSON */ }
  check(`proxy: ${what} -> ${status} "${want}"`, res.status === status && err === want && res.headers.get('content-type').startsWith('application/json'));
};
const jpeg = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0, 16, 74, 70, 73, 70, 0, 1]);
await blocked('upstream image/jpeg', () => new Response(jpeg, { headers: { 'Content-Type': 'image/jpeg' } }));
await blocked('upstream image/png', () => new Response(new Uint8Array([0x89, 80, 78, 71]), { headers: { 'Content-Type': 'image/png' } }));
await blocked('upstream text/html 200', () => new Response('<html>hi</html>', { headers: { 'Content-Type': 'text/html' } }));
await blocked('upstream no content type', () => new Response('{}'));
await blocked('JPEG bytes labelled application/json', () => new Response(jpeg, { headers: { 'Content-Type': 'application/json' } }));
await blocked('JSON string (not an object)', () => new Response('"data:image/png;base64,AAAA"', { headers: { 'Content-Type': 'application/json' } }));
const big = JSON.stringify({ x: 'a'.repeat(2 * 1024 * 1024) });
await blocked('> 2 MB JSON (no length header)', () => new Response(new ReadableStream({ start(c) { c.enqueue(new TextEncoder().encode(big)); c.close(); } }), { headers: { 'Content-Type': 'application/json' } }));
await blocked('> 2 MB by Content-Length', () => new Response('{}', { headers: { 'Content-Type': 'application/json', 'Content-Length': String(3 * 1024 * 1024) } }));
await blocked('fetch fails (tunnel gone)', () => { throw new TypeError(`fetch failed: getaddrinfo ENOTFOUND ${new URL(TUNNEL).host}`); }, 'home server offline');
await blocked('timeout', () => { throw new DOMException(`timeout talking to ${TUNNEL}`, 'TimeoutError'); }, 'home server offline', 504);
await blocked('Cloudflare 530 HTML (tunnel down)', () => new Response(`<html>Error 1033 ${TUNNEL}</html>`, { status: 530, headers: { 'Content-Type': 'text/html' } }), 'home server offline');
await blocked('upstream 401 (token mismatch)', () => new Response('{"error":"unauthorized"}', { status: 401, headers: { 'Content-Type': 'application/json' } }), 'home server offline');
await blocked('redirect', () => new Response(null, { status: 302, headers: { Location: TUNNEL + '/x' } }), 'home server offline');
upstream = () => new Response('{"error":"not available remotely"}', { status: 403, headers: { 'Content-Type': 'application/json' } });
r = await keep(hv.GET(withCookie('/api/hv/faces', cookie)));
check('proxy: upstream 403 JSON passed on as 403', r.status === 403);

process.env.HV_TUNNEL_URL = 'http://quiet-fox-test-tunnel.trycloudflare.com';
calls.length = 0;
r = await keep(hv.GET(withCookie('/api/hv/status', cookie)));
check('proxy: http:// tunnel address refused, fetch not called', r.status === 503 && calls.length === 0);
process.env.HV_TUNNEL_URL = TUNNEL;
process.env.HV_REMOTE_TOKEN = 'short';
r = await keep(hv.GET(withCookie('/api/hv/status', cookie)));
check('proxy: short token refused, fetch not called', r.status === 503 && calls.length === 0);
setEnv(true);

// ---- leaks ------------------------------------------------------------------------
const host = new URL(TUNNEL).host;
const leaks = answers.filter((a) => [TUNNEL, host, TOKEN, PASSWORD, SECRET].some((x) => (a.body + a.headers).includes(x)));
check(`no answer (${answers.length}) contains the tunnel address, token, password or secret`, leaks.length === 0);
if (leaks.length) console.log(leaks.slice(0, 3));

console.log(failures ? `${failures} FAILED` : 'ALL PASSED');
process.exit(failures ? 1 : 0);
