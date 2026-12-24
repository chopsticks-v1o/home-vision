// middleware.js - password gate for the whole remote page (Vercel Routing Middleware, Web APIs only).
// No valid hv_session cookie: pages -> 302 /login, /api/... -> 401 JSON. Secrets not set -> 503 (fail closed).
import { configured, sessionOk, json } from './lib/session.js';

export const config = { matcher: ['/((?!login|api/login|favicon.ico).*)'] };

export default async function middleware(request) {
  const env = process.env;
  const url = new URL(request.url);
  const api = url.pathname.startsWith('/api/');
  if (!configured(env)) {
    return api ? json({ error: 'not configured' }, 503)
      : new Response('not configured', { status: 503, headers: { 'Content-Type': 'text/plain', 'Cache-Control': 'no-store' } });
  }
  if (await sessionOk(request.headers.get('cookie'), env.HV_SESSION_SECRET)) {
    return new Response(null, { headers: { 'x-middleware-next': '1' } });   // = next(): go on to the page / function
  }
  if (api) return json({ error: 'unauthorized' }, 401);
  return new Response(null, { status: 302, headers: { Location: '/login', 'Cache-Control': 'no-store' } });
}
