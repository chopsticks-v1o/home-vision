// session.js - the hv_session cookie: base64url(expiry seconds) . base64url(HMAC-SHA256(expiry, HV_SESSION_SECRET)).
// Web Crypto only, so the same file works in the middleware (edge) and in the Node functions.
export const COOKIE = 'hv_session';
export const MAX_AGE_S = 30 * 24 * 3600;
const MIN_SECRET = 32;
const enc = new TextEncoder();

export function b64url(bytes) {
  let s = '';
  for (const b of bytes) s += String.fromCharCode(b);
  return btoa(s).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}
export function unb64url(text) {
  if (!/^[A-Za-z0-9_-]*$/.test(text)) return null;
  try {
    const s = atob(text.replace(/-/g, '+').replace(/_/g, '/') + '='.repeat((4 - (text.length % 4)) % 4));
    return Uint8Array.from(s, (c) => c.charCodeAt(0));
  } catch { return null; }
}

// Both secrets set (and the session secret long enough)? If not, everything answers 503 (fail closed).
export function configured(env = process.env) {
  return !!env.HV_PASSWORD && (env.HV_SESSION_SECRET || '').length >= MIN_SECRET;
}

function hmacKey(secret) {
  return crypto.subtle.importKey('raw', enc.encode(secret), { name: 'HMAC', hash: 'SHA-256' }, false, ['sign', 'verify']);
}

export async function newSession(secret, nowMs = Date.now()) {
  const exp = String(Math.floor(nowMs / 1000) + MAX_AGE_S);
  const sig = new Uint8Array(await crypto.subtle.sign('HMAC', await hmacKey(secret), enc.encode(exp)));
  return `${b64url(enc.encode(exp))}.${b64url(sig)}`;
}

export function readCookie(header, name = COOKIE) {
  for (const part of (header || '').split(';')) {
    const i = part.indexOf('=');
    if (i > 0 && part.slice(0, i).trim() === name) return part.slice(i + 1).trim();
  }
  return null;
}

// true only for a cookie we signed that hasn't expired (crypto.subtle.verify compares in constant time)
export async function sessionOk(cookieHeader, secret, nowMs = Date.now()) {
  if (!secret || secret.length < MIN_SECRET) return false;
  const value = readCookie(cookieHeader);
  if (!value || value.length > 200) return false;
  const [e, s, extra] = value.split('.');
  if (extra !== undefined || !e || !s) return false;
  const expBytes = unb64url(e), sig = unb64url(s);
  if (!expBytes || !sig || sig.length !== 32) return false;
  const exp = new TextDecoder().decode(expBytes);
  if (!/^[0-9]{1,12}$/.test(exp) || Number(exp) * 1000 <= nowMs) return false;
  return crypto.subtle.verify('HMAC', await hmacKey(secret), sig, enc.encode(exp));
}

export function sessionCookie(value) {
  return `${COOKIE}=${value}; Path=/; Max-Age=${MAX_AGE_S}; HttpOnly; Secure; SameSite=Strict`;
}
export function clearCookie() {
  return `${COOKIE}=; Path=/; Max-Age=0; HttpOnly; Secure; SameSite=Strict`;
}

export function json(data, status = 200, headers = {}) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store', 'X-Robots-Tag': 'noindex', ...headers },
  });
}
