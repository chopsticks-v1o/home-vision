// api.js - WHERE is the Home Vision server?
//
// Normal case (page opened from MehPC, e.g. http://localhost:8090): the server
// that gave us the page IS the API, so every URL stays as it is ("/api/...").
//
// Private Vercel preview (window.HV_STATIC = true, set in config.js there): the
// page lives on the internet, but the cameras live at home. So we first try
// Chopsticks's own Home Vision server, straight from this browser:
//     1. http://localhost:8090         (when you're sitting at MehPC)
//     2. the "home server" address you typed in the settings box (saved in this
//        browser only, localStorage key "hv_base")
// If one answers, live detections and camera pictures go MehPC -> browser
// directly, never through Vercel. If none answers we fall back to DEMO mode
// with the floor plan + cameras baked into the preview.
//
// v16 REMOTE view (window.HV_REMOTE = true, set in config.js on the password-locked Vercel page): every
// /api/x goes to the same site's proxy /api/hv/x, which asks the home server through the tunnel.
// JSON only - no camera pictures, crops, dots or AI pictures (pictures() is false there).
export const STATIC = !!window.HV_STATIC;
export const REMOTE = !!window.HV_REMOTE;
export const SAVED_BASE_KEY = 'hv_base';
let base = '';            // '' = same server as the page
let live = !STATIC && !REMOTE;   // can we use the live API (events, snapshots)?

export function apiUrl(path) { return REMOTE ? path.replace(/^\/api\//, '/api/hv/') : base + path; }
export function pictures() { return live && !REMOTE; }   // may this page ask for camera / AI pictures?
export function isLive() { return live; }
export function apiBase() { return base; }

// Ask one server if it's alive (short timeout so the page doesn't hang).
async function answers(b, path = '/api/health', ms = 2000) {
  const ctl = new AbortController();
  const t = setTimeout(() => ctl.abort(), ms);
  try {
    const r = await fetch(b + path, { signal: ctl.signal, cache: 'no-store' });
    return r.ok && (await r.json()).ok === true;
  } catch {
    return false;          // not there, blocked, or not allowed - try the next one
  } finally {
    clearTimeout(t);
  }
}

export function savedBase() {
  try { return (localStorage.getItem(SAVED_BASE_KEY) || '').trim().replace(/\/+$/, ''); } catch { return ''; }
}
export function saveBase(text) {
  const v = (text || '').trim().replace(/\/+$/, '');
  try { v ? localStorage.setItem(SAVED_BASE_KEY, v) : localStorage.removeItem(SAVED_BASE_KEY); } catch { /* private mode */ }
  return v;
}

// Run once at start-up. Returns { live, base }.
export async function findServer() {
  if (REMOTE) {                        // home server reachable through the proxy? else DEMO with the baked house
    live = await answers('', '/api/hv/health', 9000);
    return { live, base: live ? '' : null };
  }
  if (!STATIC) return { live: true, base: '' };
  const tries = ['http://localhost:8090', savedBase()].filter(Boolean);
  for (const b of tries) {
    if (await answers(b)) { base = b; live = true; return { live, base }; }
  }
  live = false;
  return { live, base: null };
}

// The floor plan + cameras: from the live server, or the copies baked into the preview.
export function houseUrl() { return live ? apiUrl('/api/house') : '/house.json'; }
export function camerasUrl() { return live ? apiUrl('/api/cameras') : '/cameras.json'; }
