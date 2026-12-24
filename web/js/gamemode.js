// gamemode.js - GAME MODE (v14). When a game runs on MehPC the server pauses its AI (gamemode.py) and
// this page stops asking for camera pictures, face crops and AI repaints until the game is closed.
//   button "GAME MODE: AUTO|ON|OFF" (key M) cycles AUTO -> ON -> OFF -> AUTO  (POST /api/gamemode)
//   HUD badge "GAME MODE: AI paused" while paused
// Other modules call gamePaused() before they fetch anything heavy.
import { apiUrl, isLive, REMOTE } from './api.js';

const POLL_MS = 2500;
const MODES = ['AUTO', 'ON', 'OFF'];
const st = { mode: 'AUTO', paused: false, reason: null, since: null, detector: null };

export function gamePaused() { return st.paused; }
export function gameState() { return st; }

export function startGameMode() {
  const $ = (id) => document.getElementById(id);
  const btn = $('btn-game'), badge = $('game-badge');

  function render() {
    btn.textContent = 'GAME MODE: ' + st.mode;
    btn.title = REMOTE ? 'Game mode (read-only in the remote view)'
      : 'M - pause the AI while a game runs' + (st.detector && st.detector !== 'ok' ? ` (detector: ${st.detector})` : '');
    badge.hidden = !st.paused;
    badge.title = st.reason || '';
    document.body.classList.toggle('game-paused', st.paused);
  }
  function take(s) {
    if (s && MODES.includes(s.mode)) Object.assign(st, s);
    render();
  }
  async function poll() {
    if (!isLive() || document.visibilityState !== 'visible') return;
    try {
      const r = await fetch(apiUrl('/api/gamemode'), { cache: 'no-store' });
      if (r.ok) take(await r.json());
    } catch { /* server away */ }
  }
  async function cycle() {
    if (!isLive() || REMOTE) return;              // remote view: show the state, never change it
    const mode = MODES[(MODES.indexOf(st.mode) + 1) % MODES.length];
    try {
      const r = await fetch(apiUrl('/api/gamemode'), { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ mode }) });
      if (r.ok) take(await r.json());
    } catch { /* server away */ }
  }

  btn.onclick = cycle;
  addEventListener('keydown', (e) => {
    const t = e.target;
    if (t?.tagName === 'INPUT' || t?.tagName === 'SELECT' || t?.tagName === 'TEXTAREA' || t?.isContentEditable) return;
    if (e.ctrlKey || e.metaKey || e.altKey || e.repeat) return;
    if (e.code === 'KeyM') cycle();
  });
  document.addEventListener('visibilitychange', poll);
  if (!isLive()) btn.hidden = true;
  if (REMOTE) btn.disabled = true;
  render();
  poll();
  setInterval(poll, POLL_MS);
  return { state: st, cycle, poll };
}
