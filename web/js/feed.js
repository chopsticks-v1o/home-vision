// feed.js - the camera "feed" panel. Click a camera -> see what it sees.
//
// It's not video: it asks the server for a fresh still picture about once a
// second (GET /api/cameras/<unifi_id>/snapshot). The server passes the picture
// straight through from UniFi - nothing is saved anywhere.
//
// Rules we follow so we never flood the UniFi recorder:
//   * pictures are only asked for while the panel is open AND the tab is visible
//   * the next picture is asked for only after the last one arrived (or failed)
//   * when something goes wrong we wait longer (5 s) before trying again
import { kindStyle, timeAgo } from './events.js';
import { apiUrl, camerasUrl, isLive, STATIC, REMOTE } from './api.js';
import { gamePaused } from './gamemode.js';

const EVERY_MS = 1000;      // about one picture per second
const BACKOFF_MS = 5000;    // after an error, wait this long

export function startFeed({ getMode, getTracks, onSelect = () => {}, getPeople = () => [], cameraName = (id) => id }) {
  const $ = (id) => document.getElementById(id);
  const panel = $('feed'), img = $('feed-img'), msg = $('feed-msg');
  let cam = null;            // the camera we're showing (from /api/cameras)
  let timer = null;          // waiting for the next picture
  let busy = false;          // a picture request is on its way
  let lastOk = 0;            // when the last good picture arrived (ms)
  let objectUrl = null;      // the current picture (a blob: URL we must free later)
  let hq = false, pkg = false;
  let gen = 0;               // bumps when we switch camera, so old answers are thrown away

  function show(text) { msg.textContent = text; msg.hidden = !text; }

  // Why we can't show a picture right now (or '' if we can).
  function problem() {
    const mode = getMode();
    if (REMOTE) return 'Remote view: no camera pictures (they never leave the house).';
    if (STATIC && !isLive()) return 'Live feeds only work at home on MehPC.';
    if (mode !== 'unifi' && mode !== 'mock') return 'UniFi not connected - no pictures in DEMO mode.';
    if (gamePaused()) return 'Game mode: AI paused - pictures start again after the game.';
    if (!cam.unifi_id) return "This camera isn't linked to UniFi yet (no unifi_id) - check its name in config/cameras.json.";
    if (cam.online === false) return 'Camera offline.';
    return '';
  }

  function schedule(ms) {
    clearTimeout(timer);
    timer = null;
    if (!cam || panel.hidden || document.visibilityState !== 'visible') return;   // stop when closed / hidden
    timer = setTimeout(grab, ms);
  }

  async function grab() {
    timer = null;
    if (!cam || busy || panel.hidden) return;
    const why = problem();
    if (why) {
      show(why);
      img.hidden = !objectUrl;
      return schedule(BACKOFF_MS);          // check again later (it may come online)
    }
    busy = true;
    const myGen = gen;
    const started = performance.now();
    let wait = BACKOFF_MS;
    try {
      const q = new URLSearchParams({ t: Date.now() });     // cache-buster
      if (hq) q.set('hq', '1');
      if (pkg) q.set('package', '1');
      const r = await fetch(apiUrl(`/api/cameras/${encodeURIComponent(cam.unifi_id)}/snapshot?${q}`), { cache: 'no-store' });
      if (myGen !== gen) return;                            // switched camera meanwhile
      if (r.ok) {
        const blob = await r.blob();
        if (myGen !== gen) return;
        const url = URL.createObjectURL(blob);
        await new Promise((ok) => { img.onload = ok; img.onerror = ok; img.src = url; });
        if (objectUrl) URL.revokeObjectURL(objectUrl);     // free the old picture
        objectUrl = url;
        img.hidden = false;
        lastOk = Date.now();
        show('');
        wait = Math.max(0, EVERY_MS - (performance.now() - started));
      } else {
        const err = await r.json().catch(() => ({}));
        show(r.status === 503 && err.error === 'camera offline' ? 'Camera offline.'
          : r.status === 503 && err.error === 'unifi not connected' ? 'UniFi not connected.'
          : 'Could not get a picture (' + (err.error || 'HTTP ' + r.status) + '). Trying again…');
      }
    } catch {
      if (myGen === gen) show('Could not reach the Home Vision server. Trying again…');
    } finally {
      if (myGen === gen) { busy = false; schedule(wait); }
    }
  }

  function clearPicture() {
    img.hidden = true;
    img.removeAttribute('src');
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = null;
    lastOk = 0;
  }

  function open(c) {
    if (cam?.id !== c.id) {
      gen++;                     // forget any picture that's still on its way
      busy = false;
      clearPicture();
      pkg = false;
    }
    cam = c;
    panel.hidden = false;
    $('feed-title').textContent = c.name;
    $('feed-room').textContent = c.room === 'OUTSIDE' ? 'outside' : (c.room || '').toLowerCase();
    $('feed-pkg').hidden = !c.hasPackageCamera;
    renderButtons();
    lastListKey = null;          // redraw the detections list for this camera
    show(problem() || 'Loading picture…');
    onSelect(c);
    refreshInfo();
    tick();
    schedule(0);
  }

  function close() {
    panel.hidden = true;
    clearTimeout(timer);
    timer = null;
    gen++;
    busy = false;
    cam = null;
    clearPicture();
    onSelect(null);
  }

  // Online/offline can change, so ask the server about this camera again.
  async function refreshInfo() {
    try {
      const r = await fetch(camerasUrl(), { cache: 'no-store' });
      if (!r.ok || !cam) return;
      const fresh = (await r.json()).cameras.find((x) => x.id === cam.id);
      if (fresh && cam && fresh.id === cam.id) {
        Object.assign(cam, fresh);
        $('feed-pkg').hidden = !cam.hasPackageCamera;
      }
    } catch { /* server busy - the next open will try again */ }
  }

  function renderButtons() {
    $('feed-hq').classList.toggle('on', hq);
    $('feed-hq').textContent = 'HQ: ' + (hq ? 'ON' : 'OFF');
    $('feed-pkg').classList.toggle('on', pkg);
    $('feed-pkg').textContent = 'PACKAGE CAM: ' + (pkg ? 'ON' : 'OFF');
  }

  // A few times a second: state line, "updated Xs ago", and this camera's detections.
  let lastListKey = null;
  function tick() {
    if (!cam || panel.hidden) return;
    const state = cam.online === true ? 'online' : cam.online === false ? 'offline' : (cam.unifi_id ? 'linked' : 'not linked');
    const st = $('feed-state');
    st.textContent = state;
    st.className = 'cam-state ' + state.replace(' ', '-');
    $('feed-age').textContent = lastOk ? 'updated ' + timeAgo(lastOk) : '';
    const mine = [...getTracks().values()].filter((t) => t.active && (t.config_cam_id === cam.id || (cam.unifi_id && t.camera_id === cam.unifi_id)));
    const key = mine.map((t) => t.id).join(',');
    if (key !== lastListKey) {
      lastListKey = key;
      const ul = $('feed-dets');
      ul.innerHTML = '';
      if (!mine.length) {
        const li = document.createElement('li');
        li.className = 'dim';
        li.textContent = 'Nothing detected right now';
        ul.appendChild(li);
      }
      for (const t of mine) {
        const s = kindStyle(t.kind);
        const li = document.createElement('li');
        li.style.color = '#' + s.color.toString(16).padStart(6, '0');
        li.textContent = `${s.icon} ${s.word}`;
        const when = document.createElement('span');
        when.className = 'dim';
        when.dataset.start = t.start;
        li.appendChild(when);
        ul.appendChild(li);
      }
    }
    $('feed-dets').querySelectorAll('[data-start]').forEach((el) => { el.textContent = ' · since ' + timeAgo(+el.dataset.start); });
    // v13: no per-person boxes in this panel, so named people are a small list: this camera first, then the rest
    const named = getPeople().filter((p) => p.name).sort((a, b) => (b.cam === cam.id) - (a.cam === cam.id));
    const seen = $('feed-seen');
    seen.hidden = !named.length;
    seen.textContent = named.length ? 'Seen: ' + named.map((p) => `${p.name} (${cameraName(p.cam)})`).join(' · ') : '';
  }
  setInterval(tick, 300);

  $('feed-close').onclick = close;
  $('feed-hq').onclick = () => { hq = !hq; renderButtons(); };
  $('feed-pkg').onclick = () => { pkg = !pkg; renderButtons(); };
  addEventListener('keydown', (e) => { if (e.key === 'Escape' && !panel.hidden) close(); });
  // Tab hidden -> stop asking for pictures. Tab back -> start again.
  document.addEventListener('visibilitychange', () => { if (cam && !panel.hidden && !busy) schedule(0); });

  return { open, close, current: () => cam };
}
