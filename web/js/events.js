// events.js - LIVE detections from UniFi Protect (or the mock), shown FSD-style.
//
// The server pushes "Server-Sent Events" at /api/events/stream:
//   snapshot -> { tracks: [...active tracks...], status: {...} }   (when we connect)
//   track    -> { id, kind, camera_name, config_cam_id, active, start, end, ... }
//   status   -> { mode: "unifi"|"mock"|"off", configured, connected, ... }
//
// UniFi only tells us WHICH CAMERA saw WHAT, not exactly where. So we draw each
// detection as a glowing marker inside that camera's view wedge, at a spot picked
// from the track id (same id = same spot), drifting slowly with a fading trail.
import * as THREE from 'three';
import { CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { toWorld } from './world.js';

const FADE_OUT_S = 3;          // ended detections fade away over this long
const TRAIL_POINTS = 30;
const TRAIL_EVERY = 0.15;      // seconds between trail dots
const MAX_MARKERS = 60;        // safety limit
const LIST_MAX = 40;           // rows in the LIVE EVENTS list
let walkOn = false;            // Walk mode on? (then markers also get a see-through body)

// Colour, symbol and word for each kind of detection.
import { apiUrl, isLive, REMOTE } from './api.js';

export const KINDS = {
  person:       { color: 0x35e6ff, icon: '●', word: 'PERSON',  size: 1.0 },
  animal:       { color: 0xff9a3c, icon: '◆', word: 'ANIMAL',  size: 0.75 },
  vehicle:      { color: 0xb07cff, icon: '■', word: 'VEHICLE', size: 1.8 },
  package:      { color: 0xffe14d, icon: '▲', word: 'PACKAGE', size: 0.7 },
  motion:       { color: 0xa8b4c4, icon: '≈', word: 'MOTION',  size: 0.8 },
  ring:         { color: 0x45ff8a, icon: '◎', word: 'RING',    size: 1.0 },
  face:         { color: 0x7ff0ff, icon: '☺', word: 'FACE',    size: 0.7 },
  licensePlate: { color: 0xd9c2ff, icon: '▭', word: 'PLATE',   size: 0.8 },
  gamemode:     { color: 0xffa45e, icon: '⏸', word: 'HV',      size: 0.8 },   // v14: Home Vision's own note (t.text)
};
export function kindStyle(kind) {
  return KINDS[kind] || { color: 0xffffff, icon: '•', word: String(kind || '?').toUpperCase(), size: 0.8 };
}

// A number 0..1 that is always the same for the same text (so markers don't jump around).
function hash01(text, salt) {
  let h = 2166136261 ^ salt;
  for (let i = 0; i < text.length; i++) { h ^= text.charCodeAt(i); h = Math.imul(h, 16777619); }
  return ((h >>> 0) % 10000) / 10000;
}

export function timeAgo(ms) {
  const s = Math.max(0, Math.round((Date.now() - ms) / 1000));
  if (s < 60) return s + 's ago';
  if (s < 3600) return Math.floor(s / 60) + 'm ago';
  return Math.floor(s / 3600) + 'h ago';
}

// ---------------------------------------------------------------------------
// startEvents() connects to the stream and returns helpers for main.js.
export function startEvents({ scene, cameras, camObjs, listEl, onPickCamera = () => {}, onChange = () => {} }) {
  const camById = new Map(cameras.map((c) => [c.id, c]));
  const camByName = new Map(cameras.map((c) => [c.name.trim().toLowerCase(), c]));
  const camByUnifi = new Map(cameras.filter((c) => c.unifi_id).map((c) => [c.unifi_id, c]));
  const markers = new Map();   // track id -> marker
  const tracks = new Map();    // track id -> newest track info (for the list)

  const state = {
    up: false,                 // is the stream itself connected?
    downSince: performance.now(),
    status: null,              // newest status from the server
  };

  // Which of OUR cameras is this track from?
  function camFor(t) {
    return camById.get(t.config_cam_id) || camByUnifi.get(t.camera_id)
      || camByName.get((t.camera_name || '').trim().toLowerCase()) || null;
  }

  function setWalk(on) {
    walkOn = on;
    for (const m of markers.values()) { m.ghost.visible = on; m.label.visible = true; }
  }

  // ---- the 3D marker ------------------------------------------------------
  function makeMarker(t, cam) {
    const style = kindStyle(t.kind);
    const color = new THREE.Color(style.color);
    const add = { transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, opacity: 0 };
    const group = new THREE.Group();

    const orb = new THREE.Mesh(new THREE.SphereGeometry(0.55 * style.size, 16, 12),
      new THREE.MeshBasicMaterial({ color, ...add }));
    orb.position.y = 3.2;
    const ring = new THREE.Mesh(new THREE.RingGeometry(1.2 * style.size, 1.6 * style.size, 40),
      new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide, ...add }));
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.08;
    const beam = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.3 * style.size, 3.2, 10, 1, true),
      new THREE.MeshBasicMaterial({ color, ...add }));
    beam.position.y = 1.6;
    group.add(orb, ring, beam);
    const mats = [[orb.material, 1], [ring.material, 0.75], [beam.material, 0.45]];  // [material, full opacity]

    // Walk mode only: a see-through body (person = capsule + head, animal = low capsule, vehicle = box)
    // so you can SEE who is where when you walk around. Hidden on the map.
    const ghost = new THREE.Group();
    const gm = new THREE.MeshBasicMaterial({ color, ...add });
    if (t.kind === 'vehicle') { const b = new THREE.Mesh(new THREE.BoxGeometry(13, 4, 5.6), gm); b.position.y = 2.4; ghost.add(b); }
    else if (t.kind === 'animal') { const b = new THREE.Mesh(new THREE.CapsuleGeometry(0.4, 1.3, 4, 10), gm); b.rotation.z = Math.PI / 2; b.position.y = 0.9; ghost.add(b); }
    else {
      const b = new THREE.Mesh(new THREE.CapsuleGeometry(0.7, 2.5, 4, 12), gm); b.position.y = 2.2;
      const h = new THREE.Mesh(new THREE.SphereGeometry(0.5, 12, 10), gm); h.position.y = 4.7;
      ghost.add(b, h);
    }
    ghost.visible = walkOn;
    group.add(ghost);
    mats.push([gm, 0.4]);

    const div = document.createElement('div');
    div.className = 'label event';
    div.style.borderColor = '#' + color.getHexString();
    const label = new CSS2DObject(div);
    label.position.y = 5;
    group.add(label);

    // Trail: a line whose colours fade to black. With additive blending, black = invisible.
    const trailGeo = new THREE.BufferGeometry();
    trailGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(TRAIL_POINTS * 3), 3));
    trailGeo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(TRAIL_POINTS * 3), 3));
    trailGeo.setDrawRange(0, 0);
    const trail = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({
      vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }));
    trail.frustumCulled = false;

    // Home spot: somewhere inside the camera's wedge, picked from the track id.
    const h1 = hash01(t.id, 1), h2 = hash01(t.id, 2);
    const yaw = THREE.MathUtils.degToRad(cam.yaw_deg + (h1 - 0.5) * cam.fov_deg * 0.7);
    const dist = cam.range_ft * (0.25 + 0.45 * h2);
    const home = { x: cam.position[0] + Math.cos(yaw) * dist, y: cam.position[1] + Math.sin(yaw) * dist };

    scene.add(group, trail);
    return {
      id: t.id, cam, group, mats, ghost, div, label, trail, color, home, h1, h2,
      room: camObjs.get(cam.id)?.room || null,
      fade: 0, ending: false, endClock: 0,
      trailPts: [], trailClock: 0, age: 0,
    };
  }

  function removeMarker(m) {
    scene.remove(m.group, m.trail);
    m.group.traverse((o) => { o.geometry?.dispose(); o.material?.dispose(); });
    m.trail.geometry.dispose();
    m.trail.material.dispose();
    m.label.element.remove();
    markers.delete(m.id);
  }

  // ---- incoming tracks ----------------------------------------------------
  function onTrack(t) {
    if (!t || !t.id) return;
    tracks.set(t.id, t);
    if (tracks.size > 200) tracks.delete(tracks.keys().next().value);   // forget the oldest
    let m = markers.get(t.id);
    if (t.active) {
      const cam = camFor(t);
      if (!m && cam && markers.size < MAX_MARKERS) { m = makeMarker(t, cam); markers.set(t.id, m); }
      if (m) m.ending = false;
    } else if (m) {
      m.ending = true;      // it finished: fade out
    }
    if (m) m.div.textContent = `${kindStyle(t.kind).word} · ${t.camera_name || m.cam.name}`;
    listDirty = true;
  }

  function onSnapshot(data) {
    const live = new Set((data.tracks || []).map((t) => t.id));
    for (const m of markers.values()) if (!live.has(m.id)) m.ending = true;   // missed its end while away
    for (const t of tracks.values()) if (t.active && !live.has(t.id)) tracks.set(t.id, { ...t, active: false });
    (data.tracks || []).forEach(onTrack);
    if (data.status) state.status = data.status;
  }

  // ---- the stream ---------------------------------------------------------
  // No live server (Vercel preview away from home): don't connect at all, just
  // say "UniFi not set up" so the page uses DEMO mode.
  if (!isLive()) {
    state.up = true;
    state.status = { mode: 'off', configured: false, connected: false, matched: 0, offline_preview: true };
    return { state, tracks, markers, setWalk, camFor, update: () => {}, renderList: () => {}, counts: () => ({ person: 0, animal: 0, vehicle: 0 }), close: () => {} };
  }
  const markUp = () => { state.up = true; state.downSince = null; };
  const markDown = () => {
    if (state.up || state.downSince === null) state.downSince = performance.now();
    state.up = false;
  };
  // v16 REMOTE view: the Cloudflare quick tunnel can't stream (no Server-Sent Events), so ask for the
  // recent list every 2 s and the status every 5 s instead. 502 / 504 from the proxy = home server offline.
  if (REMOTE) {
    const used = new Map();                  // track id -> "active|end" already handed to onTrack
    const ask = async (path) => {
      const r = await fetch(apiUrl(path), { cache: 'no-store' });
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return r.json();
    };
    const pollRecent = async () => {
      if (document.visibilityState !== 'visible') return;
      try {
        const list = (await ask('/api/events/recent')).tracks || [];
        markUp();
        for (const t of [...list].reverse()) {           // oldest first, like the stream
          const key = `${t.active}|${t.end}`;
          if (used.get(t.id) !== key) { used.set(t.id, key); onTrack(t); }
        }
        const ids = new Set(list.map((t) => t.id));
        for (const id of used.keys()) if (!ids.has(id)) used.delete(id);
      } catch { markDown(); }
      onChange();
    };
    const pollStatus = async () => {
      if (document.visibilityState !== 'visible') return;
      try { const s = await ask('/api/status'); if (s.unifi) state.status = s.unifi; markUp(); } catch { markDown(); }
      onChange();
    };
    pollStatus(); pollRecent();
    setInterval(pollRecent, 2000);
    setInterval(pollStatus, 5000);
  }
  const es = REMOTE ? null : new EventSource(apiUrl('/api/events/stream'));
  const safeJSON = (fn) => (ev) => {
    markUp();                       // any message at all = the stream works
    try { fn(JSON.parse(ev.data)); } catch { /* ignore a bad message */ }
    onChange();
  };
  es?.addEventListener('open', () => { markUp(); onChange(); });
  es?.addEventListener('error', () => {
    if (state.up || state.downSince === null) state.downSince = performance.now();
    state.up = false;            // EventSource reconnects by itself
    onChange();
  });
  es?.addEventListener('snapshot', safeJSON(onSnapshot));
  es?.addEventListener('track', safeJSON(onTrack));
  es?.addEventListener('status', safeJSON((s) => { state.status = s; }));

  // ---- every frame --------------------------------------------------------
  const tmp = new THREE.Color();
  function update(dt) {
    const now = performance.now() / 1000;
    for (const o of camObjs.values()) o.detect = 0;

    for (const m of [...markers.values()]) {
      m.age += dt;
      if (m.ending) {
        m.endClock += dt;
        m.fade = Math.max(0, Math.min(m.fade, 1 - m.endClock / FADE_OUT_S));
        if (m.fade <= 0) { removeMarker(m); continue; }
      } else {
        m.fade = Math.min(1, m.fade + dt * 2.5);
        const o = camObjs.get(m.cam.id);
        if (o) { o.detect = 1; o.detectColor.copy(m.color); }   // light up the camera cone
      }

      // Slow drift around the home spot (a lazy figure-of-eight).
      let x = m.home.x + Math.sin(now * 0.35 + m.h1 * 20) * 2.2;
      let y = m.home.y + Math.sin(now * 0.23 + m.h2 * 20) * 1.6;
      if (m.room) {      // indoor: stay inside the camera's room
        x = THREE.MathUtils.clamp(x, m.room.x + 1, m.room.x + m.room.w - 1);
        y = THREE.MathUtils.clamp(y, m.room.y + 1, m.room.y + m.room.h - 1);
      }
      m.group.position.copy(toWorld(x, y));
      const pulse = 1 + Math.sin(now * 4 + m.h1 * 6) * 0.12;
      m.group.children[0].scale.setScalar(pulse);
      for (const [mat, max] of m.mats) mat.opacity = max * m.fade;
      m.div.style.opacity = m.fade;

      // Trail
      m.trailClock += dt;
      if (m.trailClock >= TRAIL_EVERY) {
        m.trailClock = 0;
        m.trailPts.unshift([m.group.position.x, m.group.position.z]);
        if (m.trailPts.length > TRAIL_POINTS) m.trailPts.pop();
      }
      const pos = m.trail.geometry.attributes.position, col = m.trail.geometry.attributes.color;
      const n = m.trailPts.length;
      for (let i = 0; i < n; i++) {
        pos.setXYZ(i, m.trailPts[i][0], 0.15, m.trailPts[i][1]);
        const f = (1 - i / n) ** 1.5 * m.fade * 0.9;
        tmp.copy(m.color).multiplyScalar(f);
        col.setXYZ(i, tmp.r, tmp.g, tmp.b);
      }
      pos.needsUpdate = col.needsUpdate = true;
      m.trail.geometry.setDrawRange(0, n);
    }
  }

  // ---- side panel list ----------------------------------------------------
  let listDirty = true, listClock = 0;
  function renderList(dt) {
    listClock += dt;
    if (!listDirty && listClock < 1) return;      // refresh "time ago" once a second
    listDirty = false; listClock = 0;
    const items = [...tracks.values()].sort((a, b) => b.start - a.start).slice(0, LIST_MAX);
    listEl.replaceChildren();
    if (!items.length) {
      const li = document.createElement('li');
      li.className = 'empty dim';
      li.textContent = 'nothing yet…';
      listEl.appendChild(li);
      return;
    }
    for (const t of items) {
      const style = kindStyle(t.kind);
      const li = document.createElement('li');
      li.className = 'event-row' + (t.active ? ' active-ev' : '');
      const kind = document.createElement('span');
      kind.className = 'ev-kind';
      kind.style.color = '#' + new THREE.Color(style.color).getHexString();
      kind.textContent = `${style.icon} ${style.word}`;
      const cam = document.createElement('span');
      cam.className = 'ev-cam';
      cam.textContent = t.text || t.camera_name || '(unknown camera)';
      const when = document.createElement('span');
      when.className = 'dim ev-when';
      when.textContent = t.text ? timeAgo(t.start) : `${timeAgo(t.start)} · ${t.active ? 'ACTIVE' : 'ended'}`;
      li.append(kind, cam, when);
      const c = camFor(t);
      if (c) li.onclick = () => onPickCamera(c);
      listEl.appendChild(li);
    }
  }

  // Counts for the HUD: active detections by kind.
  function counts() {
    const c = { person: 0, animal: 0, vehicle: 0 };
    for (const t of tracks.values()) if (t.active && c[t.kind] !== undefined) c[t.kind]++;
    return c;
  }

  return { state, tracks, markers, setWalk, camFor, update, renderList, counts, close: () => es?.close() };
}
