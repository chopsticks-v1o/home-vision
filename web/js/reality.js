// reality.js - the REALITY layer: what the AI sees in the camera pictures, in 3D.
//
// perception.py (on MehPC's GPU) looks at ~1 picture per second per camera and tells us:
//   people / pets -> where they stand on the floor   -> 3D humans / pets (humans.js)
//   furniture     -> measured box (metres, turn), fused across cameras -> low-poly furniture
//                    scaled to the box, with the camera's own picture projected onto the faces
//                    that camera really sees (other faces: a neutral colour from the picture)
//   point clouds  -> coloured dots of walls / stuff  -> the "REALITY" dots layer (R)
// Plus a CALIBRATE panel (C): nudge a camera's position / turn / tilt / zoom until its
// dots line up with the floor plan, then SAVE (writes config/cameras.json on this PC only).
// ACCURACY panel (K): per-camera auto-calibration error / confidence, per-item sizes.
// v13: a person whose face is known (FACES panel, N) carries their name above their 3D figure.
// Nothing here is saved in the browser; pictures never leave MehPC.
import * as THREE from 'three';
import { CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { toWorld } from './world.js';
import { apiUrl, isLive, pictures, REMOTE } from './api.js';
import { gamePaused } from './gamemode.js';
import { createHumans } from './humans.js';

const POLL_MS = 1000, CLOUD_MS = 2500;
const LOOKS = ['PHOTO', 'REALITY'];

// ---- materials -------------------------------------------------------------
function makeMats() {
  const m = (color, rough = 0.8, extra = {}) => new THREE.MeshStandardMaterial({ color, roughness: rough, ...extra });
  return {
    photo: {
      fabric: m(0x5d6670, 0.95), wood: m(0x7a5636, 0.55), dark: m(0x22262b, 0.4, { metalness: 0.3 }),
      white: m(0xe9e9e6, 0.35), metal: m(0xb9bec4, 0.3, { metalness: 0.8 }), plant: m(0x3f6b3a, 0.9), pot: m(0x9a6b4f, 0.8),
      screen: m(0x0b0d10, 0.15, { metalness: 0.2 }), bedding: m(0xd8d3c8, 0.9), skin: m(0xd9dde3, 0.5),
    },
    reality: (() => {     // FSD look: everything a clean matte grey-white with a soft glow
      const g = m(0xc9d3de, 0.9, { emissive: 0x1a2a3a, emissiveIntensity: 0.6 });
      const keys = ['fabric', 'wood', 'dark', 'white', 'metal', 'plant', 'pot', 'screen', 'bedding', 'skin'];
      return Object.fromEntries(keys.map((k) => [k, g]));
    })(),
  };
}

// ---- furniture builders (unit sizes are scaled to w x d x h later) ------------
function box(mat, w, h, d, x = 0, y = 0, z = 0) {
  const geo = new THREE.BoxGeometry(w, h, d);
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.set(x, y + h / 2, z);
  mesh.castShadow = mesh.receiveShadow = true;
  mesh.userData.matKey = mat.userData.key;
  return mesh;
}
// Each builder makes a model about 1 x 1 x 1 (x = width, z = depth, y = height) using material keys.
const BUILD = {
  couch: (M) => [box(M.fabric, 1, 0.42, 1), box(M.fabric, 1, 0.6, 0.22, 0, 0.4, -0.39), box(M.fabric, 0.1, 0.25, 1, -0.45, 0.42), box(M.fabric, 0.1, 0.25, 1, 0.45, 0.42)],
  chair: (M) => [box(M.wood, 0.9, 0.08, 0.9, 0, 0.45), box(M.wood, 0.9, 0.55, 0.08, 0, 0.45, -0.41),
    ...[[-0.4, -0.4], [0.4, -0.4], [-0.4, 0.4], [0.4, 0.4]].map(([x, z]) => box(M.wood, 0.08, 0.45, 0.08, x, 0, z))],
  bench: (M) => [box(M.wood, 1, 0.12, 1, 0, 0.55), box(M.dark, 0.1, 0.55, 0.8, -0.42), box(M.dark, 0.1, 0.55, 0.8, 0.42)],
  bed: (M) => [box(M.wood, 1, 0.3, 1), box(M.bedding, 0.96, 0.25, 0.92, 0, 0.3, 0.03), box(M.white, 0.35, 0.1, 0.15, -0.22, 0.55, -0.36),
    box(M.white, 0.35, 0.1, 0.15, 0.22, 0.55, -0.36), box(M.wood, 1, 1, 0.06, 0, 0, -0.5)],
  'dining table': (M) => [box(M.wood, 1, 0.07, 1, 0, 0.93),
    ...[[-0.44, -0.42], [0.44, -0.42], [-0.44, 0.42], [0.44, 0.42]].map(([x, z]) => box(M.wood, 0.06, 0.93, 0.06, x, 0, z))],
  tv: (M) => [box(M.screen, 1, 0.55, 0.15, 0, 0.42), box(M.dark, 0.35, 0.42, 0.3), box(M.dark, 0.6, 0.04, 0.8)],
  refrigerator: (M) => [box(M.metal, 1, 1, 1), box(M.dark, 0.02, 0.5, 0.04, 0.3, 0.42, 0.52)],
  oven: (M) => [box(M.metal, 1, 1, 1), box(M.screen, 0.8, 0.45, 0.04, 0, 0.2, 0.5)],
  microwave: (M) => [box(M.metal, 1, 1, 1), box(M.screen, 0.6, 0.7, 0.04, -0.1, 0.15, 0.5)],
  sink: (M) => [box(M.white, 1, 0.85, 1), box(M.metal, 0.7, 0.1, 0.6, 0, 0.8)],
  toilet: (M) => [box(M.white, 0.6, 0.45, 0.6, 0, 0, 0.1), box(M.white, 0.9, 0.5, 0.3, 0, 0.45, -0.35), box(M.white, 0.7, 0.08, 0.7, 0, 0.45, 0.12)],
  'potted plant': (M) => {
    const pot = box(M.pot, 0.6, 0.35, 0.6);
    const leaves = new THREE.Mesh(new THREE.IcosahedronGeometry(0.5, 1), M.plant);
    leaves.position.y = 0.7; leaves.scale.set(1, 0.9, 1); leaves.castShadow = true; leaves.userData.matKey = 'plant';
    return [pot, leaves];
  },
};

// ===========================================================================
export function startReality({ scene, cameras, getMode, walk }) {
  const $ = (id) => document.getElementById(id);
  const group = new THREE.Group();
  group.name = 'reality';
  scene.add(group);
  const mats = makeMats();
  for (const look of ['photo', 'reality']) for (const [k, m] of Object.entries(mats[look])) m.userData.key = k;
  const st = { look: 'PHOTO', cloudsOn: false, data: null, people: new Map(), furn: new Map(), clouds: new Map(), calib: null };
  const camById = new Map(cameras.map((c) => [c.id, c]));

  // Furniture faces: the camera picture (or its AI-cleaned version from realism.js) is projected
  // only onto faces the camera actually sees; hidden faces get a neutral colour from the picture.
  function setMats(obj, item) {
    const M = st.look === 'REALITY' ? mats.reality : mats.photo;
    const tex = item && (item.tex || item.camTex);
    obj.traverse((o) => {
      if (!o.isMesh || !o.userData.matKey) return;
      const k = o.userData.matKey;
      if (st.look !== 'REALITY' && item && (tex || item.neutral)) {
        const neutral = item.neutral || M[k];
        const textured = tex ? texMatFor(item, tex) : neutral;
        const vis = o.userData.vis;
        if (!tex || !vis) o.material = k === 'screen' && !tex ? M[k] : neutral;
        else if (o.geometry.groups.length) o.material = [0, 1, 2, 3, 4, 5].map((i) => (vis[i] ? textured : neutral));
        else o.material = vis[0] ? textured : neutral;
      } else o.material = M[k];
    });
  }
  function texMatFor(item, tex) {
    if (item.texMat?.map !== tex) {
      item.texMat?.dispose();
      item.texMat = new THREE.MeshStandardMaterial({ map: tex, roughness: 0.85, metalness: 0.05 });
    }
    return item.texMat;
  }
  function setNeutral(o, rgb) {
    if (!rgb) return;
    const c = new THREE.Color().setRGB(...rgb.map((v) => (v / 255) ** 2.2));
    const hsl = {}; c.getHSL(hsl); c.setHSL(hsl.h, hsl.s * 0.6, hsl.l);          // a calmer version of the item's colour
    if (!o.neutral) o.neutral = new THREE.MeshStandardMaterial({ roughness: 0.9 });
    o.neutral.color.copy(c);
  }
  function setFurnitureTexture(id, tex) {          // AI FURNITURE texture (null = back to the camera picture)
    const o = st.furn.get(id); if (!o) { tex?.dispose(); return false; }
    if (o.tex && o.tex !== tex) o.tex.dispose();
    o.tex = tex || null;
    setMats(o.g, o);
    return true;
  }

  // ---- projective texturing: where does each corner of the model land in the camera picture? ----
  const D2R = Math.PI / 180, YAXIS = new THREE.Vector3(0, 1, 0), ONE = new THREE.Vector3(1, 1, 1);
  function camModel(t) {
    const p = t.pose, yaw = p.yaw_deg * D2R, pi = (p.pitch_deg ?? -30) * D2R, ro = (p.roll_deg || 0) * D2R;
    const f = [Math.cos(pi) * Math.cos(yaw), Math.cos(pi) * Math.sin(yaw), Math.sin(pi)];
    let r = [-Math.sin(yaw), Math.cos(yaw), 0];
    let up = [f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2], f[0] * r[1] - f[1] * r[0]];
    if (ro) {
      const c = Math.cos(ro), s = Math.sin(ro);
      [r, up] = [r.map((v, i) => v * c + up[i] * s), up.map((v, i) => v * c - r[i] * s)];
    }
    return { c: p.position, f, r, up, fx: (t.w / 2) / Math.tan((p.fov_deg || 90) * D2R / 2), W: t.w, H: t.h, box: t.box };
  }
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  function toCrop(cm, P) {                        // plan point -> [s, t] in the crop texture (+ in front?)
    const d = [P[0] - cm.c[0], P[1] - cm.c[1], P[2] - cm.c[2]];
    const zc = Math.max(dot(d, cm.f), 0.05);
    const u = cm.W / 2 + dot(d, cm.r) / zc * cm.fx, v = cm.H / 2 - dot(d, cm.up) / zc * cm.fx;
    const [l, t, rr, b] = cm.box;
    return [(u / cm.W - l) / (rr - l), 1 - (v / cm.H - t) / (b - t)];
  }
  function project(o) {
    const tex = o.info?.tex;
    if (!tex || !o.t) return;
    const cm = camModel(tex), w0 = toWorld(0, 0);
    const G4 = new THREE.Matrix4().compose(o.t.pos, new THREE.Quaternion().setFromAxisAngle(YAXIS, o.t.yaw), ONE)
      .multiply(new THREE.Matrix4().makeScale(o.t.s.x, o.t.s.y, o.t.s.z));
    const v = new THREE.Vector3(), n = new THREE.Vector3();
    const plan = (w) => [w.x - w0.x, w.z - w0.z, w.y];
    for (const mesh of o.inner.children) {
      mesh.updateMatrix();
      const M = G4.clone().multiply(mesh.matrix), NM = new THREE.Matrix3().getNormalMatrix(M);
      const geo = mesh.geometry, pos = geo.attributes.position, uv = geo.attributes.uv, nor = geo.attributes.normal;
      for (let i = 0; i < pos.count; i++) {
        const st2 = toCrop(cm, plan(v.fromBufferAttribute(pos, i).applyMatrix4(M)));
        uv.setXY(i, Math.min(1, Math.max(0, st2[0])), Math.min(1, Math.max(0, st2[1])));
      }
      uv.needsUpdate = true;
      const idx = geo.index, groups = geo.groups.length ? geo.groups : [{ start: 0, count: idx ? idx.count : pos.count, materialIndex: 0 }];
      const vis = [];
      for (const g of groups) {
        const ctr = new THREE.Vector3(); let k = 0;
        n.set(0, 0, 0);
        for (let j = g.start; j < g.start + g.count; j++) {
          const vi = idx ? idx.getX(j) : j;
          ctr.add(v.fromBufferAttribute(pos, vi).applyMatrix4(M));
          n.add(new THREE.Vector3().fromBufferAttribute(nor, vi).applyMatrix3(NM)); k++;
        }
        ctr.divideScalar(k); n.normalize();
        const P = plan(ctr), N = [n.x, n.z, n.y];
        const toCam = [cm.c[0] - P[0], cm.c[1] - P[1], cm.c[2] - P[2]];
        const facing = dot(N, toCam) > 0.05 * Math.hypot(...toCam) || !geo.groups.length;
        const q = toCrop(cm, P);                  // the face has to land (mostly) on the crop
        vis[g.materialIndex] = facing && q[0] > -0.2 && q[0] < 1.2 && q[1] > -0.2 && q[1] < 1.2;
      }
      mesh.userData.vis = vis;
    }
    setMats(o.g, o);
  }
  // camera crops for projective texturing (memory only, this PC's page only)
  const loader = new THREE.TextureLoader();
  let cropBusy = false;
  function fetchCrops() {
    if (cropBusy || !pictures()) return;
    const now = performance.now();
    const want = [...st.furn.entries()].find(([, o]) => o.info?.tex && o.info.tex_v !== o.cropV && now - (o.cropAt || 0) > 8000);
    if (!want) return;
    const [id, o] = want;
    cropBusy = true; o.cropAt = now;
    const v = o.info.tex_v;
    loader.load(apiUrl(`/api/reality/crop/${id}?v=${v}`), (tex) => {
      cropBusy = false;
      if (st.furn.get(id) !== o) { tex.dispose(); return; }
      tex.colorSpace = THREE.SRGBColorSpace;
      o.camTex?.dispose(); o.camTex = tex; o.cropV = v;
      project(o);
    }, undefined, () => { cropBusy = false; });
  }
  function clearFurnitureTextures() { for (const id of st.furn.keys()) setFurnitureTexture(id, null); }

  // ---- people / pets: v15 3D humans (humans.js) - facing, walk / stand / sit, smooth glide, name tag ----------
  const humans = createHumans(group, { name: 'reality-humans' });
  st.humans = humans;
  function syncPeople(list) { humans.sync(list); }
  function animatePeople(dt) { humans.update(dt, { frozen: !!st.data?.paused || gamePaused() }); }


  // ---- furniture -----------------------------------------------------------------
  function syncFurniture(list) {
    const seen = new Set();
    for (const f of list) {
      seen.add(f.id);
      let o = st.furn.get(f.id);
      if (!o) {
        const g = new THREE.Group();
        const inner = new THREE.Group();
        (BUILD[f.cls] || ((M) => [box(M.fabric, 1, 1, 1)]))(mats.photo).forEach((m) => inner.add(m));
        g.add(inner); setMats(g);
        g.position.copy(toWorld(f.x, f.y, f.z0 || 0)); g.rotation.y = -f.yaw;
        inner.scale.set(f.w, f.h, f.d);
        group.add(g);
        o = { g, inner };
        st.furn.set(f.id, o);
      }
      const t = { pos: toWorld(f.x, f.y, f.z0 || 0), yaw: -f.yaw, s: new THREE.Vector3(f.w, f.h, f.d) };
      const moved = !o.t || o.t.pos.distanceTo(t.pos) > 0.05 || Math.abs(o.t.yaw - t.yaw) > 0.01 || o.t.s.distanceTo(t.s) > 0.05;
      const newTex = JSON.stringify(f.tex || null) !== JSON.stringify(o.info?.tex || null);
      o.t = t; o.info = f;
      if (f.color && (!o.neutral || newTex)) { setNeutral(o, f.color); setMats(o.g, o); }
      if (moved || newTex) project(o);
    }
    for (const [id, o] of st.furn) if (!seen.has(id)) {
      setFurnitureTexture(id, null); o.camTex?.dispose(); o.texMat?.dispose(); o.neutral?.dispose();
      group.remove(o.g); st.furn.delete(id);
    }
    fetchCrops();
  }
  function animateFurniture(dt) {
    const k = Math.min(1, dt * 2);
    for (const o of st.furn.values()) {
      if (!o.t) continue;
      o.g.position.lerp(o.t.pos, k);
      let diff = ((o.t.yaw - o.g.rotation.y + Math.PI * 1.5) % Math.PI) - Math.PI / 2;      // boxes repeat every 180 deg
      o.g.rotation.y += diff * k;
      o.inner.scale.lerp(o.t.s, k);
    }
  }

  // ---- point clouds ----------------------------------------------------------------
  const cloudMat = new THREE.PointsMaterial({ size: 0.16, vertexColors: true, sizeAttenuation: true });
  async function fetchCloud(camId) {
    if (!pictures()) return;                       // coloured from camera pixels: this PC's page only
    const r = await fetch(apiUrl('/api/reality/cloud/' + camId), { cache: 'no-store' });
    if (!r.ok) return;
    const buf = await r.arrayBuffer();
    const n = new DataView(buf).getUint32(0, true);
    const p = new Float32Array(buf, 4, n * 3), c = new Uint8Array(buf, 4 + n * 12, n * 3);
    const o = toWorld(0, 0);
    const pos = new Float32Array(n * 3), col = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {                  // plan (x east, y south, z up) -> world (x, y up, z south)
      pos[i * 3] = p[i * 3] + o.x; pos[i * 3 + 1] = p[i * 3 + 2]; pos[i * 3 + 2] = p[i * 3 + 1] + o.z;
      col[i * 3] = (c[i * 3] / 255) ** 2.2; col[i * 3 + 1] = (c[i * 3 + 1] / 255) ** 2.2; col[i * 3 + 2] = (c[i * 3 + 2] / 255) ** 2.2;
    }
    let pts = st.clouds.get(camId);
    if (!pts) { pts = new THREE.Points(new THREE.BufferGeometry(), cloudMat); pts.frustumCulled = false; group.add(pts); st.clouds.set(camId, pts); }
    pts.geometry.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    pts.geometry.setAttribute('color', new THREE.BufferAttribute(col, 3));
    pts.geometry.computeBoundingSphere();
    pts.visible = st.cloudsOn;
  }
  let cloudBusy = false, cloudIdx = 0;
  async function cloudTick() {
    if (cloudBusy || !st.data || st.data.paused || !pictures()) return;   // game mode: the clouds don't change; remote: never
    const ids = st.calib ? [st.calib] : st.data.cameras.filter((c) => c.ok).map((c) => c.id);
    if (!ids.length || (!st.cloudsOn && !st.calib)) return;
    cloudBusy = true;
    try { await fetchCloud(ids[cloudIdx++ % ids.length]); } catch { /* try later */ } finally { cloudBusy = false; }
  }

  // ---- polling ---------------------------------------------------------------------
  let lastPoll = 0;
  async function poll() {
    if (!isLive() || document.visibilityState !== 'visible') return;
    try {
      const r = await fetch(apiUrl('/api/reality'), { cache: 'no-store' });
      if (!r.ok) return;
      st.data = await r.json();
      lastPoll = performance.now();
      syncPeople(st.data.people || []);
      syncFurniture(st.data.furniture || []);
      renderStatus();
      syncBillboards(st.data.cameras || []);
      if (!$('accuracy')?.hidden) renderAccuracy();
    } catch { /* server away */ }
  }
  // ---- feed-only cameras: no pose yet, so show their live picture as a floating screen ----------
  // (at the camera's listed spot; pictures stay in this page's memory, like the feed panel)
  const boards = new Map();
  let feedScreens = false;                          // off by default; toggled in the K panel
  try { feedScreens = localStorage.getItem('hv.feedScreens') === '1'; } catch { /* no storage */ }
  function syncBillboards(list) {
    const want = new Set();
    for (const c of feedScreens ? list : []) {
      if (c.status !== 'feed-only' && c.status !== 'solving') continue;
      const cfg = camById.get(c.id); if (!cfg?.position || !c.unifi_id) continue;
      want.add(c.id);
      if (boards.has(c.id)) { boards.get(c.id).status = c.status; continue; }
      const canvas = document.createElement('canvas'); canvas.width = 640; canvas.height = 400;
      const tex = new THREE.CanvasTexture(canvas); tex.colorSpace = THREE.SRGBColorSpace;
      const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: true }));
      sp.scale.set(4.5, 2.8, 1);
      const yr = (cfg.yaw_deg || 0) * Math.PI / 180;     // a few feet in front of the camera, below its housing
      sp.position.copy(toWorld(cfg.position[0] + Math.cos(yr) * 3.5, cfg.position[1] + Math.sin(yr) * 3.5, Math.max(4.5, (cfg.position[2] || 8) - 2.8)));
      group.add(sp);
      boards.set(c.id, { sp, canvas, tex, uid: c.unifi_id, name: cfg.name || c.id, status: c.status, at: 0 });
    }
    for (const [id, b] of boards) if (!want.has(id)) { group.remove(b.sp); b.tex.dispose(); b.sp.material.dispose(); boards.delete(id); }
  }
  function drawBoard(b, img) {
    const g = b.canvas.getContext('2d');
    g.fillStyle = '#08131f'; g.fillRect(0, 0, 640, 400);
    if (img) g.drawImage(img, 0, 40, 640, 360);
    g.fillStyle = b.status === 'solving' ? '#6b5a12' : '#123a66'; g.fillRect(0, 0, 640, 40);
    g.fillStyle = '#e6f2ff'; g.font = 'bold 22px system-ui, sans-serif';
    g.fillText(`${b.status === 'solving' ? 'SOLVING' : 'FEED ONLY'} · ${b.name}`, 12, 28);
    b.tex.needsUpdate = true;
  }
  let boardIdx = 0, boardBusy = false;
  setInterval(async () => {                         // one picture every 1.5 s across all boards (gentle on Protect)
    if (boardBusy || !boards.size || document.visibilityState !== 'visible' || !pictures() || gamePaused()) return;
    const b = [...boards.values()][boardIdx++ % boards.size];
    boardBusy = true;
    try {
      const r = await fetch(apiUrl(`/api/cameras/${encodeURIComponent(b.uid)}/snapshot?t=${Date.now()}`), { cache: 'no-store' });
      if (r.ok) { const bmp = await createImageBitmap(await r.blob()); drawBoard(b, bmp); bmp.close(); } else drawBoard(b, null);
    } catch { drawBoard(b, null); } finally { boardBusy = false; }
  }, 1500);

  setInterval(poll, POLL_MS);
  setInterval(() => cloudTick(), CLOUD_MS / 4);
  poll();

  function renderStatus() {
    const d = st.data, el = $('reality-state');
    if (!el) return;
    if (!d || !d.enabled) { el.textContent = d?.error || 'reality: off'; return; }
    if (d.paused) {                    // v14 game mode: the people / furniture are the last ones seen, not "0 people"
      const s = d.stale_s ?? 0, ago = s < 60 ? Math.round(s) + ' s' : s < 3600 ? Math.round(s / 60) + ' min' : Math.round(s / 3600) + ' h';
      el.textContent = `AI paused (game mode) · last: ${d.people.length} people/pets · ${d.furniture.length} furniture · ${ago} ago`;
      return;
    }
    el.textContent = `AI: ${d.provider} · ${d.ms?.total ?? '–'} ms · ${d.people.length} people/pets · ${d.furniture.length} furniture`;
  }

  // ---- looks + toggles ------------------------------------------------------------------
  function setLook(look) {
    st.look = look;
    for (const o of st.furn.values()) setMats(o.g, o);
    walk?.setLook?.(look);
    $('btn-look').textContent = 'LOOK: ' + look;
    const wl = $('walk-look'); if (wl) wl.textContent = 'LOOK: ' + look;
  }
  function setClouds(on) {
    st.cloudsOn = on;
    for (const p of st.clouds.values()) p.visible = on || !!st.calib;
    $('btn-reality').textContent = 'DOTS: ' + (on ? 'ON' : 'OFF');
    if (on) cloudTick();
  }
  $('btn-look').onclick = () => setLook(LOOKS[(LOOKS.indexOf(st.look) + 1) % LOOKS.length]);
  if ($('walk-look')) $('walk-look').onclick = $('btn-look').onclick;
  $('btn-reality').onclick = () => setClouds(!st.cloudsOn);
  $('btn-calib').onclick = () => openCalib(!$('calib').hidden ? null : (st.data?.cameras?.[0]?.id || cameras.find((c) => c.indoor)?.id));
  addEventListener('keydown', (e) => {
    if (e.target?.tagName === 'INPUT' || e.target?.tagName === 'SELECT') return;
    if (e.code === 'KeyR') $('btn-reality').click();
    if (e.code === 'KeyX') $('btn-look').click();
    if (e.code === 'KeyC') $('btn-calib').click();
    if (e.code === 'KeyK') $('btn-accuracy')?.click();
  });

  // ---- ACCURACY panel (K): how well each camera lines up, how big each thing measured ----------
  const esc = (x) => String(x ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const camName = (id) => esc(camById.get(id)?.name || id);
  function renderAccuracy() {
    const d = st.data, el = $('accuracy-body');
    if (!el) return;
    if (!d || !d.enabled) { el.innerHTML = `<p class="dim">${esc(d?.error || 'reality is off')}</p>`; return; }
    const cal = d.calibration || {};
    const camRows = (d.cameras || []).map((c) => {
      const r = cal[c.id], cfg = camById.get(c.id) || {};
      let state = r ? (r.saved ? '✓ saved' : r.pending ? 'collecting…'
        : r.status === 'rough' ? `~ rough pose, forced height${r.steady ? ' (' + esc(r.steady) + ')' : ''}${r.rough_why ? '<br><span class="dim">' + esc(String(r.rough_why).slice(0, 140)) + '</span>' : ''}`
        : r.status === 'approximate' ? `≈ rough pose${r.steady ? ' (' + esc(r.steady) + ')' : ''}${r.gate ? '<br><span class="dim">not locked: ' + esc(r.gate) + '</span>' : ''}`
        : (r.why ? esc(r.why) : 'not sure → kept old')) : (cfg.calibrated && !cfg.auto_calibrated ? 'manual (C)' : 'waiting');
      if (r?.confirmed_by?.length) state += `<br><span class="dim">confirmed by ${r.confirmed_by.map(camName).join(', ')} (${Math.round(r.match_cm)} cm)</span>`;
      const cw = r?.cross_why || d.cross_why?.[c.id];
      if (cw && !r?.confirmed_by?.length) state += `<br><span class="dim">cross-camera: ${esc(cw)}</span>`;
      const err = r?.err_cm ?? cfg.calib_err_cm, conf = r?.confidence ?? cfg.calib_conf;
      const fc = c.floor_check ? `${c.floor_check.ratio}×` : '–';
      const pill = { locked: '🟢 locked', approximate: '🟡 approximate', rough: '🟠 rough', 'feed-only': '🔵 feed only', solving: '⏳ solving' }[c.status] || '';
      // v12: height + wall error on the pill; feed-only says which sanity check failed
      const h = c.height_ft ?? r?.height_ft;
      const facts = [h != null ? `${Number(h).toFixed(1)} ft (${(h / 3.28084).toFixed(1)} m) high` : '', (c.err_cm ?? err) != null ? `${c.err_cm ?? err} cm` : '']
        .filter(Boolean).join(' · ');
      // v12.1: rough says which check its forced height overrode
      const why = c.status === 'rough' && c.why ? `<br><span class="dim">🟠 ${esc(String(c.why).slice(0, 120))}</span>`
        : c.status === 'feed-only' && (c.why || r?.why) ? `<br><span class="dim">⚠ ${esc(String(c.why || r.why).slice(0, 90))}</span>` : '';
      return `<tr><td>${camName(c.id)}<br><span class="dim">${pill}${facts ? ' · ' + esc(facts) : ''}${r?.room ? ' · ' + esc(r.room) : ''}</span>${why}</td><td>${state}</td><td>${err != null ? err + ' cm' : '–'}</td><td>${conf != null ? Math.round(conf * 100) + '%' : '–'}</td><td>${fc}</td></tr>`;
    }).join('');
    const counts = { locked: 0, approximate: 0, rough: 0, 'feed-only': 0, solving: 0 };
    for (const c of d.cameras || []) if (c.status in counts) counts[c.status]++;
    // v12.1: by room, with how many of them come from rough cameras only (~)
    const roughByRoom = {};
    for (const f of d.furniture || []) if (f.rough) roughByRoom[f.room || '?'] = (roughByRoom[f.room || '?'] || 0) + 1;
    const byRoom = Object.entries(d.furniture_by_room || {}).map(([room, n]) => `${esc(room)} ${n}${roughByRoom[room] ? ' (' + roughByRoom[room] + ' ~rough)' : ''}`).join(' · ');
    const fs = d.furniture_by_status || {};
    const dropped = Object.entries(d.furniture_dropped_by_rule || {}).map(([room, n]) => `${esc(room)} ${n}`).join(' · ');
    const ftm = (m) => (m * 3.28084).toFixed(1);
    const furnRows = (d.furniture || []).map((f) => `<tr><td>${esc(f.cls)}</td><td>${f.size_m.join(' × ')} m</td><td>${ftm(f.size_m[0])} × ${ftm(f.size_m[1])} × ${ftm(f.size_m[2])} ft</td>`
      + `<td>${f.locked ? '🔒' : '…'}${f.rough ? ' ~rough' : f.approximate ? ' ≈' : ''}${f.snapped_cm != null ? ' ⟂wall' : ''}</td><td>${f.sources.map(camName).join(', ')}</td></tr>`).join('');
    el.innerHTML = `<div class="dim small">depth: ${esc(d.depth_model)} · ${d.ms?.total ?? '–'} ms/picture (depth ${d.ms?.depth ?? '–'} ms)</div>`
      + `<div class="dim small">cameras: ${counts.locked} locked · ${counts.approximate} approximate · ${counts.rough} rough · ${counts['feed-only']} feed only${counts.solving ? ' · ' + counts.solving + ' solving' : ''}</div>`
      + `<table><tr><th>Camera</th><th>Auto-calibration</th><th>Error</th><th>Sure</th><th>Floor</th></tr>${camRows}</table>`
      + `<div class="dim small">furniture by room: ${byRoom || 'none yet'}</div>`
      + `<div class="dim small">furniture: ${fs.locked ?? 0} locked-camera · ${fs.approximate ?? 0} approximate · ${fs.rough ?? 0} rough${dropped ? ' · dropped by room rule: ' + dropped : ''}</div>`
      + `<table><tr><th>Item</th><th>Size (w×d×h)</th><th>Feet</th><th></th><th>Seen by</th></tr>${furnRows || '<tr><td colspan="5" class="dim">no furniture yet</td></tr>'}</table>`
      + `<label class="small"><input type="checkbox" id="feed-screens"${feedScreens ? ' checked' : ''}> Show feed-only screens</label>`;
    $('feed-screens').onchange = (e) => {
      feedScreens = e.target.checked;
      try { localStorage.setItem('hv.feedScreens', feedScreens ? '1' : '0'); } catch { /* no storage */ }
      syncBillboards(st.data?.cameras || []);
    };
  }
  if ($('btn-accuracy')) {
    $('btn-accuracy').onclick = () => { const p = $('accuracy'); p.hidden = !p.hidden; if (!p.hidden) renderAccuracy(); };
    $('accuracy-close').onclick = () => { $('accuracy').hidden = true; };
    $('accuracy-recal').onclick = async () => {
      const r = await fetch(apiUrl('/api/calibrate/auto'), { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ id: 'all' }) })
        .then((x) => x.json()).catch((e) => ({ error: e.message }));
      $('accuracy-msg').textContent = r.ok ? `re-calibrating ${r.queued.length} cameras (needs ~6 pictures each)` : 'failed: ' + (r.error || '?');
    };
    if (!isLive() || REMOTE) $('btn-accuracy').hidden = $('btn-accuracy').disabled = true;
  }

  // ---- calibration panel ------------------------------------------------------------------
  const FIELDS = [['x', 'East–west (ft)', -20, 140, 0.1], ['y', 'North–south (ft)', -20, 100, 0.1], ['z', 'Height (ft)', 1, 15, 0.05],
    ['yaw_deg', 'Turn (°)', 0, 360, 0.5], ['pitch_deg', 'Tilt (°)', -89, 20, 0.5], ['fov_deg', 'Zoom / FOV (°)', 30, 160, 0.5]];
  const sel = $('calib-cam');
  for (const c of cameras) { const o = document.createElement('option'); o.value = c.id; o.textContent = c.name; sel.appendChild(o); }
  const box2 = $('calib-fields');
  for (const [k, label, lo, hi, step] of FIELDS) {
    const row = document.createElement('label');
    row.innerHTML = `<span>${label}</span><input type="range" min="${lo}" max="${hi}" step="${step}" data-k="${k}"><b data-v="${k}"></b>`;
    box2.appendChild(row);
  }
  function poseFromCam(c) { return { x: c.position[0], y: c.position[1], z: c.position[2], yaw_deg: ((c.yaw_deg % 360) + 360) % 360, pitch_deg: c.pitch_deg ?? -30, fov_deg: c.fov_deg ?? 90 }; }
  let pose = null, sendTimer = null;
  function showPose() {
    for (const [k] of FIELDS) {
      box2.querySelector(`[data-k="${k}"]`).value = pose[k];
      box2.querySelector(`[data-v="${k}"]`).textContent = (+pose[k]).toFixed(k.endsWith('deg') ? 1 : 2);
    }
  }
  function body() { return JSON.stringify({ id: st.calib, position: [pose.x, pose.y, pose.z], yaw_deg: pose.yaw_deg, pitch_deg: pose.pitch_deg, fov_deg: pose.fov_deg }); }
  async function post(path) {
    const r = await fetch(apiUrl(path), { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: body() });
    return r.json().catch(() => ({}));
  }
  function schedulePreview() {
    clearTimeout(sendTimer);
    sendTimer = setTimeout(async () => {
      const res = await post('/api/calibrate/preview').catch(() => ({}));
      $('calib-msg').textContent = res.redrawn ? 'dots redrawn with the new pose' : 'waiting for a picture from this camera…';
      fetchCloud(st.calib).catch(() => {});
    }, 150);
  }
  box2.addEventListener('input', (e) => {
    const k = e.target.dataset.k; if (!k) return;
    pose[k] = +e.target.value; showPose(); schedulePreview();
  });
  function openCalib(id) {
    if (REMOTE && id) return;                      // remote view: no calibration (it needs the dots)
    const panel = $('calib');
    if (!id) { panel.hidden = true; if (st.calib) fetch(apiUrl('/api/calibrate/reset'), { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ id: st.calib }) }).catch(() => {}); st.calib = null; setClouds(st.cloudsOn); return; }
    panel.hidden = false;
    st.calib = id; sel.value = id;
    pose = poseFromCam(camById.get(id));
    showPose();
    for (const [cid, p] of st.clouds) p.visible = st.cloudsOn || cid === id;
    $('calib-msg').textContent = 'Move the sliders (arrow keys work too) until the floor dots sit on the floor and wall dots on the walls.';
    schedulePreview();
  }
  sel.onchange = () => openCalib(sel.value);
  $('calib-close').onclick = () => openCalib(null);
  $('calib-save').onclick = async () => {
    const res = await post('/api/calibrate/save').catch((e) => ({ error: e.message }));
    if (res.saved) {
      const c = camById.get(st.calib);
      Object.assign(c, { position: [pose.x, pose.y, pose.z], yaw_deg: pose.yaw_deg, pitch_deg: pose.pitch_deg, fov_deg: pose.fov_deg });
      $('calib-msg').textContent = 'Saved to config/cameras.json ✓ (reload the page to move the camera icon)';
    } else $('calib-msg').textContent = 'Not saved: ' + (res.error || 'unknown error');
  };
  if (!isLive() || REMOTE) { $('btn-calib').hidden = true; }
  if (REMOTE) $('btn-calib').disabled = $('btn-reality').hidden = $('btn-reality').disabled = true;   // dots are camera colours

  return {
    humans,
    update(dt) { animatePeople(dt); animateFurniture(dt); },
    get look() { return st.look; }, setLook, setClouds, openCalib, state: st, renderAccuracy,
    setFurnitureTexture, clearFurnitureTextures, furnitureIds: () => [...st.furn.keys()],
    people: () => st.data?.people || [],
  };
}
