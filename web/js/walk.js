// walk.js - WALK MODE: stroll through the house in first person.
//
// What you get:
//   * real 3D walls (with thickness, door headers, windows), floors, ceiling and roof
//   * physically based materials (drawn in walk_tex.js), a sun with soft shadows,
//     warm room lamps, a sky + reflections, ambient occlusion (GTAO), ACES tone mapping
//   * WASD / arrow keys + mouse look (click to capture the mouse), touch sticks on phones
//   * your cameras as little 3D camera models. Look at one -> its live picture floats
//     next to it. Click it to pin the picture (click again to un-pin).
//   * the live detections (people / pets / cars) show up where the map puts them
//
// Units are FEET, like the rest of the app. Eye height 1.6 m = 5.25 ft.
// Camera pictures are only ever kept in memory in this browser tab - never saved.
import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { toWorld, inRoom } from './world.js';
import { makeMaterials } from './walk_tex.js';
import { apiUrl, isLive, STATIC, REMOTE } from './api.js';
import { gamePaused } from './gamemode.js';

const EYE = 5.25;                 // eye height (ft)
const RADIUS = 0.85;              // body radius for bumping into walls (ft)
const WALK_SPEED = 4.6, RUN_SPEED = 10;   // ft per second
const HEADER_Z = 6.75;            // bottom of the door header / window top
const SILL_Z = 3.0;               // window sill height
const SNAP_EVERY_MS = 1000, SNAP_BACKOFF_MS = 5000;
const LOOK_RANGE = 70;            // how far away you can "look at" a camera (ft)

const QUALITY = [
  { name: 'LOW',    pr: 1,    msaa: 0, ao: false, sun: 1024, lampShadow: 0,    bloom: false, soft: 1 },
  { name: 'MEDIUM', pr: 1.25, msaa: 2, ao: false, sun: 2048, lampShadow: 512,  bloom: true,  soft: 3 },
  { name: 'HIGH',   pr: 2,    msaa: 4, ao: true,  sun: 4096, lampShadow: 1024, bloom: true,  soft: 4 },
];

// Times of day. sun: elevation (deg) + intensity. lamps: 0..1.4 multiplier.
const TIMES = {
  DAY:   { sky: ['#3f7fd0', '#bcd9f2', '#8a9a7a'], sunEl: 52, sun: 3.2, sunColor: 0xfff0d8, hemi: 0.55, env: 0.55, lamps: 0.35, exposure: 1.0 },
  DUSK:  { sky: ['#2f4f94', '#f0a766', '#3b3a38'], sunEl: 17, sun: 3.0, sunColor: 0xffb06a, hemi: 0.28, env: 0.32, lamps: 1.0, exposure: 1.0 },
  NIGHT: { sky: ['#040816', '#1b2746', '#0a0d12'], sunEl: 35, sun: 0.35, sunColor: 0x8da4ff, hemi: 0.06, env: 0.10, lamps: 1.3, exposure: 1.1 },
};
const SUN_AZIMUTH = THREE.MathUtils.degToRad(225);   // sun sits to the south-west (plan north = up, assumed)

// ---- a tiny helper that glues many boxes into ONE mesh (much faster to draw) ------
class Mesher {
  constructor(tileFt) { this.tile = tileFt; this.pos = []; this.nor = []; this.uv = []; this.idx = []; }
  quad(a, b, c, d, n) {
    const ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    const cr = [ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]];
    if (cr[0] * n[0] + cr[1] * n[1] + cr[2] * n[2] < 0) [b, d] = [d, b];     // fix winding
    const i = this.pos.length / 3, t = this.tile;
    for (const p of [a, b, c, d]) {
      this.pos.push(...p); this.nor.push(...n);
      if (n[0]) this.uv.push(p[2] / t, p[1] / t);
      else if (n[2]) this.uv.push(p[0] / t, p[1] / t);
      else this.uv.push(p[0] / t, p[2] / t);
    }
    this.idx.push(i, i + 1, i + 2, i, i + 2, i + 3);
  }
  // box from world x/z range and y range. Choose which faces to make.
  box(xa, za, xb, zb, ya, yb, f = {}) {
    const { sides = true, top = false, bottom = false } = f;
    if (sides) {
      this.quad([xb, ya, za], [xb, ya, zb], [xb, yb, zb], [xb, yb, za], [1, 0, 0]);
      this.quad([xa, ya, za], [xa, ya, zb], [xa, yb, zb], [xa, yb, za], [-1, 0, 0]);
      this.quad([xa, ya, zb], [xb, ya, zb], [xb, yb, zb], [xa, yb, zb], [0, 0, 1]);
      this.quad([xa, ya, za], [xb, ya, za], [xb, yb, za], [xa, yb, za], [0, 0, -1]);
    }
    if (top) this.quad([xa, yb, za], [xb, yb, za], [xb, yb, zb], [xa, yb, zb], [0, 1, 0]);
    if (bottom) this.quad([xa, ya, za], [xb, ya, za], [xb, ya, zb], [xa, ya, zb], [0, -1, 0]);
  }
  geometry() {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.pos, 3));
    g.setAttribute('normal', new THREE.Float32BufferAttribute(this.nor, 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(this.uv, 2));
    g.setIndex(this.idx);
    g.computeBoundingSphere();
    return g;
  }
}

// Planar texture coordinates for any geometry that has normals (floor / roof shapes).
function planarUV(geo, tile) {
  const p = geo.attributes.position, n = geo.attributes.normal, uv = new Float32Array(p.count * 2);
  for (let i = 0; i < p.count; i++) {
    const nx = Math.abs(n.getX(i)), ny = Math.abs(n.getY(i));
    if (ny >= nx && ny >= Math.abs(n.getZ(i))) { uv[i * 2] = p.getX(i) / tile; uv[i * 2 + 1] = p.getZ(i) / tile; }
    else if (nx >= Math.abs(n.getZ(i))) { uv[i * 2] = p.getZ(i) / tile; uv[i * 2 + 1] = p.getY(i) / tile; }
    else { uv[i * 2] = p.getX(i) / tile; uv[i * 2 + 1] = p.getY(i) / tile; }
  }
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
}

function skyTexture(c0, c1, c2) {
  const cv = document.createElement('canvas');
  cv.width = 8; cv.height = 256;
  const g = cv.getContext('2d'), gr = g.createLinearGradient(0, 0, 0, 256);
  gr.addColorStop(0, c0); gr.addColorStop(0.46, c1); gr.addColorStop(0.5, c1); gr.addColorStop(0.52, c2); gr.addColorStop(1, c2);
  g.fillStyle = gr; g.fillRect(0, 0, 8, 256);
  const t = new THREE.CanvasTexture(cv);
  t.mapping = THREE.EquirectangularReflectionMapping;
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

// ===========================================================================
// The floating live picture next to a camera. One of these per camera we're showing.
class SnapPanel {
  constructor(getMode) {
    this.getMode = getMode;
    this.cv = document.createElement('canvas');
    this.cv.width = 640; this.cv.height = 360;
    this.g = this.cv.getContext('2d');
    this.tex = new THREE.CanvasTexture(this.cv);
    this.tex.colorSpace = THREE.SRGBColorSpace;
    this.tex.anisotropy = 4;
    this.group = new THREE.Group();
    this.face = new THREE.Mesh(new THREE.PlaneGeometry(4.8, 2.7),
      new THREE.MeshBasicMaterial({ map: this.tex, toneMapped: false }));
    this.border = new THREE.Mesh(new THREE.PlaneGeometry(5.0, 2.9), new THREE.MeshBasicMaterial({ color: 0x3fa9ff, toneMapped: false }));
    this.border.position.z = -0.02;
    this.group.add(this.border, this.face);
    this.group.visible = false;
    this.cam = null; this.pinned = false; this.gen = 0; this.timer = null; this.busy = false;
    this.bitmap = null; this.message = ''; this.lastOk = 0;
  }
  setCam(cam, pinned) {
    this.pinned = pinned;
    this.border.material.color.set(pinned ? 0x45ff8a : 0x3fa9ff);
    if (this.cam?.id === cam.id) {
      if (this.drawnPinned !== pinned) this.draw();
      return;
    }
    this.stop();
    this.cam = cam; this.gen++;
    this.group.visible = true;
    this.message = 'Getting picture…';
    this.draw();
    this.schedule(0);
  }
  stop() {
    clearTimeout(this.timer); this.timer = null;
    this.gen++;                                  // throw away any answer still on its way
    this.busy = false;
    this.bitmap?.close?.(); this.bitmap = null;  // the picture lives only in memory: let it go
    this.cam = null;
    this.group.visible = false;
  }
  problem() {
    const mode = this.getMode(), cam = this.cam;
    if (REMOTE) return 'Remote view: no camera pictures.';
    if (STATIC && !isLive()) return 'Live pictures only work at home on MehPC.';
    if (mode !== 'unifi' && mode !== 'mock') return 'UniFi not connected - no pictures in DEMO mode.';
    if (gamePaused()) return 'Game mode: AI paused - pictures start again after the game.';
    if (!cam.unifi_id) return 'This camera is not linked to UniFi yet.';
    if (cam.online === false) return 'Camera offline.';
    return '';
  }
  schedule(ms) {
    clearTimeout(this.timer); this.timer = null;
    if (!this.cam || document.visibilityState !== 'visible') return;
    this.timer = setTimeout(() => this.grab(), ms);
  }
  async grab() {
    this.timer = null;
    if (!this.cam || this.busy) return;
    const why = this.problem();
    if (why) { this.message = why; this.draw(); return this.schedule(SNAP_BACKOFF_MS); }
    this.busy = true;
    const gen = this.gen, started = performance.now();
    let wait = SNAP_BACKOFF_MS;
    try {
      const r = await fetch(apiUrl(`/api/cameras/${encodeURIComponent(this.cam.unifi_id)}/snapshot?t=${Date.now()}`), { cache: 'no-store' });
      if (gen !== this.gen) return;
      if (r.ok) {
        const bmp = await createImageBitmap(await r.blob());
        if (gen !== this.gen) { bmp.close(); return; }
        this.bitmap?.close?.(); this.bitmap = bmp;
        this.message = ''; this.lastOk = Date.now();
        wait = Math.max(0, SNAP_EVERY_MS - (performance.now() - started));
      } else {
        this.message = r.status === 503 ? 'Camera offline / UniFi not connected.' : `No picture (HTTP ${r.status}). Trying again…`;
      }
    } catch {
      if (gen === this.gen) this.message = 'Could not reach the Home Vision server. Trying again…';
    } finally {
      if (gen === this.gen) { this.busy = false; this.draw(); this.schedule(wait); }
    }
  }
  draw() {
    this.drawnPinned = this.pinned;
    const g = this.g, W = 640, H = 360;
    g.fillStyle = '#05080d'; g.fillRect(0, 0, W, H);
    if (this.bitmap) {
      const s = Math.max(W / this.bitmap.width, H / this.bitmap.height);
      g.drawImage(this.bitmap, (W - this.bitmap.width * s) / 2, (H - this.bitmap.height * s) / 2, this.bitmap.width * s, this.bitmap.height * s);
    }
    g.fillStyle = 'rgba(4,8,14,.72)'; g.fillRect(0, 0, W, 44);
    g.fillStyle = '#cfe9ff'; g.font = '600 24px system-ui, sans-serif'; g.textBaseline = 'middle';
    g.fillText('◉ ' + (this.cam?.name || ''), 14, 23);
    g.font = '18px system-ui, sans-serif'; g.textAlign = 'right';
    g.fillStyle = this.bitmap && !this.message ? '#45ff8a' : '#ffb35c';
    g.fillText(this.bitmap && !this.message ? '● LIVE ~1/s' : '…', W - 14, 23);
    g.textAlign = 'left';
    if (this.message) {
      g.fillStyle = 'rgba(4,8,14,.78)'; g.fillRect(0, H / 2 - 36, W, 72);
      g.fillStyle = '#ffd9a0'; g.font = '22px system-ui, sans-serif'; g.textAlign = 'center';
      g.fillText(this.message, W / 2, H / 2, W - 30); g.textAlign = 'left';
    }
    this.tex.needsUpdate = true;
  }
}

// ===========================================================================
export function createWalk(ctx) {
  const { renderer, scene, labelRenderer, house, cameras, camObjs, mapLayers, getMode, events, onEnter = () => {}, onExit = () => {} } = ctx;
  const $ = (id) => document.getElementById(id);
  const canvas = renderer.domElement;
  const hud = $('walk-hud');
  const sel = $('walk-room');

  const walkCam = new THREE.PerspectiveCamera(72, innerWidth / innerHeight, 0.12, 2000);
  walkCam.rotation.order = 'YXZ';
  const group = new THREE.Group();   // everything Walk mode owns
  group.visible = false;
  scene.add(group);

  const st = {
    active: false, built: false, ready: false,
    x: 0, z: 0, yaw: 0, pitch: 0,
    keys: new Set(), locked: false,
    quality: 2, time: 'DUSK', roomIdx: -1,
    fpsAcc: 0, fpsN: 0, lowFor: 0, sinceChange: 0,
    hover: null, pinned: null, hoverTimer: 0, lampTimer: 0,
    stick: { id: null, dx: 0, dy: 0, cx: 0, cy: 0 }, look: { id: null, x: 0, y: 0 },
  };
  const saved = {};                       // what to put back when we leave
  let walls = null, wallRects = [], grid = new Map(), mats = null;
  let sun, hemi, lamps = [], slots = [], shadowLamp = null, camModels = new Map(), composer = null, gtao = null, bloom = null, outPass = null;
  let envTex = null, skyTex = null, hoverPanel = null, pinPanel = null, refs = null;
  let look = 'PHOTO';   // PHOTO = realistic, REALITY = dark clean FSD style (floors stay the same)
  const bbox = { x0: 0, z0: 0, x1: 0, z1: 0 };
  let H = 9;                              // real wall height (ft)

  // ------------------------------------------------------------------ build
  async function build() {
    const r = await fetch('data/walk.json', { cache: 'no-cache' });
    if (!r.ok) throw new Error('data/walk.json -> HTTP ' + r.status);
    walls = await r.json();
    mats = makeMaterials(renderer.capabilities.getMaxAnisotropy());
    H = house.wall_height_ft || 9;
    const W = (x, y, h = 0) => toWorld(x, y, h);
    const fp = house.footprint.map(([x, y]) => W(x, y));
    bbox.x0 = Math.min(...fp.map((p) => p.x)); bbox.x1 = Math.max(...fp.map((p) => p.x));
    bbox.z0 = Math.min(...fp.map((p) => p.z)); bbox.z1 = Math.max(...fp.map((p) => p.z));

    // --- walls (one mesh), window frames and glass
    const wm = new Mesher(mats.plaster.userData.tileFt);
    const frame = new Mesher(2), glassG = [];
    const addRect = (r4, y0 = 0, y1 = H, f = {}, collide = true) => {
      const a = W(r4[0], r4[1]), b = W(r4[2], r4[3]);
      wm.box(a.x, a.z, b.x, b.z, y0, y1, f);
      if (collide) wallRects.push([a.x, a.z, b.x, b.z]);
    };
    for (const r4 of walls.walls) addRect(r4);
    for (const r4 of walls.shell) addRect(r4);
    for (const g of walls.gaps) {
      const r4 = [g.x0, g.y0, g.x1, g.y1];
      if (g.kind === 'window') {
        addRect(r4, 0, SILL_Z, { top: true });                           // sill wall (you can't walk through a window)
        addRect(r4, HEADER_Z, H, { bottom: true }, false);
        const a = W(g.x0, g.y0), b = W(g.x1, g.y1), horiz = (g.x1 - g.x0) > (g.y1 - g.y0);
        const cx = (a.x + b.x) / 2, cz = (a.z + b.z) / 2, t = 0.1;
        if (horiz) {
          frame.box(a.x, cz - t, b.x, cz + t, SILL_Z, SILL_Z + 0.14, { top: true, bottom: true });
          frame.box(a.x, cz - t, b.x, cz + t, HEADER_Z - 0.14, HEADER_Z, { top: true, bottom: true });
          frame.box(a.x, cz - t, a.x + 0.14, cz + t, SILL_Z, HEADER_Z, {});
          frame.box(b.x - 0.14, cz - t, b.x, cz + t, SILL_Z, HEADER_Z, {});
          frame.box(cx - 0.05, cz - t * 0.6, cx + 0.05, cz + t * 0.6, SILL_Z, HEADER_Z, {});
          glassG.push([a.x, SILL_Z, cz, b.x, HEADER_Z, cz]);
        } else {
          frame.box(cx - t, a.z, cx + t, b.z, SILL_Z, SILL_Z + 0.14, { top: true, bottom: true });
          frame.box(cx - t, a.z, cx + t, b.z, HEADER_Z - 0.14, HEADER_Z, { top: true, bottom: true });
          frame.box(cx - t, a.z, cx + t, a.z + 0.14, SILL_Z, HEADER_Z, {});
          frame.box(cx - t, b.z - 0.14, cx + t, b.z, SILL_Z, HEADER_Z, {});
          frame.box(cx - t * 0.6, cz - 0.05, cx + t * 0.6, cz + 0.05, SILL_Z, HEADER_Z, {});
          glassG.push([cx, SILL_Z, a.z, cx, HEADER_Z, b.z]);
        }
      } else {
        addRect(r4, HEADER_Z, H, { bottom: true }, false);             // door / archway: header only
      }
    }
    const wallMesh = new THREE.Mesh(wm.geometry(), mats.plaster);
    wallMesh.castShadow = wallMesh.receiveShadow = true;
    wallMesh.name = 'walk-walls';
    group.add(wallMesh);
    walls.mesh = wallMesh;
    const frameMesh = new THREE.Mesh(frame.geometry(), new THREE.MeshStandardMaterial({ color: 0x2a2623, roughness: 0.45, metalness: 0.5 }));
    frameMesh.castShadow = true;
    group.add(frameMesh);
    // glass: thin, see-through, glossy
    const glassMat = new THREE.MeshPhysicalMaterial({ color: 0xcfe6ff, roughness: 0.04, metalness: 0, transparent: true, opacity: 0.16,
      side: THREE.DoubleSide, depthWrite: false, envMapIntensity: 1.6 });
    for (const [x0, y0, z0, x1, y1, z1] of glassG) {
      const w = Math.hypot(x1 - x0, z1 - z0), h = y1 - y0;
      const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), glassMat);
      m.position.set((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2);
      m.rotation.y = Math.abs(x1 - x0) > Math.abs(z1 - z0) ? 0 : Math.PI / 2;
      group.add(m);
    }

    // --- floors: one merged mesh per material, one base floor under everything
    const floorKind = (n) => /GARAGE/.test(n) ? 'concrete'
      : /KITCHEN|BATH|ENTRY|LAUNDRY|POWDER|MUD|PANTRY/.test(n) ? 'tile' : 'wood';
    const fl = { wood: new Mesher(4), tile: new Mesher(4), concrete: new Mesher(8) };
    for (const r of house.rooms) {
      const a = W(r.x, r.y), b = W(r.x + r.w, r.y + r.h);
      fl[floorKind(r.name)].quad([a.x, 0, a.z], [b.x, 0, a.z], [b.x, 0, b.z], [a.x, 0, b.z], [0, 1, 0]);
    }
    for (const [k, mesher] of Object.entries(fl)) {
      if (!mesher.idx.length) continue;
      const m = new THREE.Mesh(mesher.geometry(), mats[k]);
      m.receiveShadow = true;
      group.add(m);
    }
    const shape = new THREE.Shape(fp.map((p) => new THREE.Vector2(p.x, -p.z)));
    const base = new THREE.ShapeGeometry(shape); base.rotateX(-Math.PI / 2); base.translate(0, -0.03, 0);
    base.computeVertexNormals(); planarUV(base, 4);
    const baseMesh = new THREE.Mesh(base, mats.wood); baseMesh.receiveShadow = true; group.add(baseMesh);

    // --- ceiling (white, seen from below) and roof (dark, seen from above, blocks the sun)
    const shapeUp = new THREE.Shape(fp.map((p) => new THREE.Vector2(p.x, p.z)));
    const ceil = new THREE.ShapeGeometry(shapeUp); ceil.rotateX(Math.PI / 2); ceil.translate(0, H - 0.02, 0);
    planarUV(ceil, 6);
    const ceilMat = mats.plaster.clone(); ceilMat.color = new THREE.Color(0xf4f1ea);
    const ceilMesh = new THREE.Mesh(ceil, ceilMat); group.add(ceilMesh);
    const roof = new THREE.ExtrudeGeometry(shape, { depth: 0.9, bevelEnabled: false });
    roof.rotateX(-Math.PI / 2); roof.translate(0, H, 0); roof.computeVertexNormals(); planarUV(roof, 10);
    const roofMesh = new THREE.Mesh(roof, mats.roof); roofMesh.castShadow = true; roofMesh.receiveShadow = true; group.add(roofMesh);

    // --- ground
    const ground = new THREE.PlaneGeometry(1400, 1400); ground.rotateX(-Math.PI / 2); ground.translate(0, -0.2, 0);
    planarUV(ground, 10);
    const gm = new THREE.Mesh(ground, mats.grass); gm.receiveShadow = true; group.add(gm);

    // --- lamps: warm ceiling lamps spread over the rooms (only the nearest few are switched on)
    const lampPos = [];
    house.rooms.forEach((r, ri) => {
      const nx = Math.max(1, Math.round(r.w / 13)), ny = Math.max(1, Math.round(r.h / 13));
      for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
        const p = W(r.x + r.w * (i + 0.5) / nx, r.y + r.h * (j + 0.5) / ny);
        lampPos.push({ x: p.x, z: p.z, room: ri, slot: -1 });
      }
    });
    lamps = lampPos;
    const fixtures = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.55, 0.55, 0.06, 20),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(1.0, 0.82, 0.55).multiplyScalar(2.2), toneMapped: false }), lamps.length);
    const mtx = new THREE.Matrix4();
    lamps.forEach((l, i) => fixtures.setMatrixAt(i, mtx.makeTranslation(l.x, H - 0.05, l.z)));
    group.add(fixtures);
    refs = { wallMesh, ceilMesh, roofMesh, fixtures, frameMesh, wallMat: mats.plaster,
      realWall: new THREE.MeshStandardMaterial({ color: 0x2a313c, roughness: 0.95 }) };

    // --- lights
    sun = new THREE.DirectionalLight(0xffffff, 3);
    sun.castShadow = true;
    const cxw = (bbox.x0 + bbox.x1) / 2, czw = (bbox.z0 + bbox.z1) / 2;
    sun.target.position.set(cxw, 0, czw);
    const R = Math.hypot(bbox.x1 - bbox.x0, bbox.z1 - bbox.z0) / 2 + 6;
    Object.assign(sun.shadow.camera, { left: -R, right: R, top: R, bottom: -R, near: 1, far: 500 });
    sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.03; sun.shadow.radius = 2.5;
    hemi = new THREE.HemisphereLight(0xbcd2ff, 0x6b5a48, 0.4);
    group.add(sun, sun.target, hemi);

    shadowLamp = new THREE.PointLight(0xffd0a0, 0, 26, 2);
    shadowLamp.shadow.camera.near = 0.4; shadowLamp.shadow.camera.far = 40;
    shadowLamp.shadow.bias = -0.002; shadowLamp.shadow.normalBias = 0.05; shadowLamp.shadow.radius = 3;
    group.add(shadowLamp);
    for (let i = 0; i < 8; i++) { const p = new THREE.PointLight(0xffd0a0, 0, 24, 2); slots.push(p); group.add(p); }

    // --- environment (reflections + soft fill light)
    const pm = new THREE.PMREMGenerator(renderer);
    envTex = pm.fromScene(new RoomEnvironment(), 0.04).texture;
    pm.dispose();

    buildCameraModels();
    hoverPanel = new SnapPanel(getMode); pinPanel = new SnapPanel(getMode);
    group.add(hoverPanel.group, pinPanel.group);

    // collision grid (8 ft cells)
    for (let i = 0; i < wallRects.length; i++) {
      const [a, b, c, d] = wallRects[i];
      for (let gx = Math.floor((a - RADIUS) / 8); gx <= Math.floor((c + RADIUS) / 8); gx++)
        for (let gz = Math.floor((b - RADIUS) / 8); gz <= Math.floor((d + RADIUS) / 8); gz++) {
          const k = gx + ',' + gz;
          if (!grid.has(k)) grid.set(k, []);
          grid.get(k).push(i);
        }
    }
    setupComposer();
    applyTime();
    applyQuality();
    st.built = true;
  }

  // ------------------------------------------------------------- 3D cameras
  function buildCameraModels() {
    const white = new THREE.MeshPhysicalMaterial({ color: 0xf1f2f4, roughness: 0.32, clearcoat: 0.4, clearcoatRoughness: 0.2 });
    const black = new THREE.MeshPhysicalMaterial({ color: 0x07090c, roughness: 0.06, metalness: 0.35 });
    const body = new THREE.CylinderGeometry(0.2, 0.2, 0.7, 20); body.rotateZ(-Math.PI / 2);
    const hood = new THREE.CylinderGeometry(0.26, 0.2, 0.2, 20); hood.rotateZ(-Math.PI / 2); hood.translate(0.42, 0, 0);
    const lens = new THREE.CircleGeometry(0.17, 20); lens.rotateY(Math.PI / 2); lens.translate(0.521, 0, 0);
    const arm = new THREE.BoxGeometry(0.14, 0.14, 0.45); arm.translate(-0.45, 0.02, 0);
    const base = new THREE.CylinderGeometry(0.34, 0.34, 0.07, 20); base.rotateZ(Math.PI / 2); base.translate(-0.7, 0, 0);
    for (const cam of cameras) {
      const [x, y, z] = cam.position;
      const g = new THREE.Group();
      g.position.copy(toWorld(x, y, z));
      g.rotation.y = -THREE.MathUtils.degToRad(cam.yaw_deg);
      const head = new THREE.Group(); head.rotation.z = -0.38;     // tilted a little downwards
      const led = new THREE.Mesh(new THREE.SphereGeometry(0.045, 8, 6),
        new THREE.MeshStandardMaterial({ color: 0x111111, emissive: 0x30ff70, emissiveIntensity: 2 }));
      led.position.set(0.5, 0.15, 0);
      for (const [geo, mat] of [[body, white], [hood, white], [arm, white], [base, white], [lens, black]]) {
        const m = new THREE.Mesh(geo, mat); m.castShadow = true; head.add(m);
      }
      head.add(led);
      g.add(head);
      group.add(g);
      camModels.set(cam.id, { cam, g, led, pos: g.position.clone() });
    }
  }
  function updateCameraLeds() {
    const c = new THREE.Color();
    for (const [id, m] of camModels) {
      const o = camObjs.get(id);
      const base = m.cam.online === false ? 0xff3030 : m.cam.online === true ? 0x30ff70 : 0x8fa6c4;
      c.set(base);
      if (o && o.glow > 0.02) c.lerp(o.detectColor, Math.min(1, o.glow));
      m.led.material.emissive.copy(c);
      m.led.material.emissiveIntensity = 1.5 + (o ? o.glow * 6 : 0);
    }
  }

  // --------------------------------------------------- composer / quality / time
  function setupComposer() {
    composer = new EffectComposer(renderer);
    composer.addPass(new RenderPass(scene, walkCam));
    gtao = new GTAOPass(scene, walkCam, innerWidth, innerHeight);
    gtao.updateGtaoMaterial({ radius: 2.6, distanceExponent: 1.4, thickness: 2.5, scale: 1.25, samples: 12, distanceFallOff: 1, screenSpaceRadius: false });
    gtao.updatePdMaterial({ lumaPhi: 10, depthPhi: 2, normalPhi: 3, radius: 6, rings: 2, samples: 16 });
    gtao.blendIntensity = 1;
    composer.addPass(gtao);
    // v15: soft glow around lamps, the sun on windows and bright highlights (only the brightest bits)
    bloom = new UnrealBloomPass(new THREE.Vector2(innerWidth, innerHeight), 0.22, 0.45, 0.92);
    composer.addPass(bloom);
    outPass = new OutputPass();
    composer.addPass(outPass);
  }
  function applyQuality() {
    const q = QUALITY[st.quality];
    const pr = Math.min(devicePixelRatio, q.pr);
    composer.setPixelRatio(pr);
    composer.setSize(innerWidth, innerHeight);
    for (const rt of [composer.renderTarget1, composer.renderTarget2]) { rt.samples = q.msaa; rt.dispose(); }
    gtao.enabled = q.ao;
    bloom.enabled = q.bloom;
    sun.shadow.radius = q.soft; shadowLamp.shadow.radius = q.soft;      // v15: softer shadow edges (PCF filter radius)
    sun.shadow.mapSize.set(q.sun, q.sun); sun.shadow.map?.dispose(); sun.shadow.map = null;
    shadowLamp.castShadow = q.lampShadow > 0;
    if (q.lampShadow) { shadowLamp.shadow.mapSize.set(q.lampShadow, q.lampShadow); shadowLamp.shadow.map?.dispose(); shadowLamp.shadow.map = null; }
    $('walk-quality').textContent = 'QUALITY: ' + q.name;
    st.sinceChange = 0; st.lowFor = 0;
  }
  function applyTime() {
    const t = TIMES[st.time];
    skyTex?.dispose();
    skyTex = skyTexture(...t.sky);
    if (st.active) scene.background = skyTex;
    const el = THREE.MathUtils.degToRad(t.sunEl), cxw = (bbox.x0 + bbox.x1) / 2, czw = (bbox.z0 + bbox.z1) / 2;
    sun.position.set(cxw + Math.cos(el) * Math.sin(SUN_AZIMUTH) * 220, Math.sin(el) * 220, czw - Math.cos(el) * Math.cos(SUN_AZIMUTH) * 220);
    sun.intensity = t.sun; sun.color.set(t.sunColor);
    hemi.intensity = t.hemi;
    scene.environmentIntensity = t.env;
    renderer.toneMappingExposure = t.exposure;
    $('walk-time').textContent = 'TIME: ' + st.time;
    if (st.active) { scene.fog = new THREE.Fog(new THREE.Color(t.sky[1]), 250, 900); }
    if (look === 'REALITY' && refs) {          // dark, clean FSD look: no sky, dim cool light, dark walls, no ceiling
      if (st.active) { scene.background = new THREE.Color(0x05070b); scene.fog = new THREE.Fog(0x05070b, 60, 260); }
      sun.intensity = 0.8; sun.color.set(0xdfe8ff); hemi.intensity = 0.9; scene.environmentIntensity = 0.15;
    }
    if (refs) {
      const real = look === 'REALITY';
      refs.wallMesh.material = real ? refs.realWall : refs.wallMat;
      refs.ceilMesh.visible = refs.roofMesh.visible = refs.fixtures.visible = !real;
      st.lampScale = real ? 0.35 : 1;
    }
  }

  // --------------------------------------------------------------- movement
  function collides(x, z) {
    const cx = Math.floor(x / 8), cz = Math.floor(z / 8);
    const list = grid.get(cx + ',' + cz);      // every wall near this 8 ft cell is listed in it
    if (!list) return false;
    for (const i of list) {
      const [a, b, c, d] = wallRects[i];
      const nx = Math.max(a, Math.min(x, c)), nz = Math.max(b, Math.min(z, d));
      if ((x - nx) ** 2 + (z - nz) ** 2 < RADIUS * RADIUS) return true;
    }
    return false;
  }
  function tryMove(dx, dz) {
    const nx = Math.max(bbox.x0 - 50, Math.min(bbox.x1 + 50, st.x + dx));
    if (!collides(nx, st.z)) st.x = nx;
    const nz = Math.max(bbox.z0 - 50, Math.min(bbox.z1 + 50, st.z + dz));
    if (!collides(st.x, nz)) st.z = nz;
  }
  function placeAt(x, z) {                 // put the player at (x,z); nudge out of walls if needed
    st.x = x; st.z = z;
    for (let r = 0; collides(st.x, st.z) && r < 40; r++) {
      const a = r * 2.4;
      for (let k = 0; k < 8; k++) {
        const nx = x + Math.cos(a + k * Math.PI / 4) * r * 0.5, nz = z + Math.sin(a + k * Math.PI / 4) * r * 0.5;
        if (!collides(nx, nz)) { st.x = nx; st.z = nz; return; }
      }
    }
  }
  function roomIndexAt(wx, wz) {
    const p = { x: wx - toWorld(0, 0).x, y: wz - toWorld(0, 0).z };      // world -> plan feet
    return house.rooms.findIndex((r) => inRoom(r, p.x, p.y));
  }
  function teleportRoom(name, yawDeg) {
    const r = house.rooms.find((q) => q.name === name) || house.rooms.find((q) => q.name === 'LIVING/DINING') || house.rooms[0];
    const p = toWorld(r.x + r.w / 2, r.y + r.h / 2);
    placeAt(p.x, p.z);
    if (yawDeg === undefined) {           // look towards the middle of the house
      const dx = (bbox.x0 + bbox.x1) / 2 - st.x, dz = (bbox.z0 + bbox.z1) / 2 - st.z;
      st.yaw = Math.hypot(dx, dz) < 8 ? Math.PI / 2 : Math.atan2(-dx, -dz);
    } else st.yaw = THREE.MathUtils.degToRad(yawDeg);
    st.pitch = 0;
  }

  // --------------------------------------------------------------- per frame
  const fwd = new THREE.Vector3();
  function move(dt) {
    let f = 0, s = 0;
    const k = st.keys;
    if (k.has('KeyW') || k.has('ArrowUp')) f += 1;
    if (k.has('KeyS') || k.has('ArrowDown')) f -= 1;
    if (k.has('KeyD')) s += 1;
    if (k.has('KeyA')) s -= 1;
    if (k.has('ArrowLeft')) st.yaw += 1.9 * dt;
    if (k.has('ArrowRight')) st.yaw -= 1.9 * dt;
    if (st.stick.id !== null) { s += st.stick.dx; f -= st.stick.dy; }
    const len = Math.hypot(f, s);
    if (len > 1) { f /= len; s /= len; }
    const speed = (k.has('ShiftLeft') || k.has('ShiftRight') ? RUN_SPEED : WALK_SPEED) * dt;
    // yaw 0 looks down -z (north in the plan); +yaw turns left
    const sx = -Math.sin(st.yaw), sz = -Math.cos(st.yaw);        // forward
    const rx = Math.cos(st.yaw), rz = -Math.sin(st.yaw);          // right
    tryMove((sx * f + rx * s) * speed, (sz * f + rz * s) * speed);
    walkCam.position.set(st.x, EYE, st.z);
    walkCam.rotation.set(st.pitch, st.yaw, 0);
  }

  function updateLamps(dt) {
    st.lampTimer -= dt;
    if (st.lampTimer > 0) return;
    st.lampTimer = 0.2;
    const t = TIMES[st.time], me = roomIndexAt(st.x, st.z);
    const ranked = lamps.map((l, i) => ({ i, d: (l.x - st.x) ** 2 + (l.z - st.z) ** 2 + (l.room === me ? 0 : 120) }))
      .sort((a, b) => a.d - b.d).slice(0, slots.length + 1);
    const keep = new Set(ranked.map((r) => r.i));
    const free = [];
    slots.forEach((p, si) => {
      const owner = lamps.findIndex((l) => l.slot === si);
      if (owner >= 0 && keep.has(owner) && owner !== ranked[0].i) return;
      if (owner >= 0) lamps[owner].slot = -1;
      free.push(si);
    });
    lamps.forEach((l, i) => { if (!keep.has(i)) l.slot = -1; });
    for (const [rank, r] of ranked.entries()) {
      const l = lamps[r.i];
      if (rank === 0) {                         // the closest lamp casts real shadows
        if (l.slot >= 0) { slots[l.slot].intensity = 0; l.slot = -1; }
        shadowLamp.position.set(l.x, H - 0.8, l.z);
        shadowLamp.intensity = 85 * t.lamps * (st.lampScale ?? 1);
        continue;
      }
      if (l.slot < 0) l.slot = free.shift() ?? -1;
      if (l.slot >= 0) { slots[l.slot].position.set(l.x, H - 0.8, l.z); slots[l.slot].intensity = 85 * t.lamps * (st.lampScale ?? 1); }
    }
    slots.forEach((p, si) => { if (!lamps.some((l) => l.slot === si)) p.intensity = 0; });
    if (me !== st.roomIdx) { st.roomIdx = me; if (me >= 0 && document.activeElement !== sel) sel.value = house.rooms[me].name; $('walk-room-name').textContent = me >= 0 ? house.rooms[me].name : 'OUTSIDE / HALLWAY'; }
  }

  // Which camera is the crosshair (or a tapped spot) on? Returns the camera or null.
  const ray = new THREE.Raycaster();
  const tmp = new THREE.Vector3(), dirv = new THREE.Vector3();
  function pickCamera(ndcX = 0, ndcY = 0) {
    ray.setFromCamera(new THREE.Vector2(ndcX, ndcY), walkCam);
    let best = null, bestAng = Infinity, bestDist = 0;
    for (const m of camModels.values()) {
      tmp.copy(m.pos).sub(ray.ray.origin);
      const dist = tmp.length();
      if (dist > LOOK_RANGE || dist < 0.5) continue;
      tmp.normalize();
      const ang = Math.acos(Math.min(1, tmp.dot(ray.ray.direction)));
      const tol = Math.max(0.035, Math.atan(1.1 / dist));        // about a 2.2 ft ball around the camera
      if (ang < tol && ang < bestAng) { best = m; bestAng = ang; bestDist = dist; }
    }
    if (!best) return null;
    dirv.copy(best.pos).sub(ray.ray.origin).normalize();         // is there a wall in the way?
    const walls3 = new THREE.Raycaster(ray.ray.origin, dirv, 0, bestDist - 0.9);
    if (walls3.intersectObject(walls.mesh, false).length) return null;
    return best.cam;
  }

  function placePanel(panel, cam) {
    const m = camModels.get(cam.id);
    const to = tmp.set(walkCam.position.x - m.pos.x, 0, walkCam.position.z - m.pos.z);
    const dist = to.length() || 1;
    to.normalize();
    const s = THREE.MathUtils.clamp(dist / 16, 1, 3.2);
    panel.group.scale.setScalar(s);
    panel.group.position.set(m.pos.x + to.x * 1.5 * s, Math.max(3.2 + s, m.pos.y - 1.3 * s), m.pos.z + to.z * 1.5 * s);
    panel.group.rotation.y = Math.atan2(to.x, to.z);
  }

  function updateHover(dt) {
    st.hoverTimer -= dt;
    if (st.hoverTimer <= 0) {
      st.hoverTimer = 0.09;
      const cam = pickCamera();
      st.hover = cam;
      const tip = $('walk-tip');
      tip.hidden = !cam;
      if (cam) tip.textContent = '◉ ' + cam.name + (st.pinned?.id === cam.id ? ' · click to unpin' : ' · click to pin the picture');
      $('walk-cross').classList.toggle('on-cam', !!cam);
    }
    const hoverCam = st.hover && st.hover.id !== st.pinned?.id ? st.hover : null;
    if (hoverCam) { hoverPanel.setCam(hoverCam, false); placePanel(hoverPanel, hoverCam); }
    else if (hoverPanel.cam) hoverPanel.stop();
    if (st.pinned) { pinPanel.setCam(st.pinned, true); placePanel(pinPanel, st.pinned); }
    else if (pinPanel.cam) pinPanel.stop();
  }

  // Detections: show body ghosts + near labels only in Walk mode.
  let markerClock = 0;
  const mray = new THREE.Raycaster(), mto = new THREE.Vector3();
  function updateMarkers(dt) {
    markerClock -= dt;
    if (markerClock > 0 || !events?.markers) return;
    markerClock = 0.25;
    for (const m of events.markers.values()) {      // label only when it is close and not behind a wall
      mto.set(m.group.position.x - st.x, 3.2 - EYE, m.group.position.z - st.z);
      const d = mto.length();
      let show = d < 45;
      if (show) { mray.set(walkCam.position, mto.normalize()); mray.far = d - 0.5; show = !mray.intersectObject(walls.mesh, false).length; }
      m.label.visible = show;
    }
  }

  // ----------------------------------------------------------------- render
  function render(dt) {
    move(dt);
    updateLamps(dt);
    updateCameraLeds();
    updateHover(dt);
    updateMarkers(dt);
    composer.render(dt);
    api.onRender?.();        // AI REALISM grabs the frame here, while the picture is still in the canvas
    labelRenderer.render(scene, walkCam);
    // keep the speed up: if we're slow for 4 s, drop one quality step
    st.sinceChange += dt; st.fpsAcc += dt; st.fpsN++;
    if (st.fpsAcc >= 1) {
      const fps = st.fpsN / st.fpsAcc;
      st.fpsAcc = 0; st.fpsN = 0;
      if (!st.autoOff && fps < 40 && st.sinceChange > 3 && st.quality > 0) {
        st.lowFor++;
        if (st.lowFor >= 3) { st.quality--; applyQuality(); toast('Slow (' + Math.round(fps) + ' fps) - quality lowered to ' + QUALITY[st.quality].name); }
      } else st.lowFor = 0;
    }
    st.ready = true;
  }

  function resize() {
    walkCam.aspect = innerWidth / innerHeight;
    walkCam.updateProjectionMatrix();
    if (composer) { composer.setPixelRatio(Math.min(devicePixelRatio, QUALITY[st.quality].pr)); composer.setSize(innerWidth, innerHeight); }
  }

  let toastTimer = 0;
  function toast(text) {
    const el = $('walk-toast'); el.textContent = text; el.hidden = false;
    clearTimeout(toastTimer); toastTimer = setTimeout(() => { el.hidden = true; }, 4000);
  }

  // ------------------------------------------------------------- enter / exit
  let entering = false;
  async function enter({ room, yaw, pitch } = {}) {
    if (st.active || entering) return;
    entering = true;
    try {
      toast(st.built ? 'Walk mode' : 'Building the house…'); $('walk-toast').hidden = false;
      if (!st.built) await build();
      saved.fog = scene.fog; saved.background = scene.background; saved.environment = scene.environment;
      saved.envInt = scene.environmentIntensity; saved.exposure = renderer.toneMappingExposure;
      saved.layers = mapLayers.map((o) => [o, o.visible]);
      for (const [o] of saved.layers) o.visible = false;
      renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFShadowMap;
      scene.environment = envTex;
      st.active = true;
      group.visible = true;
      document.body.classList.add('walk');
      hud.hidden = false;
      applyTime();
      applyQuality();
      if (!st.spawned || room) { teleportRoom(room || 'LIVING/DINING', yaw); st.spawned = true; }
      if (pitch !== undefined) st.pitch = THREE.MathUtils.degToRad(pitch);
      resize();
      st.roomIdx = -2; st.lampTimer = 0;
      events?.setWalk?.(true);
      $('walk-toast').hidden = true;
      onEnter();
      api.onEnterHooks?.();      // v15: AI REALISM starts by itself (realism.js)
      $('btn-walk').textContent = 'WALK: ON';
    } catch (e) {
      console.error(e);
      toast('Walk mode could not start: ' + e.message);
    } finally { entering = false; }
  }
  function exit() {
    if (!st.active) return;
    if (document.pointerLockElement) document.exitPointerLock();
    st.active = false;
    group.visible = false;
    document.body.classList.remove('walk');
    hud.hidden = true;
    hoverPanel?.stop(); pinPanel?.stop(); st.pinned = null; st.hover = null;
    for (const [o, v] of saved.layers || []) o.visible = v;
    scene.fog = saved.fog; scene.background = saved.background; scene.environment = saved.environment;
    scene.environmentIntensity = saved.envInt; renderer.toneMappingExposure = saved.exposure;
    events?.setWalk?.(false);
    $('btn-walk').textContent = 'WALK';
    st.keys.clear();
    api.onExitHooks?.();
    onExit();
  }
  const toggle = () => (st.active ? exit() : enter());

  // ------------------------------------------------------------------ input
  addEventListener('keydown', (e) => {
    if (!st.active || e.target?.tagName === 'SELECT' || e.target?.tagName === 'INPUT') return;
    if (e.code === 'KeyG' || e.code === 'KeyV') { e.preventDefault(); exit(); return; }
    if (e.code === 'KeyT') { st.time = st.time === 'DUSK' ? 'NIGHT' : st.time === 'NIGHT' ? 'DAY' : 'DUSK'; applyTime(); return; }
    if (e.code === 'KeyQ') { cycleQuality(); return; }
    if (e.code.startsWith('Arrow') || e.code === 'Space') e.preventDefault();
    st.keys.add(e.code);
  });
  addEventListener('keyup', (e) => st.keys.delete(e.code));
  addEventListener('blur', () => st.keys.clear());
  function cycleQuality() { st.quality = (st.quality + 1) % QUALITY.length; st.autoOff = true; applyQuality(); }

  document.addEventListener('pointerlockchange', () => {
    st.locked = document.pointerLockElement === canvas;
    $('walk-lock').hidden = st.locked || !st.active;
  });
  addEventListener('mousemove', (e) => {
    if (!st.active || !st.locked) return;
    st.yaw -= e.movementX * 0.0022;
    st.pitch = Math.max(-1.35, Math.min(1.35, st.pitch - e.movementY * 0.0022));
  });

  // mouse / touch on the canvas
  let down = null;
  canvas.addEventListener('pointerdown', (e) => {
    if (!st.active) return;
    down = { x: e.clientX, y: e.clientY, id: e.pointerId, moved: 0, type: e.pointerType, t: performance.now() };
    if (e.pointerType === 'touch') {
      const left = e.clientX < innerWidth * 0.4 && e.clientY > innerHeight * 0.45;
      if (left && st.stick.id === null) { st.stick = { id: e.pointerId, dx: 0, dy: 0, cx: e.clientX, cy: e.clientY }; showStick(true); }
      else if (st.look.id === null) st.look = { id: e.pointerId, x: e.clientX, y: e.clientY };
    }
    canvas.setPointerCapture?.(e.pointerId);
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!st.active) return;
    if (st.stick.id === e.pointerId) {
      const dx = e.clientX - st.stick.cx, dy = e.clientY - st.stick.cy, m = Math.min(1, Math.hypot(dx, dy) / 60), a = Math.atan2(dy, dx);
      st.stick.dx = Math.cos(a) * m; st.stick.dy = Math.sin(a) * m;
      $('walk-knob').style.transform = `translate(${Math.cos(a) * m * 40}px, ${Math.sin(a) * m * 40}px)`;
      return;
    }
    if (st.look.id === e.pointerId || (down && down.id === e.pointerId && e.pointerType === 'mouse' && e.buttons && !st.locked)) {
      const px = st.look.id === e.pointerId ? st.look.x : down.x, py = st.look.id === e.pointerId ? st.look.y : down.y;
      st.yaw -= (e.clientX - px) * 0.0045;
      st.pitch = Math.max(-1.35, Math.min(1.35, st.pitch - (e.clientY - py) * 0.0045));
      if (st.look.id === e.pointerId) { st.look.x = e.clientX; st.look.y = e.clientY; } else { down.x = e.clientX; down.y = e.clientY; }
      if (down) down.moved += Math.abs(e.movementX || 0) + Math.abs(e.movementY || 0) + 1;
    } else if (down && down.id === e.pointerId) down.moved += Math.abs(e.movementX || 0) + Math.abs(e.movementY || 0);
  });
  function endPointer(e) {
    if (!st.active) return;
    if (st.stick.id === e.pointerId) { st.stick = { id: null, dx: 0, dy: 0, cx: 0, cy: 0 }; showStick(false); }
    if (st.look.id === e.pointerId) st.look = { id: null, x: 0, y: 0 };
    if (down && down.id === e.pointerId) {
      const tap = down.moved < 6 && performance.now() - down.t < 500;
      if (tap) clicked(e);
      down = null;
    }
  }
  canvas.addEventListener('pointerup', endPointer);
  canvas.addEventListener('pointercancel', endPointer);
  function clicked(e) {
    const cam = st.locked ? pickCamera() : pickCamera((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
    if (cam) { st.pinned = st.pinned?.id === cam.id ? null : cam; st.hoverTimer = 0; return; }
    if (!st.locked && e.pointerType === 'mouse') canvas.requestPointerLock?.()?.catch?.(() => {});
  }
  function showStick(on) {
    const el = $('walk-stick');
    el.hidden = !on;
    if (on) { el.style.left = st.stick.cx - 50 + 'px'; el.style.top = st.stick.cy - 50 + 'px'; $('walk-knob').style.transform = ''; }
  }
  $('walk-lock').onclick = () => canvas.requestPointerLock?.()?.catch?.(() => {});
  $('walk-exit').onclick = exit;
  $('walk-quality').onclick = cycleQuality;
  $('walk-time').onclick = () => { st.time = st.time === 'DUSK' ? 'NIGHT' : st.time === 'NIGHT' ? 'DAY' : 'DUSK'; applyTime(); };
  $('btn-walk').onclick = toggle;
  for (const r of house.rooms) { const o = document.createElement('option'); o.value = r.name; o.textContent = r.name; sel.appendChild(o); }
  sel.onchange = () => { teleportRoom(sel.value); sel.blur(); };

  // hook for screenshot tests: window.__hvWalk
  const api = {
    onRender: null, onExitHooks: null, onEnterHooks: null,
    get active() { return st.active; },
    enter, exit, toggle, render, resize,
    get ready() { return st.ready; },
    get quality() { return QUALITY[st.quality].name; },
    setLook(l) { look = l; if (st.built) { applyTime(); st.lampTimer = 0; } },
    setQuality(n) { st.quality = n; st.autoOff = true; if (st.built) applyQuality(); },
    setTime(t) { st.time = t; if (st.built) applyTime(); },
    teleport(room, yawDeg, pitchDeg) { teleportRoom(room, yawDeg); if (pitchDeg !== undefined) st.pitch = THREE.MathUtils.degToRad(pitchDeg); },
    teleportXY(x, y, yawDeg, pitchDeg = 0) { const p = toWorld(x, y); placeAt(p.x, p.z); st.yaw = THREE.MathUtils.degToRad(yawDeg); st.pitch = THREE.MathUtils.degToRad(pitchDeg); },
    lookAtCamera(id) {   // aim at a camera model (for tests)
      const m = camModels.get(id); if (!m) return false;
      const dx = m.pos.x - st.x, dz = m.pos.z - st.z, dy = m.pos.y - EYE;
      st.yaw = Math.atan2(-dx, -dz); st.pitch = Math.atan2(dy, Math.hypot(dx, dz)); return true;
    },
    pin(id) { st.pinned = cameras.find((c) => c.id === id) || null; },
    collides: (x, y) => { const p = toWorld(x, y); return collides(p.x, p.z); },   // plan feet
    get pos() { const o = toWorld(0, 0); return [st.x - o.x, st.z - o.z]; },
    state: st,
  };
  window.__hvWalk = api;
  return api;
}
