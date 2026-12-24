// humans.js - v15 "FSD-style" people: every tracked person is a rigged 3D human (three.js Xbot rig) that stands
// where the cameras put them, faces the way they face, walks / stands / sits, and glides smoothly between the
// ~1 per second updates (prediction + a critically damped spring), with a name tag once the face is known.
// Pets get a small four-legged figure with the same smoothing.
//
// Input per figure (plan coordinates, feet: x east, y south):
//   { id, cls: "person"|"dog"|"cat"|"pet", x, y, heading_deg?, state?: "walk"|"stand"|"sit"|"lying", speed?, vx?, vy?, name? }
// Nothing here stores pictures or keypoints - only these numbers.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { clone as cloneSkinned } from 'three/addons/utils/SkeletonUtils.js';
import { CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { toWorld } from './world.js';

const ASSET = new URL('../vendor/humans/Xbot.glb', import.meta.url).href;
const PERSON_FT = 5.6;            // adult height
const WALK_CLIP_FPS = 4.3;        // the walk clip's natural pace (ft/s): playback is scaled to the real speed
const PREDICT_S = 0.7;            // glide ahead on the reported velocity at most this long
const SPRING = 3.2;               // spring stiffness (1/s): higher = snappier, critically damped = no wobble
const FADE_IN = 1.2, FADE_OUT = 1.0;
const SEAT_DROP_FT = 1.45;        // how far the hips go down when sitting

let asset = null, assetPromise = null;
function loadAsset() {
  if (!assetPromise) {
    assetPromise = new GLTFLoader().loadAsync(ASSET).then((g) => {
      const box = new THREE.Box3().setFromObject(g.scene);
      asset = { scene: g.scene, clips: g.animations, scale: PERSON_FT / Math.max(0.1, box.max.y - box.min.y) };
      return asset;
    }).catch((e) => { console.warn('humans: rig not loaded, simple figures instead', e?.message || e); asset = false; return null; });
  }
  return assetPromise;
}

// FSD look: clean light-grey body, darker joints, a soft sheen - realistic, not cartoonish
const MATS = {
  body: new THREE.MeshPhysicalMaterial({ color: 0xdfe5ec, roughness: 0.42, metalness: 0.05, clearcoat: 0.35, clearcoatRoughness: 0.4, sheen: 0.4, sheenColor: new THREE.Color(0x9fd6ff) }),
  joints: new THREE.MeshStandardMaterial({ color: 0x7f8a96, roughness: 0.55, metalness: 0.15 }),
  pet: new THREE.MeshPhysicalMaterial({ color: 0xd8c7b2, roughness: 0.6, sheen: 0.6, sheenColor: new THREE.Color(0xfff1dc) }),
  ring: new THREE.MeshBasicMaterial({ color: 0x7cc4ff, transparent: true, opacity: 0.35, depthWrite: false, side: THREE.DoubleSide }),
};

const wrapPI = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const smooth01 = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const yawFromHeading = (deg) => Math.PI / 2 - deg * Math.PI / 180;     // plan heading (0 = east, 90 = south) -> rotation.y of a +Z-facing model

function petFigure(cls) {
  const g = new THREE.Group();
  const s = cls === 'cat' ? 0.62 : 1.0;
  const part = (geo, x, y, z) => { const m = new THREE.Mesh(geo, MATS.pet); m.position.set(x, y, z); m.castShadow = true; g.add(m); return m; };
  const body = part(new THREE.CapsuleGeometry(0.34 * s, 1.15 * s, 6, 14), 0, 1.15 * s, 0); body.rotation.x = Math.PI / 2;
  part(new THREE.SphereGeometry(0.32 * s, 16, 12), 0, 1.55 * s, 0.95 * s);                                   // head
  const snout = part(new THREE.CapsuleGeometry(0.12 * s, 0.22 * s, 4, 8), 0, 1.47 * s, 1.27 * s); snout.rotation.x = Math.PI / 2;
  for (const x of [-0.17, 0.17]) { const ear = part(new THREE.ConeGeometry(0.1 * s, 0.24 * s, 8), x * s, 1.86 * s, 0.9 * s); ear.rotation.z = x > 0 ? -0.3 : 0.3; }
  const tail = part(new THREE.CapsuleGeometry(0.06 * s, 0.6 * s, 3, 6), 0, 1.4 * s, -0.95 * s); tail.rotation.x = -0.7;
  const leg = new THREE.CapsuleGeometry(0.085 * s, 0.72 * s, 3, 8); leg.translate(0, -0.42 * s, 0);
  g.userData.legs = [[-0.2, 0.5], [0.2, -0.5], [0.2, 0.5], [-0.2, -0.5]].map(([x, z]) => part(leg, x * s, 0.92 * s, z * s));
  return g;
}

function fallbackPerson() {                         // until (or if never) the rig loads: a smooth capsule body
  const g = new THREE.Group();
  const b = new THREE.Mesh(new THREE.CapsuleGeometry(0.62, 3.3, 6, 16), MATS.body); b.position.y = 2.45; b.castShadow = true;
  const h = new THREE.Mesh(new THREE.SphereGeometry(0.42, 16, 12), MATS.body); h.position.y = 5.1; h.castShadow = true;
  g.add(b, h);
  return g;
}

class Figure {
  constructor(p, parent, opts = {}) {
    this.id = p.id; this.cls = p.cls; this.parent = parent;
    this.root = new THREE.Group();                  // position + facing
    this.inner = new THREE.Group();                 // sit drop
    this.root.add(this.inner);
    const ring = new THREE.Mesh(new THREE.RingGeometry(p.cls === 'person' ? 1.1 : 0.8, p.cls === 'person' ? 1.35 : 1.0, 40), MATS.ring.clone());
    ring.rotation.x = -Math.PI / 2; ring.position.y = 0.05; ring.visible = opts.ring !== false; this.root.add(ring); this.ring = ring;
    this.mats = [];
    this.pos = new THREE.Vector2(p.x, p.y); this.vel = new THREE.Vector2();
    this.target = new THREE.Vector2(p.x, p.y); this.rv = new THREE.Vector2(); this.rxAt = performance.now() / 1000;
    this.yaw = p.heading_deg != null ? yawFromHeading(p.heading_deg) : 0;
    this.fade = 0; this.gone = 0; this.sitW = 0; this.walkW = 0; this.phase = Math.random() * 6;
    this.state = 'stand'; this.speed = 0; this.headingDeg = p.heading_deg;
    this.body = null;
    this.build();
    this.root.position.copy(toWorld(p.x, p.y)); this.root.rotation.y = this.yaw;
    parent.add(this.root);
  }
  build() {
    if (this.body) this.inner.remove(this.body);
    this.mixer = null; this.actions = null; this.bones = null;
    if (this.cls !== 'person') {
      this.body = petFigure(this.cls);
    } else if (asset) {
      const s = cloneSkinned(asset.scene);
      s.scale.setScalar(asset.scale);
      s.traverse((o) => {
        if (o.isMesh) { o.castShadow = true; o.frustumCulled = false; o.material = /joint/i.test(o.material?.name || '') ? MATS.joints : MATS.body; }
      });
      this.mixer = new THREE.AnimationMixer(s);
      const clip = (n) => asset.clips.find((c) => c.name === n);
      this.actions = {};
      for (const n of ['idle', 'walk', 'run']) {
        const c = clip(n); if (!c) continue;
        const a = this.mixer.clipAction(c); a.play(); a.setEffectiveWeight(n === 'idle' ? 1 : 0); this.actions[n] = a;
      }
      const bone = (re) => { let b = null; s.traverse((o) => { if (!b && o.isBone && re.test(o.name)) b = o; }); return b; };
      this.bones = { lUp: bone(/LeftUpLeg$/), rUp: bone(/RightUpLeg$/), lLeg: bone(/LeftLeg$/), rLeg: bone(/RightLeg$/), spine: bone(/Spine$/) };
      this.body = s;
      this.rigged = true;
    } else {
      this.body = fallbackPerson();
      this.rigged = false;
    }
    this.inner.add(this.body);
    this.setOpacity(this.fade);
  }
  setOpacity(a) {                                    // shared materials: only fade via the ring + a per-figure clone while fading
    if (a < 0.999 && !this.fadeMats) {
      this.fadeMats = new Map();
      this.body.traverse((o) => {
        if (!o.isMesh) return;
        if (!this.fadeMats.has(o.material)) { const m = o.material.clone(); m.transparent = true; this.fadeMats.set(o.material, m); }
        o.material = this.fadeMats.get(o.material);
      });
    }
    if (this.fadeMats) {
      for (const m of this.fadeMats.values()) m.opacity = a;
      if (a >= 0.999) {                               // fully in: back to the shared materials (no transparency cost)
        const back = new Map([...this.fadeMats].map(([k, v]) => [v, k]));
        this.body.traverse((o) => { if (o.isMesh && back.has(o.material)) o.material = back.get(o.material); });
        for (const m of this.fadeMats.values()) m.dispose();
        this.fadeMats = null;
      }
    }
    this.ring.material.opacity = 0.35 * a;
    if (this.label) this.label.element.style.opacity = a;
  }
  setName(name) {
    if ((this.name || null) === (name || null)) return;
    this.name = name || null;
    if (!name) { if (this.label) { this.inner.remove(this.label); this.label.element.remove(); this.label = null; } return; }
    if (!this.label) {
      const div = document.createElement('div');
      div.className = 'label person-name';
      this.label = new CSS2DObject(div);
      this.label.position.y = this.cls === 'person' ? PERSON_FT + 0.7 : 2.4;
      this.inner.add(this.label);           // goes down with them when they sit
    }
    this.label.element.textContent = name;
  }
  ingest(p, now) {
    this.target.set(p.x, p.y);
    this.rv.set(p.vx || 0, p.vy || 0);
    if (this.rv.length() > 8) this.rv.setLength(8);
    this.rxAt = now;
    this.state = p.state || (Math.hypot(p.vx || 0, p.vy || 0) > 0.8 ? 'walk' : 'stand');
    this.speedRep = p.speed ?? Math.hypot(p.vx || 0, p.vy || 0);
    if (p.heading_deg != null) this.headingDeg = p.heading_deg;
    this.gone = 0;
    this.setName(p.name);
  }
  update(dt, now, frozen) {
    if (this.rigged === false && asset && this.cls === 'person') this.build();     // the rig finished loading
    // fade in / out
    const lost = this.gone > FORGET_S;
    this.fade = Math.min(1, Math.max(0, this.fade + (lost ? -dt / FADE_OUT : dt / FADE_IN)));
    this.setOpacity(frozen ? Math.min(this.fade, 0.55) : this.fade);
    if (frozen) { this.mixer?.update(0); return; }
    // glide: target = newest spot + velocity prediction (capped), followed by a critically damped spring
    const ahead = Math.min(PREDICT_S, Math.max(0, now - this.rxAt));
    const tx = this.target.x + this.rv.x * ahead, ty = this.target.y + this.rv.y * ahead;
    const w = SPRING;
    const ax = w * w * (tx - this.pos.x) - 2 * w * this.vel.x, ay = w * w * (ty - this.pos.y) - 2 * w * this.vel.y;
    this.vel.x += ax * dt; this.vel.y += ay * dt;
    if (Math.hypot(tx - this.pos.x, ty - this.pos.y) > 25) { this.pos.set(tx, ty); this.vel.set(0, 0); }   // a jump between rooms: no long slide
    this.pos.x += this.vel.x * dt; this.pos.y += this.vel.y * dt;
    const p = toWorld(this.pos.x, this.pos.y);
    this.root.position.x = p.x; this.root.position.z = p.z;
    // speed / gait
    const v = this.vel.length();
    this.speed += (Math.max(v, this.state === 'walk' ? Math.max(1.5, this.speedRep || 0) : 0) - this.speed) * Math.min(1, dt * 4);   // the server's walk/stand state (with hysteresis) wins
    const walking = this.state !== 'sit' && this.state !== 'lying';
    const wantWalk = walking ? smooth01(0.35, 1.1, this.speed) : 0;
    this.walkW += (wantWalk - this.walkW) * Math.min(1, dt * 4);
    this.sitW += ((this.state === 'sit' ? 1 : 0) - this.sitW) * Math.min(1, dt / 0.4);
    // facing: moving -> the way they move; standing / sitting -> the pose heading from the cameras
    let want = null;
    if (v > 0.6) want = Math.PI / 2 - Math.atan2(this.vel.y, this.vel.x);
    else if (this.headingDeg != null) want = yawFromHeading(this.headingDeg);
    if (want != null) this.yaw += wrapPI(want - this.yaw) * Math.min(1, dt * 3.5);
    this.root.rotation.y = this.yaw;
    if (this.mixer) {
      const run = smooth01(6.5, 9, this.speed) * this.walkW;
      const walk = this.walkW - run;
      this.actions.idle?.setEffectiveWeight(1 - this.walkW);
      this.actions.walk?.setEffectiveWeight(walk);
      this.actions.run?.setEffectiveWeight(run);
      if (this.actions.walk) this.actions.walk.timeScale = THREE.MathUtils.clamp(this.speed / WALK_CLIP_FPS, 0.55, 1.6);
      this.mixer.update(dt);
      const b = this.bones, s = this.sitW;
      if (s > 0.001 && b) {                         // sitting: thighs forward, knees bent, hips down (on top of the idle clip)
        for (const k of ['lUp', 'rUp']) if (b[k]) b[k].rotation.x -= 1.45 * s;
        for (const k of ['lLeg', 'rLeg']) if (b[k]) b[k].rotation.x += 1.5 * s;
        if (b.spine) b.spine.rotation.x += 0.12 * s;
      }
      this.inner.position.y = -SEAT_DROP_FT * s;
    } else {
      this.inner.position.y = this.cls === 'person' ? -SEAT_DROP_FT * this.sitW : 0;
      const legs = this.body.userData.legs;
      if (legs) {
        this.phase += dt * (5 + this.speed * 1.6) * this.walkW;
        const a = Math.sin(this.phase) * 0.55 * this.walkW;
        legs.forEach((l, i) => { l.rotation.x = (i % 2 ? a : -a); });
      }
    }
  }
  dispose() {
    this.setName(null);
    this.parent.remove(this.root);
    this.ring.geometry.dispose(); this.ring.material.dispose();
    if (this.fadeMats) for (const m of this.fadeMats.values()) m.dispose();
    this.mixer?.stopAllAction();
  }
}
const FORGET_S = 2.5;              // no news this long (after the server's own keep time) -> fade out

// ---------------------------------------------------------------------------------------------------------
export function createHumans(parent, { name = 'humans', ring = true } = {}) {
  const group = new THREE.Group(); group.name = name; parent.add(group);
  const figs = new Map();
  loadAsset();
  const api = {
    group,
    /** list: the newest people / pets (see the top of this file). Figures not in the list fade out. */
    sync(list) {
      const now = performance.now() / 1000;
      const seen = new Set();
      for (const p of list || []) {
        if (p == null || !Number.isFinite(p.x) || !Number.isFinite(p.y)) continue;
        seen.add(p.id);
        let f = figs.get(p.id);
        if (!f || f.cls !== p.cls) { f?.dispose(); f = new Figure(p, group, { ring }); figs.set(p.id, f); }
        f.ingest(p, now);
      }
      for (const f of figs.values()) if (!seen.has(f.id)) f.missing = true; else f.missing = false;
    },
    update(dt, { frozen = false } = {}) {
      const now = performance.now() / 1000;
      dt = Math.min(dt, 0.1);
      for (const [id, f] of figs) {
        if (f.missing && !frozen) f.gone += dt;
        f.update(dt, now, frozen);
        if (f.gone > FORGET_S && f.fade <= 0) { f.dispose(); figs.delete(id); }
      }
    },
    count() { return figs.size; },
    figures() { return [...figs.values()].map((f) => ({ id: f.id, cls: f.cls, rigged: !!f.rigged, name: f.name, state: f.state, x: +f.pos.x.toFixed(2), y: +f.pos.y.toFixed(2), yawDeg: Math.round(f.yaw * 180 / Math.PI), walkW: +f.walkW.toFixed(2), sitW: +f.sitW.toFixed(2), fade: +f.fade.toFixed(2) })); },
    ready: () => loadAsset().then(() => !!asset),
    clear() { for (const f of figs.values()) f.dispose(); figs.clear(); },
  };
  return api;
}
