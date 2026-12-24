// tracks.js - turns track messages into glowing 3D things that glide around.
//
// EVERYTHING (demo or real detector) goes through ONE function: ingestTracks(msg)
//   msg = { t, tracks: [ { id, cls: "person"|"pet"|"car", x, y, conf, cam } ] }
//
// Messages arrive ~10 times a second, but the screen draws ~60 times a second,
// so each object smoothly slides (lerps) toward its newest position.
import * as THREE from 'three';
import { CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { toWorld } from './world.js';
import { createHumans } from './humans.js';

const TRAIL_POINTS = 48;      // how long the fading trail is
const TRAIL_EVERY = 0.12;     // seconds between trail dots
const FORGET_AFTER = 1.5;     // seconds without news -> fade out and remove
const SMOOTH = 7;             // bigger = snappier movement

const NICE = { person: 'Person', pet: 'Pet', car: 'Car' };
const COLORS = { person: 0x7cc4ff, pet: 0x7dffd8, car: 0x9fd0ff };

const tracked = new Map();    // id -> object info (see makeThing)
let scene = null;
let icons = {};
export let lastMessageTime = 0;

let humans = null;             // v15: demo people / pets are 3D humans (humans.js); the glow ring, label and trail stay
export function initTracks(theScene, iconTextures) {
  scene = theScene;
  icons = iconTextures || {};
  humans = createHumans(scene, { name: 'demo-humans', ring: false });
}
export function getDemoHumans() { return humans; }

// ---------------------------------------------------------------------------
// Glowing "rim light" material: edges facing away from you glow brightest,
// which gives that see-through hologram outline look.
function glowMaterial(color) {
  return new THREE.ShaderMaterial({
    uniforms: { uColor: { value: new THREE.Color(color) }, uOpacity: { value: 1 } },
    vertexShader: `
      varying vec3 vN; varying vec3 vV;
      void main(){
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vN = normalize(normalMatrix * normal);
        vV = normalize(-mv.xyz);
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: `
      uniform vec3 uColor; uniform float uOpacity; varying vec3 vN; varying vec3 vV;
      void main(){
        float rim = pow(1.0 - abs(dot(vN, vV)), 2.2);
        gl_FragColor = vec4(uColor * (0.06 + 1.1 * rim) * uOpacity, 1.0);
      }`,
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  });
}

// Body shapes, in feet.
function makeBody(cls, mat) {
  const g = new THREE.Group();
  if (cls === 'person') {
    const body = new THREE.Mesh(new THREE.CapsuleGeometry(0.75, 2.6, 6, 16), mat);
    body.position.y = 2.1;
    const head = new THREE.Mesh(new THREE.SphereGeometry(0.55, 16, 12), mat);
    head.position.y = 4.7;
    g.add(body, head);
  } else if (cls === 'pet') {
    const body = new THREE.Mesh(new THREE.CapsuleGeometry(0.45, 1.3, 6, 12), mat);
    body.rotation.z = Math.PI / 2;     // lying sideways = four-legged friend
    body.position.y = 0.9;
    const head = new THREE.Mesh(new THREE.SphereGeometry(0.4, 12, 10), mat);
    head.position.set(1.25, 1.3, 0);
    g.add(body, head);
  } else { // car
    const box = new THREE.BoxGeometry(15, 4.6, 6.4);
    const body = new THREE.Mesh(box, mat);
    body.position.y = 2.6;
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(box),
      new THREE.LineBasicMaterial({ color: 0xe8f4ff, transparent: true }));
    edges.position.y = 2.6;
    const cabin = new THREE.BoxGeometry(7.5, 2.0, 5.6);
    const cab = new THREE.LineSegments(new THREE.EdgesGeometry(cabin),
      new THREE.LineBasicMaterial({ color: 0xa9d8ff, transparent: true }));
    cab.position.set(-0.8, 5.9, 0);
    g.add(body, edges, cab);
  }
  return g;
}

// Little glowing dot on the floor under each object, like FSD.
function makeShadowRing(cls) {
  const r = cls === 'car' ? 9 : cls === 'pet' ? 1.4 : 1.6;
  const ring = new THREE.Mesh(new THREE.RingGeometry(r * (cls === 'car' ? 0.94 : 0.8), r, 48),
    new THREE.MeshBasicMaterial({ color: COLORS[cls], transparent: true, opacity: cls === 'car' ? 0.18 : 0.45,
      side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false }));
  ring.rotation.x = -Math.PI / 2;
  ring.position.y = 0.06;
  return ring;
}

function makeThing(t) {
  const group = new THREE.Group();
  const mat = glowMaterial(COLORS[t.cls] ?? 0xffffff);
  if (t.cls === 'car' || !humans) group.add(makeBody(t.cls, mat));   // people + pets: a 3D human / pet from humans.js
  group.add(makeShadowRing(t.cls));

  // Optional generated icon floating above. Additive blending makes its black background invisible.
  const height = t.cls === 'car' ? 8 : t.cls === 'pet' ? 2.6 : 6.4;
  let sprite = null;
  if (icons[t.cls]) {
    sprite = new THREE.Sprite(new THREE.SpriteMaterial({
      map: icons[t.cls], blending: THREE.AdditiveBlending, depthWrite: false, transparent: true }));
    const s = t.cls === 'car' ? 3.6 : 2.2;
    sprite.scale.set(s, s, 1);
    sprite.position.y = height + 0.8;
    group.add(sprite);
  }

  // Floating label: "Person 3 · 92%"
  const div = document.createElement('div');
  div.className = 'label ' + t.cls;
  const label = new CSS2DObject(div);
  label.position.y = height + (sprite ? 2.6 : 1.2);
  group.add(label);

  // Trail: a line whose colours fade to black. With additive blending, black = invisible.
  const positions = new Float32Array(TRAIL_POINTS * 3);
  const colors = new Float32Array(TRAIL_POINTS * 3);
  const trailGeo = new THREE.BufferGeometry();
  trailGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  trailGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  trailGeo.setDrawRange(0, 0);
  const trail = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({
    vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }));
  trail.frustumCulled = false;

  // Every plain material (ring, car edges, icon) remembers its full opacity so we can fade it.
  const fadeMats = [];
  group.traverse((o) => {
    if (o.material && o.material !== mat) { fadeMats.push({ m: o.material, max: o.material.opacity }); o.material.opacity = 0; }
  });

  const start = toWorld(t.x, t.y);
  group.position.copy(start);
  scene.add(group, trail);

  return {
    id: t.id, cls: t.cls, group, mat, fadeMats, label, div, sprite, trail,
    target: start.clone(),         // where the newest message says it is
    heading: 0,                    // direction it's facing (radians)
    lastSeen: performance.now() / 1000,
    fade: 0,                       // 0 -> 1 fade-in, then back down when lost
    trailPts: [],                  // newest first
    trailClock: 0,
    conf: t.conf, cam: t.cam,
  };
}

// ---------------------------------------------------------------------------
// THE ONE FUNCTION. Demo mode and the real WebSocket both call this.
export function ingestTracks(msg) {
  if (!scene || !msg || !Array.isArray(msg.tracks)) return;
  const now = performance.now() / 1000;
  lastMessageTime = now;
  for (const t of msg.tracks) {
    let thing = tracked.get(t.id);
    if (!thing) { thing = makeThing(t); tracked.set(t.id, thing); }
    thing.target.copy(toWorld(t.x, t.y));
    thing.lastSeen = now;
    thing.conf = t.conf;
    thing.cam = t.cam;
    thing.div.textContent = `${NICE[t.cls] ?? t.cls} ${t.id} · ${Math.round(t.conf * 100)}%`;
  }
  humans?.sync(msg.tracks.filter((t) => t.cls !== 'car').map((t) => ({ ...t, cls: t.cls === 'pet' ? 'dog' : t.cls })));
}

function removeThing(thing) {
  scene.remove(thing.group, thing.trail);
  thing.group.traverse((o) => { o.geometry?.dispose(); o.material?.dispose(); });
  thing.trail.geometry.dispose();
  thing.label.element.remove();
  tracked.delete(thing.id);
}

// Called every frame from main.js.
export function updateTracks(dt) {
  const now = performance.now() / 1000;
  if (humans) {
    if (now - lastMessageTime > FORGET_AFTER && humans.count()) humans.sync([]);   // demo stopped: let them fade away
    humans.update(dt);
  }
  const k = 1 - Math.exp(-SMOOTH * dt);      // frame-rate independent smoothing
  const base = new THREE.Color();
  for (const thing of [...tracked.values()]) {
    // 1) glide toward the target and face the way we're moving
    const before = thing.group.position.clone();
    thing.group.position.lerp(thing.target, k);
    const vx = thing.group.position.x - before.x, vz = thing.group.position.z - before.z;
    if (vx * vx + vz * vz > 1e-5) {
      const want = Math.atan2(-vz, vx);
      let diff = want - thing.heading;
      diff = Math.atan2(Math.sin(diff), Math.cos(diff));
      thing.heading += diff * Math.min(1, dt * 8);
      thing.group.rotation.y = thing.heading;
    }

    // 2) fade in when new, fade out when we haven't heard about it for a while
    const lost = now - thing.lastSeen > FORGET_AFTER;
    thing.fade = THREE.MathUtils.clamp(thing.fade + (lost ? -dt * 1.5 : dt * 2.5), 0, 1);
    thing.mat.uniforms.uOpacity.value = thing.fade;
    for (const { m, max } of thing.fadeMats) m.opacity = max * thing.fade;
    thing.div.style.opacity = thing.fade;
    if (lost && thing.fade <= 0) { removeThing(thing); continue; }

    // 3) trail: drop a dot every TRAIL_EVERY seconds, newest first
    thing.trailClock += dt;
    if (thing.trailClock >= TRAIL_EVERY) {
      thing.trailClock = 0;
      const p = thing.group.position;
      const lastPt = thing.trailPts[0];
      if (!lastPt || lastPt.distanceToSquared(p) > 0.01) {
        thing.trailPts.unshift(new THREE.Vector3(p.x, 0.15, p.z));
        if (thing.trailPts.length > TRAIL_POINTS) thing.trailPts.pop();
      } else if (thing.trailPts.length) {
        thing.trailPts.pop();          // standing still: the trail shrinks away
      }
    }
    const pos = thing.trail.geometry.attributes.position;
    const col = thing.trail.geometry.attributes.color;
    base.set(COLORS[thing.cls] ?? 0xffffff);
    const pts = [new THREE.Vector3(thing.group.position.x, 0.15, thing.group.position.z), ...thing.trailPts];
    const n = Math.min(pts.length, TRAIL_POINTS);
    for (let i = 0; i < n; i++) {
      pos.setXYZ(i, pts[i].x, pts[i].y, pts[i].z);
      const f = (1 - i / n) ** 1.6 * thing.fade;      // bright near the object, fading away
      col.setXYZ(i, base.r * f, base.g * f, base.b * f);
    }
    pos.needsUpdate = col.needsUpdate = true;
    thing.trail.geometry.setDrawRange(0, n);
  }
}

// Helpers for the HUD and chase camera.
export function getTracked() { return tracked; }
export function countByClass() {
  const c = { person: 0, pet: 0, car: 0 };
  for (const t of tracked.values()) if (c[t.cls] !== undefined) c[t.cls]++;
  return c;
}
