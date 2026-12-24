// main.js - FSD 15 for my house. Sets up the 3D scene and runs the animation loop.
//
//   world.js  -> floor, walls, doors, cameras   demo.js   -> pretend people/pets/car
//   tracks.js -> glowing moving demo people     events.js -> LIVE detections from UniFi
//   assets.js -> optional generated pictures
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { CSS2DRenderer } from 'three/addons/renderers/CSS2DRenderer.js';

import { buildGrid, buildHouse, buildCameras, updateCameraGlow, toWorld } from './world.js';
import { initTracks, ingestTracks, updateTracks, getTracked, countByClass, getDemoHumans } from './tracks.js';
import { startDemo } from './demo.js';
import { startEvents } from './events.js';
import { startFeed } from './feed.js';
import { createWalk } from './walk.js';
import { startReality } from './reality.js';
import { startFaces } from './faces.js';
import { startRealism } from './realism.js';
import { startGameMode } from './gamemode.js';
import { findServer, houseUrl, camerasUrl, apiUrl, STATIC, REMOTE, isLive, apiBase, savedBase, saveBase } from './api.js';
import { loadArt, averageBrightness, setupHudIconFallbacks } from './assets.js';

const BG = 0x04060a;
const AUTO_DEMO_AFTER_S = 10;    // UniFi gone this long -> switch to DEMO by itself
const params = new URLSearchParams(location.search);

// DEMO on/off. null = "decide by myself" (auto). ?demo=1 / ?demo=0 or clicking the
// DEMO button sets it for real, and then we never switch on our own.
let demoOverride = params.has('demo') ? params.get('demo') !== '0' : null;
let demoOn = false;

// Where the camera sits for each view (the house is ~123 x 45 ft, the gate ~55 ft south).
const ORBIT_POS = new THREE.Vector3(0, 115, 125), ORBIT_TARGET = new THREE.Vector3(0, 0, 10);
const TOP_POS = new THREE.Vector3(0, 200, 10.1), TOP_TARGET = new THREE.Vector3(0, 0, 10);

// ---------- renderer, scene, camera -----------------------------------------
const app = document.getElementById('app');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setSize(innerWidth, innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
app.appendChild(renderer.domElement);

const labelRenderer = new CSS2DRenderer();
labelRenderer.setSize(innerWidth, innerHeight);
Object.assign(labelRenderer.domElement.style, { position: 'absolute', top: '0', pointerEvents: 'none' });
app.appendChild(labelRenderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(BG);
scene.fog = new THREE.FogExp2(BG, 0.003);

const camera = new THREE.PerspectiveCamera(50, innerWidth / innerHeight, 0.5, 3000);
camera.position.copy(ORBIT_POS);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.47;     // don't go under the floor
controls.minDistance = 10;
controls.maxDistance = 500;
controls.target.copy(ORBIT_TARGET);

// ---------- glow (bloom) ----------------------------------------------------
const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(innerWidth, innerHeight), 0.75, 0.45, 0.22);
// (strength, radius, threshold) - only things brighter than the threshold glow
composer.addPass(bloom);
composer.addPass(new OutputPass());

addEventListener('resize', () => {
  walk?.resize();
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
  composer.setSize(innerWidth, innerHeight);
  labelRenderer.setSize(innerWidth, innerHeight);
});

// ---------- smooth camera moves ("fly to") ----------------------------------
// We set where we WANT the camera to be, and each frame it slides a bit closer.
let fly = null;  // { pos: Vector3, target: Vector3 }
let walk = null; // Walk mode (first person), made after the house is loaded
let reality = null; // REALITY layer: people / furniture / dots from the camera pictures (reality.js)
function flyTo(pos, target) { fly = { pos: pos.clone(), target: target.clone() }; }
controls.addEventListener('start', () => { fly = null; });   // user grabbed the mouse: stop flying

// View modes: orbit (free), top (straight down), chase (follow a demo person)
const VIEWS = ['ORBIT', 'TOP', 'CHASE'];
let view = 'ORBIT';
let chaseId = null;
const btnView = document.getElementById('btn-view');
function setView(v) {
  view = v;
  btnView.textContent = 'VIEW: ' + v;
  controls.enabled = v !== 'CHASE';
  if (v === 'TOP') flyTo(TOP_POS, TOP_TARGET);
  if (v === 'ORBIT') flyTo(ORBIT_POS, ORBIT_TARGET);
  if (v === 'CHASE' && !getTracked().has(chaseId)) chaseId = [...getTracked().keys()][0] ?? null;
  renderTrackList(true);
}
btnView.onclick = () => setView(VIEWS[(VIEWS.indexOf(view) + 1) % VIEWS.length]);

function updateChase(dt) {
  const thing = getTracked().get(chaseId);
  if (!thing) { chaseId = [...getTracked().keys()][0] ?? null; return; }
  // Sit behind and above it, like the FSD view behind the car.
  const p = thing.group.position;
  const back = thing.cls === 'car' ? 30 : 16;
  const up = thing.cls === 'car' ? 16 : 11;
  const want = new THREE.Vector3(p.x - Math.cos(thing.heading) * back, up, p.z + Math.sin(thing.heading) * back);
  const k = 1 - Math.exp(-2.5 * dt);
  camera.position.lerp(want, k);
  controls.target.lerp(new THREE.Vector3(p.x, 2, p.z), k * 1.5);
}

// ---------- HUD -------------------------------------------------------------
const $ = (id) => document.getElementById(id);
function setStatus(text) { $('status').textContent = text; }

// The status pill: UNIFI LIVE / MOCK / DEMO / OFFLINE
function updatePill(events) {
  const s = events?.state.status;
  let text = 'OFFLINE', cls = 'offline', note = '';
  if (demoOn) {
    text = 'DEMO'; cls = 'demo'; note = 'pretend people';
    if (s && !s.configured) note = 'UniFi not set up';
    else if (s && !s.connected) note = 'UniFi offline';
  } else if (events && !events.state.up) {
    note = 'server not reachable';
  } else if (s?.mode === 'mock') {
    text = 'MOCK'; cls = 'mock'; note = 'pretend UniFi events';
  } else if (s?.mode === 'unifi' && s.connected) {
    text = 'UNIFI LIVE'; cls = 'live'; note = `${s.matched} cameras linked`;
  } else if (s?.mode === 'unifi') {
    note = s.last_error || 'connecting…';
  } else if (s) {
    note = 'UniFi not set up';
  } else {
    text = 'CONNECTING'; note = '';
  }
  $('mode').textContent = text;
  $('mode').className = 'badge ' + cls;
  setStatus(note);
  if (REMOTE) $('ai-offline').hidden = isLive() && events?.state.up !== false;
  $('btn-demo').textContent = 'DEMO: ' + (demoOn ? 'ON' : 'OFF') + (demoOverride === null ? ' (AUTO)' : '');
}

let labelsOn = true;
$('btn-labels').onclick = () => {
  labelsOn = !labelsOn;
  document.body.classList.toggle('no-labels', !labelsOn);
  $('btn-labels').textContent = 'LABELS: ' + (labelsOn ? 'ON' : 'OFF');
};

// Tracking list for demo people (click = chase that thing). Rebuilt a few times a second.
let lastListKey = '';
function renderTrackList(force = false) {
  const items = [...getTracked().values()].sort((a, b) => a.id - b.id);
  const key = items.map((t) => `${t.id}:${t.cam}:${Math.round(t.conf * 100)}`).join(',') + view + chaseId;
  if (!force && key === lastListKey) return;
  lastListKey = key;
  $('track-box').hidden = items.length === 0;
  const ul = $('track-list');
  ul.innerHTML = '';
  for (const t of items) {
    const li = document.createElement('li');
    const name = { person: 'Person', pet: 'Pet', car: 'Car' }[t.cls] ?? t.cls;
    li.innerHTML = `<span>${name} ${t.id} · ${Math.round(t.conf * 100)}%</span><span class="dim">${t.cam ?? ''}</span>`;
    if (view === 'CHASE' && t.id === chaseId) li.classList.add('active');
    li.onclick = () => { chaseId = t.id; setView('CHASE'); };
    ul.appendChild(li);
  }
}

// ---------- demo on / off ----------------------------------------------------
let stopDemo = null;
let house, cameras, events;
function setDemo(on) {
  if (on === demoOn) return;
  demoOn = on;
  stopDemo?.();
  stopDemo = on ? startDemo(house, cameras, ingestTracks) : null;
  updatePill(events);
}
$('btn-demo').onclick = () => { demoOverride = !demoOn; setDemo(demoOverride); };

// AUTO mode: DEMO when UniFi isn't set up, or has been offline for > 10 s.
function autoDemo() {
  if (demoOverride !== null) return setDemo(demoOverride);
  const st = events.state, s = st.status;
  const streamDownFor = st.up ? 0 : (performance.now() - (st.downSince ?? performance.now())) / 1000;
  let want;
  if (!st.up) want = streamDownFor > AUTO_DEMO_AFTER_S || demoOn;   // server itself unreachable
  else if (!s) want = demoOn;                                        // waiting for the first status
  else if (!s.configured) want = true;
  else if (s.connected) want = false;
  else want = (s.disconnected_for_s ?? 0) > AUTO_DEMO_AFTER_S || demoOn;
  setDemo(want);
}

addEventListener('keydown', (e) => {
  if (e.target?.tagName === 'INPUT' || e.target?.tagName === 'SELECT') return;
  if (walk?.active) return;                       // Walk mode has its own keys (W A S D ... G exits)
  if (e.key === 'g') $('btn-walk').click();
  if (e.key === 'v') btnView.click();
  if (e.key === 'd') $('btn-demo').click();
  if (e.key === 'l') $('btn-labels').click();
});

// ---------- load everything, then go! ---------------------------------------
async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(url + ' -> HTTP ' + r.status);
  return r.json();
}

let camObjs = new Map();
function flyToCamera(cam) {
  if (view === 'CHASE') setView('ORBIT');
  for (const o of camObjs.values()) o.selected = o.cam.id === cam.id;
  $('cam-list').querySelectorAll('li').forEach((x) => x.classList.toggle('active', x.dataset.id === cam.id));
  const [x, y] = cam.position;
  const yaw = THREE.MathUtils.degToRad(cam.yaw_deg);
  const look = toWorld(x + Math.cos(yaw) * cam.range_ft * 0.45, y + Math.sin(yaw) * cam.range_ft * 0.45);
  const back = Math.max(12, cam.range_ft * 0.4);
  const from = toWorld(x - Math.cos(yaw) * back, y - Math.sin(yaw) * back, 22 + cam.range_ft * 0.3);
  flyTo(from, look);
}

// ---------- click a camera on the map -> open its feed panel ----------------
// Each camera gets an invisible, much bigger ball around its icon so it's easy to
// hit with the mouse. Its view wedge (cone) can be clicked too.
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
let feed = null;
let pickables = [];      // meshes the mouse can hit; each has .userData.camId
function addHitAreas() {
  const ball = new THREE.SphereGeometry(3.2, 12, 8);
  const hidden = new THREE.MeshBasicMaterial({ visible: false });
  pickables = [];
  for (const o of camObjs.values()) {
    const hit = new THREE.Mesh(ball, hidden);
    hit.position.copy(o.marker.position);
    hit.userData.camId = o.cam.id;
    hit.userData.isIcon = true;
    o.group.add(hit);
    o.cone.userData.camId = o.cam.id;
    pickables.push(hit, o.cone);
  }
}
function cameraUnderMouse(ev) {
  const r = renderer.domElement.getBoundingClientRect();
  pointer.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObjects(pickables, false);
  if (!hits.length) return null;
  // An icon wins over a cone; otherwise the closest cone (cones overlap a lot outside).
  const hit = hits.find((h) => h.object.userData.isIcon) || hits[0];
  return camObjs.get(hit.object.userData.camId)?.cam ?? null;
}
let downAt = null;
renderer.domElement.addEventListener('pointerdown', (ev) => { downAt = { x: ev.clientX, y: ev.clientY }; });
renderer.domElement.addEventListener('pointerup', (ev) => {
  if (!downAt) return;
  const moved = Math.hypot(ev.clientX - downAt.x, ev.clientY - downAt.y);
  downAt = null;
  if (moved > 5 || !feed) return;          // that was a drag to turn the view, not a click
  const cam = cameraUnderMouse(ev);
  if (cam) feed.open(cam);
});
let hoverTimer = 0;
renderer.domElement.addEventListener('pointermove', (ev) => {
  if (ev.buttons || performance.now() - hoverTimer < 60) return;   // don't raycast on every tiny move
  hoverTimer = performance.now();
  document.body.classList.toggle('cam-hover', !!cameraUnderMouse(ev));
});

// Highlight one camera on the map + in the list (or none).
function selectCamera(cam) {
  for (const o of camObjs.values()) o.selected = !!cam && o.cam.id === cam.id;
  $('cam-list').querySelectorAll('li').forEach((x) => x.classList.toggle('active', !!cam && x.dataset.id === cam.id));
}

// Vercel preview only: a little box to type your home server address.
function setupHomeServerBox(where) {
  const box = $('home-server');
  if (!box || !STATIC) return;
  box.hidden = false;
  $('home-server-input').value = savedBase();
  $('home-server-state').textContent = where.live ? 'connected to ' + apiBase() : 'not found - DEMO mode';
  $('home-server-save').onclick = () => { saveBase($('home-server-input').value); location.reload(); };
}

// v16 REMOTE view (password-locked Vercel page): "REMOTE (no pictures)" badge, + "AI offline" while the
// home server doesn't answer through the proxy (then the page shows the baked house + DEMO people).
function setupRemoteBadges() {
  if (!REMOTE) return;
  const badge = (id, cls, text) => { const b = document.createElement('span'); b.id = id; b.className = 'badge ' + cls; b.textContent = text; return b; };
  const remote = badge('remote-badge', 'demo', 'REMOTE (no pictures)');
  remote.title = 'Only positions and names come through - camera pictures never leave the house';
  const off = badge('ai-offline', 'offline', 'AI offline');
  off.hidden = isLive();
  $('mode').parentElement.append(remote, off);
}

// NO-AI server (HV_NO_AI=1, e.g. a Mac without the AI packages): the AI-only buttons stay visible, greyed out.
// A disabled button ignores .click(), so its key (R C K Y U F) does nothing either.
const AI_BUTTONS = ['btn-reality', 'btn-calib', 'btn-accuracy', 'btn-faces', 'walk-ai', 'walk-aifurn', 'walk-fsr', 'walk-fsr-sharp'];
function markNoAi() {
  document.body.classList.add('no-ai');
  for (const id of AI_BUTTONS) { const b = $(id); if (b) { b.disabled = true; b.title = 'AI off on this computer'; } }
  $('btn-game').hidden = true;                // nothing to pause
}

async function boot() {
  setupHudIconFallbacks();
  const where = await findServer();           // Vercel preview: is MehPC's server reachable?
  setupHomeServerBox(where);
  setupRemoteBadges();
  const noAi = where.live && await getJSON(apiUrl('/api/status')).then((s) => s.no_ai === true, () => false);
  const [houseData, camData, art] = await Promise.all([
    getJSON(houseUrl()), getJSON(camerasUrl()), loadArt()]);
  house = houseData;
  cameras = camData.cameras;

  // Skybox: only if it's really dark, so it doesn't ruin the night-time look.
  if (art.sky && art.sky.image && averageBrightness(art.sky.image) < 0.12) {
    art.sky.mapping = THREE.EquirectangularReflectionMapping;
    scene.background = art.sky;
    scene.backgroundIntensity = 0.6;
  }

  const gridObj = buildGrid(scene);
  const houseGroup = buildHouse(scene, house, art.floor);
  camObjs = buildCameras(scene, cameras, house.rooms);
  initTracks(scene, art.icons);

  // Camera list: click to fly to that camera and light up its view wedge.
  const ul = $('cam-list');
  $('cam-count').textContent = `(${cameras.length})`;
  for (const cam of cameras) {
    const li = document.createElement('li');
    li.dataset.id = cam.id;
    const state = cam.online === true ? 'online' : cam.online === false ? 'offline' : (cam.unifi_id ? 'linked' : 'not linked');
    const name = document.createElement('span');
    name.textContent = cam.name;
    const tag = document.createElement('span');
    tag.className = 'dim cam-state ' + state.replace(' ', '-');
    tag.textContent = state + (cam.position_guessed ? ' · guessed' : '');
    li.append(name, tag);
    li.onclick = () => { flyToCamera(cam); feed.open(cam); };
    ul.appendChild(li);
  }

  // Check the mode when the stream says something changed, and once a second anyway.
  const refreshMode = () => { if (events) { autoDemo(); updatePill(events); } };
  events = startEvents({ scene, cameras, camObjs, listEl: $('event-list'),
                         onPickCamera: (c) => { flyToCamera(c); feed?.open(c); }, onChange: refreshMode });
  addHitAreas();
  // Walk mode: first-person stroll through the 3D house (walk.js). The "map" things get hidden while it runs.
  walk = createWalk({
    renderer, scene, labelRenderer, house, cameras, camObjs, events, getMode: () => events.state.status?.mode ?? 'off',
    mapLayers: [gridObj, houseGroup, ...[...camObjs.values()].map((o) => o.group)],
    onEnter: () => { feed?.close(); controls.enabled = false; },
    onExit: () => { controls.enabled = view !== 'CHASE'; },
  });
  // mode from the server: 'unifi' | 'mock' | 'off' (off = no pictures, DEMO only)
  feed = startFeed({ getMode: () => events.state.status?.mode ?? 'off',
                     getTracks: () => events.tracks, onSelect: selectCamera,
                     getPeople: () => reality?.people() || [],        // named people -> "Seen: Name (camera)"
                     cameraName: (id) => cameras.find((c) => c.id === id)?.name || id });
  if (demoOverride !== null) setDemo(demoOverride);
  updatePill(events);
  // ?cam=<id> opens that camera's feed straight away (handy for screenshots)
  const startCam = cameras.find((c) => c.id === params.get('cam'));
  if (startCam) setTimeout(() => feed.open(startCam), 1500);
  setInterval(refreshMode, 1000);

  window.__hvGame = startGameMode();      // GAME MODE (M): server pauses its AI while a game runs
  reality = startReality({ scene, cameras, walk, getMode: () => events.state.status?.mode ?? 'off' });
  window.__hvReality = reality;          // test hook (screenshots)
  startFaces({ cameraName: (id) => cameras.find((c) => c.id === id)?.name || id });   // FACES panel (N)
  if (params.get('look') === 'reality') reality.setLook('REALITY');
  if (params.get('dots') === '1') reality.setClouds(true);
  if (params.get('calib')) setTimeout(() => reality.openCalib(params.get('calib')), 1500);
  // AI REALISM (Y) + AI FURNITURE (U) in Walk mode: diffusion model on this PC (realism.js)
  // Test hook (page_check.js): the 3D humans, live (reality) + demo
  window.__hvHumans = {
    figures: () => [...(reality.humans?.figures() || []).map((f) => ({ ...f, src: 'live' })), ...(getDemoHumans()?.figures() || []).map((f) => ({ ...f, src: 'demo' }))],
    ready: () => reality.humans.ready(),
    inject: (list) => reality.humans.sync(list),
  };
  const realismUi = startRealism({ walk, canvas: renderer.domElement, reality });
  window.__hvRealism = realismUi;
  if (noAi) markNoAi();

  // ?walk=1 starts in Walk mode (&room=KITCHEN picks the room, &yaw=90 the direction)
  if (params.get('walk')) walk.enter({ room: params.get('room') || undefined, yaw: params.has('yaw') ? +params.get('yaw') : undefined });

  // ?view=top or ?view=chase starts in that view (handy for screenshots)
  const startView = (params.get('view') || '').toUpperCase();
  if (VIEWS.includes(startView)) {
    if (startView === 'CHASE') setTimeout(() => setView('CHASE'), 300);   // wait for a track to exist
    else setView(startView);
  }
  requestAnimationFrame(loop);
}

// ---------- the loop: runs every frame ---------------------------------------
let lastTime = performance.now();
let frames = 0, fpsTimer = 0, hudTimer = 0;
function loop() {
  requestAnimationFrame(loop);
  const now = performance.now();
  const dt = Math.min((now - lastTime) / 1000, 0.1);   // seconds since last frame
  lastTime = now;

  updateTracks(dt);
  events.update(dt);
  updateCameraGlow(camObjs, dt);
  events.renderList(dt);
  reality?.update(dt);
  if (walk?.active) {
    walk.render(dt);          // Walk mode draws the whole frame by itself
  } else {
  if (view === 'CHASE') updateChase(dt);
  else if (fly) {
    const k = 1 - Math.exp(-3 * dt);
    camera.position.lerp(fly.pos, k);
    controls.target.lerp(fly.target, k);
    if (camera.position.distanceTo(fly.pos) < 0.3) fly = null;
  }
  controls.update();
  if (view === 'CHASE') camera.lookAt(controls.target);

  composer.render();
  labelRenderer.render(scene, camera);
  }

  // HUD: FPS once a second, counts + list a few times a second
  frames++; fpsTimer += dt; hudTimer += dt;
  if (fpsTimer >= 1) { $('fps').textContent = Math.round(frames / fpsTimer); frames = 0; fpsTimer = 0; }
  if (hudTimer >= 0.25) {
    hudTimer = 0;
    const c = countByClass(), e = events.counts();      // demo people + live detections
    $('n-person').textContent = c.person + e.person;
    $('n-pet').textContent = c.pet + e.animal;
    $('n-car').textContent = c.car + e.vehicle;
    renderTrackList();
  }

  // Test hook: a headless screenshot tool can wait for window.__HV_READY === true.
  // (In demo mode we wait until the demo people have finished fading in.)
  if (!window.__HV_READY && (!demoOn || [...getTracked().values()].some((t) => t.fade > 0.95))) {
    window.__HV_READY = true;
  }
}

boot().catch((err) => {
  console.error(err);
  setStatus('error: ' + err.message);
});
