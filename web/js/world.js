// world.js - builds the static stuff: grid floor, rooms, glowing walls, door marks, cameras.
//
// COORDINATES: house.json uses feet with x = east, y = south (like a paper plan).
// In 3D, three.js uses y = UP, so plan (x, y) becomes world (x, 0, y), shifted so
// the middle of the house sits at the origin. Use toWorld() for that.
import * as THREE from 'three';
import { CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';

// Real walls are 9 ft tall, but FSD draws LOW walls so you can see inside.
// So we draw them at 40% of the real height (9 ft -> 3.6 ft).
const WALL_SCALE = 0.4;
export let WALL_HEIGHT = 3.6;        // feet, set from house.wall_height_ft in buildHouse()
const TILE_FT = 4;                   // floor tiles are 4 ft squares
const BLUE = new THREE.Color(0x3fa9ff);
const ICE = new THREE.Color(0xcfe9ff);

let offsetX = 0, offsetY = 0;        // set from the house size in buildHouse()

export function toWorld(x, y, h = 0) {
  return new THREE.Vector3(x - offsetX, h, y - offsetY);
}

// ---------------------------------------------------------------------------
// Ground grid - subtle, fades away with the fog.
export function buildGrid(scene) {
  const grid = new THREE.GridHelper(800, 160, 0x0f3352, 0x0a1d30);
  grid.position.y = -0.05;
  grid.material.transparent = true;
  grid.material.opacity = 0.45;
  scene.add(grid);
  return grid;
}

// ---------------------------------------------------------------------------
// Wall shader: see-through blue that gets brighter near the top edge.
// Additive blending = overlapping glow adds up like light does.
function wallMaterial() {
  return new THREE.ShaderMaterial({
    uniforms: { uColor: { value: BLUE } },
    vertexShader: `varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }`,
    fragmentShader: `
      uniform vec3 uColor; varying vec2 vUv;
      void main(){
        float a = 0.02 + 0.24 * pow(vUv.y, 5.0);  // faint at bottom, glowy at top
        gl_FragColor = vec4(uColor * a, 1.0);
      }`,
    transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending,
  });
}

// All ~420 wall lines become ONE mesh (one thin upright strip per line).
// One big mesh is MUCH faster than 420 small ones.
function wallMesh(lines, height) {
  const pos = [], uv = [], index = [];
  for (const [x1, y1, x2, y2] of lines) {
    if (Math.hypot(x2 - x1, y2 - y1) < 0.01) continue;      // skip zero-length lines
    const i = pos.length / 3;
    const a = toWorld(x1, y1), b = toWorld(x2, y2);
    pos.push(a.x, 0, a.z, b.x, 0, b.z, b.x, height, b.z, a.x, height, a.z);
    uv.push(0, 0, 1, 0, 1, 1, 0, 1);                         // uv.y: 0 = floor, 1 = top
    index.push(i, i + 1, i + 2, i, i + 2, i + 3);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  geo.setIndex(index);
  return new THREE.Mesh(geo, wallMaterial());
}

// A faint tile pattern drawn on a little canvas (used when there's no generated floor picture).
function tileTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const g = c.getContext('2d');
  g.fillStyle = '#0a1520';
  g.fillRect(0, 0, 64, 64);
  g.strokeStyle = '#16314a';
  g.lineWidth = 2;
  g.strokeRect(1, 1, 62, 62);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function makeLabel(text, className, small = '') {
  const div = document.createElement('div');
  div.className = className;
  div.textContent = text;
  if (small) {
    const s = document.createElement('span');
    s.className = 'size';
    s.textContent = small;
    div.appendChild(s);
  }
  return new CSS2DObject(div);
}

// ---------------------------------------------------------------------------
export function buildHouse(scene, house, floorTex) {
  // Centre the house on the origin (use the outline, or the rooms if there's no outline).
  const pts = house.footprint?.length ? house.footprint
    : house.rooms.flatMap((r) => [[r.x, r.y], [r.x + r.w, r.y + r.h]]);
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  offsetX = (Math.min(...xs) + Math.max(...xs)) / 2;
  offsetY = (Math.min(...ys) + Math.max(...ys)) / 2;
  WALL_HEIGHT = (house.wall_height_ft || 9) * WALL_SCALE;

  const group = new THREE.Group();

  // Floors: one flat tiled plane per room, a faint outline, and the room's name.
  const tiles = floorTex || tileTexture();
  tiles.wrapS = tiles.wrapT = THREE.RepeatWrapping;
  const outlinePts = [];
  for (const r of house.rooms) {
    const t = tiles.clone();
    t.needsUpdate = true;
    const tile = floorTex ? 16 : TILE_FT;               // generated picture: one every 16 ft
    t.repeat.set(r.w / tile, r.h / tile);
    const mat = new THREE.MeshBasicMaterial({ map: t, color: floorTex ? 0x3a4f66 : 0xffffff,
      transparent: true, opacity: r.name === 'GARAGE' ? 0.45 : 0.6, depthWrite: false });
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(r.w, r.h), mat);
    floor.rotation.x = -Math.PI / 2;
    floor.position.copy(toWorld(r.x + r.w / 2, r.y + r.h / 2, 0.01));
    group.add(floor);

    const c = [[r.x, r.y], [r.x + r.w, r.y], [r.x + r.w, r.y + r.h], [r.x, r.y + r.h]];
    for (let i = 0; i < 4; i++) {
      const [a, b] = [c[i], c[(i + 1) % 4]];
      outlinePts.push(toWorld(a[0], a[1], 0.02), toWorld(b[0], b[1], 0.02));
    }

    const label = makeLabel(r.name, 'room-label', r.size_label || '');
    label.position.copy(toWorld(r.x + r.w / 2, r.y + r.h / 2, 0.2));
    group.add(label);
  }
  group.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(outlinePts),
    new THREE.LineBasicMaterial({ color: 0x123049, transparent: true, opacity: 0.7 })));

  // Walls: the exact wall lines from the plan, as thin glowing strips,
  // with a bright line along the top and a faint one at the floor.
  const lines = house.wall_lines || [];
  group.add(wallMesh(lines, WALL_HEIGHT));
  const topPts = [], basePts = [];
  for (const [x1, y1, x2, y2] of lines) {
    topPts.push(toWorld(x1, y1, WALL_HEIGHT), toWorld(x2, y2, WALL_HEIGHT));
    basePts.push(toWorld(x1, y1, 0.03), toWorld(x2, y2, 0.03));
  }
  group.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(topPts),
    new THREE.LineBasicMaterial({ color: ICE, transparent: true, opacity: 0.8 })));
  group.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(basePts),
    new THREE.LineBasicMaterial({ color: 0x1d5c8f })));

  // Outer footprint: a soft blue outline on the ground around the house.
  if (house.footprint?.length) {
    const fp = house.footprint.map(([x, y]) => toWorld(x, y, 0.04));
    fp.push(fp[0].clone());
    group.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(fp),
      new THREE.LineBasicMaterial({ color: 0x2f7fd0 })));
  }

  // Doors: a tiny glowing ring on the floor at each door tag.
  // (house.json lists some tags twice, so we skip exact duplicates.)
  const seen = new Set();
  const doors = (house.doors || []).filter((d) => {
    const k = `${d.tag}|${d.x}|${d.y}`;
    if (seen.has(k)) return false;
    seen.add(k);
    return true;
  });
  if (doors.length) {
    const ring = new THREE.RingGeometry(0.45, 0.7, 20);
    ring.rotateX(-Math.PI / 2);
    const doorMarks = new THREE.InstancedMesh(ring, new THREE.MeshBasicMaterial({
      color: 0x6fd3ff, transparent: true, opacity: 0.55, blending: THREE.AdditiveBlending, depthWrite: false,
    }), doors.length);
    const m = new THREE.Matrix4();
    doors.forEach((d, i) => doorMarks.setMatrixAt(i, m.makeTranslation(toWorld(d.x, d.y, 0.06))));
    group.add(doorMarks);
  }

  scene.add(group);
  return group;
}

// ---------------------------------------------------------------------------
// Cameras: a glowing marker + a see-through wedge on the floor showing what it sees.
function coneMaterial() {
  return new THREE.ShaderMaterial({
    uniforms: { uColor: { value: BLUE.clone() }, uRange: { value: 20 }, uBoost: { value: 1 },
                uClip: { value: new THREE.Vector4(-1e9, -1e9, 1e9, 1e9) } },   // minX, minZ, maxX, maxZ
    vertexShader: `
      varying vec3 vPos; varying vec2 vWorld;
      void main(){
        vPos = position;
        vWorld = (modelMatrix * vec4(position, 1.0)).xz;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0);
      }`,
    fragmentShader: `
      uniform vec3 uColor; uniform float uRange; uniform float uBoost; uniform vec4 uClip;
      varying vec3 vPos; varying vec2 vWorld;
      void main(){
        // indoor cameras can't see through walls: only draw inside the camera's own room
        if (vWorld.x < uClip.x || vWorld.y < uClip.y || vWorld.x > uClip.z || vWorld.y > uClip.w) discard;
        float d = length(vPos.xy) / uRange;          // 0 at camera, 1 at max range
        float a = (1.0 - d) * 0.08 * uBoost;         // fades out with distance
        gl_FragColor = vec4(uColor * a, 1.0);
      }`,
    transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending,
  });
}

// Is plan point (x, y) inside room r?
export const inRoom = (r, x, y) => x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h;

export function buildCameras(scene, cameras, rooms = []) {
  const out = new Map();   // id -> { cam, group, cone, marker, room, selected, glow, ... }
  for (const cam of cameras) {
    const [x, y, z] = cam.position;
    const group = new THREE.Group();
    const yaw = THREE.MathUtils.degToRad(cam.yaw_deg);
    const fov = THREE.MathUtils.degToRad(cam.fov_deg);

    // Wedge: a slice of a circle. Rotating +90deg about X lays it flat so that
    // circle angle == yaw (0 = east, 90 = south), same as cameras.json.
    const mat = coneMaterial();
    mat.uniforms.uRange.value = cam.range_ft;
    const room = cam.room === 'OUTSIDE' ? null : rooms.find((r) => r.name === cam.room);
    if (room) {
      const a = toWorld(room.x, room.y), b = toWorld(room.x + room.w, room.y + room.h);
      mat.uniforms.uClip.value.set(a.x, a.z, b.x, b.z);
    }
    const cone = new THREE.Mesh(new THREE.CircleGeometry(cam.range_ft, 40, yaw - fov / 2, fov), mat);
    cone.rotation.x = Math.PI / 2;
    cone.position.copy(toWorld(x, y, 0.05));
    group.add(cone);

    // Edge lines of the wedge. Indoors they stop at the room's wall
    // (we walk out along the line until we leave the room).
    const p0 = toWorld(x, y, 0.06);
    const edge = (a) => {
      let d = 0;
      while (d < cam.range_ft && (!room || inRoom(room, x + Math.cos(a) * (d + 0.25), y + Math.sin(a) * (d + 0.25)))) d += 0.25;
      return toWorld(x + Math.cos(a) * d, y + Math.sin(a) * d, 0.06);
    };
    const edgeMat = new THREE.LineBasicMaterial({ color: 0x2b6ea8, transparent: true, opacity: 0.6 });
    group.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(
      [p0, edge(yaw - fov / 2), p0, edge(yaw + fov / 2)]), edgeMat));

    // Marker: small glowing diamond up on the wall + a pole down to the floor
    const markerMat = new THREE.MeshBasicMaterial({ color: 0x3f8fd6 });
    const marker = new THREE.Mesh(new THREE.OctahedronGeometry(0.7), markerMat);
    marker.position.copy(toWorld(x, y, z));
    group.add(marker);
    group.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([toWorld(x, y, 0), toWorld(x, y, z)]),
      new THREE.LineBasicMaterial({ color: 0x2b6ea8 })));

    const label = makeLabel('◉ ' + cam.name, 'cam-label' + (cam.online === false ? ' offline' : ''));
    label.position.copy(toWorld(x, y, z + 1.4));
    group.add(label);

    scene.add(group);
    out.set(cam.id, {
      cam, group, cone, marker, markerMat, edgeMat, room,
      selected: false,            // clicked in the camera list
      detect: 0,                  // set by events.js: 1 while something is detected
      detectColor: new THREE.Color(0xffffff),
      glow: 0,                    // smoothed version of detect
    });
  }
  return out;
}

// Called every frame: cones glow brighter (and take the detection's colour)
// while their camera sees something, and when selected in the list.
const tmpColor = new THREE.Color();
export function updateCameraGlow(camObjs, dt) {
  const k = 1 - Math.exp(-6 * dt);
  for (const o of camObjs.values()) {
    o.glow += (o.detect - o.glow) * k;
    const u = o.cone.material.uniforms;
    u.uBoost.value = 1 + (o.selected ? 1.6 : 0) + o.glow * 3.2;
    u.uColor.value.copy(BLUE).lerp(o.detectColor, o.glow * 0.85);
    o.markerMat.color.copy(tmpColor.set(0x3f8fd6).lerp(o.detectColor, o.glow));
    o.edgeMat.opacity = 0.6 + o.glow * 0.4;
    o.marker.scale.setScalar(1 + o.glow * 0.5);
  }
}

// Which camera can see plan point (x, y)? Returns the closest one that has it in its
// wedge (and in its room - or outside, for outdoor cameras), or the nearest camera
// if none do. Used by the demo simulator.
export function bestCamera(cameras, x, y, rooms = []) {
  const indoors = rooms.some((r) => inRoom(r, x, y));
  let best = null, bestD = Infinity, nearest = null, nearestD = Infinity;
  for (const c of cameras) {
    const room = rooms.find((r) => r.name === c.room);
    const dx = x - c.position[0], dy = y - c.position[1];
    const d = Math.hypot(dx, dy);
    const sameRoom = c.room === 'OUTSIDE' ? !indoors : (!room || inRoom(room, x, y));
    const fallbackD = d + (sameRoom ? 0 : 1000);   // prefer a camera in the same room
    if (fallbackD < nearestD) { nearestD = fallbackD; nearest = c; }
    let diff = Math.atan2(dy, dx) * 180 / Math.PI - c.yaw_deg;
    diff = ((diff + 540) % 360) - 180;          // wrap to -180..180
    const seen = d <= c.range_ft && Math.abs(diff) <= c.fov_deg / 2 && sameRoom;
    if (seen && d < bestD) { bestD = d; best = c; }
  }
  return (best || nearest)?.id ?? null;
}
