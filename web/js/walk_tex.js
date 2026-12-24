// walk_tex.js - makes the floor / wall / roof pictures for Walk mode out of thin air.
//
// Nothing is downloaded: every texture is drawn on a small canvas with noise.
// Each material gets a colour map, a normal map (little bumps) and a roughness map,
// so the light and the reflections look real (PBR = "physically based rendering").
// Textures are 512 x 512 and are made once, the first time you walk.
import * as THREE from 'three';

const N = 512;

// Small deterministic random numbers, so the house looks the same every time.
function rng(seed) {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
}

// Value noise (smooth blobs). Returns a function (x, y) -> 0..1 that tiles every `period` cells.
function valueNoise(seed, period) {
  const r = rng(seed), g = new Float32Array(period * period);
  for (let i = 0; i < g.length; i++) g[i] = r();
  const at = (x, y) => g[((y % period) + period) % period * period + ((x % period) + period) % period];
  return (x, y) => {
    const xi = Math.floor(x), yi = Math.floor(y), xf = x - xi, yf = y - yi;
    const u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf);
    return (at(xi, yi) * (1 - u) + at(xi + 1, yi) * u) * (1 - v) + (at(xi, yi + 1) * (1 - u) + at(xi + 1, yi + 1) * u) * v;
  };
}
// Several noises on top of each other (bigger blobs + finer detail). Tiles seamlessly.
function fbm(seed, base, octaves) {
  const ns = [];
  for (let o = 0; o < octaves; o++) ns.push(valueNoise(seed + o * 101, base << o));
  return (u, v) => {            // u, v in 0..1
    let sum = 0, amp = 1, tot = 0;
    for (let o = 0; o < octaves; o++) { sum += ns[o](u * (base << o), v * (base << o)) * amp; tot += amp; amp *= 0.5; }
    return sum / tot;
  };
}

// A "maker" gets (x, y) in 0..1 and returns { rgb:[0..1 x3], h: height 0..1, rough: 0..1 }.
function bake(maker, bump = 2.2) {
  const col = new Uint8ClampedArray(N * N * 4), rou = new Uint8ClampedArray(N * N * 4);
  const hgt = new Float32Array(N * N);
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const s = maker(x / N, y / N), i = (y * N + x) * 4;
      col[i] = s.rgb[0] * 255; col[i + 1] = s.rgb[1] * 255; col[i + 2] = s.rgb[2] * 255; col[i + 3] = 255;
      const rv = s.rough * 255;
      rou[i] = 255; rou[i + 1] = rv; rou[i + 2] = 0; rou[i + 3] = 255;   // three.js reads roughness from the GREEN channel
      hgt[y * N + x] = s.h;
    }
  }
  const nor = new Uint8ClampedArray(N * N * 4);
  const H = (x, y) => hgt[((y + N) % N) * N + ((x + N) % N)];
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      const dx = (H(x + 1, y) - H(x - 1, y)) * bump, dy = (H(x, y + 1) - H(x, y - 1)) * bump;
      const l = Math.hypot(dx, dy, 1), i = (y * N + x) * 4;
      nor[i] = (-dx / l * 0.5 + 0.5) * 255; nor[i + 1] = (dy / l * 0.5 + 0.5) * 255; nor[i + 2] = (1 / l * 0.5 + 0.5) * 255; nor[i + 3] = 255;
    }
  }
  const tex = (data, srgb) => {
    const t = new THREE.DataTexture(data, N, N, THREE.RGBAFormat);
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.magFilter = THREE.LinearFilter;
    t.minFilter = THREE.LinearMipmapLinearFilter;
    t.generateMipmaps = true;
    t.anisotropy = 8;
    t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    t.needsUpdate = true;
    return t;
  };
  return { map: tex(col, true), normalMap: tex(nor, false), roughnessMap: tex(rou, false) };
}

const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
const lin = (c) => c.map((v) => v / 255);

// ---- the materials' pictures ------------------------------------------------

// Wood planks: 6 planks across the 4 ft tile (8 inches each), each with its own colour and grain.
function wood() {
  const n1 = fbm(7, 4, 3), grainN = valueNoise(11, 64);
  const dark = lin([108, 72, 44]), light = lin([176, 126, 78]);
  const rows = 6, plankLen = 0.5;
  const rnd = rng(5), tone = [], shift = [];
  for (let r = 0; r < rows * 2; r++) { tone.push(rnd()); shift.push(rnd()); }
  return bake((u, v) => {
    const row = Math.floor(v * rows), vv = v * rows - row;
    const half = Math.floor((u + shift[row] * 1) / plankLen) % 2;
    const id = row * 2 + half;
    const t = 0.25 + tone[id % tone.length] * 0.6;
    const grain = grainN(u * 6 + id * 3.1, v * 90) * 0.5 + n1(u, v) * 0.5;
    let rgb = mix(dark, light, Math.min(1, t * 0.7 + grain * 0.5));
    const seamV = Math.min(vv, 1 - vv) < 0.02 ? 0.35 : 1;
    const ub = ((u + shift[row]) / plankLen) % 1;
    const seamU = Math.min(ub, 1 - ub) < 0.006 ? 0.4 : 1;
    const seam = seamV * seamU;
    rgb = rgb.map((c) => c * (0.85 + 0.15 * seam) * (seam < 1 ? 0.5 : 1));
    return { rgb, h: seam < 1 ? 0 : 0.5 + grain * 0.12, rough: 0.5 + grain * 0.15 };
  }, 1.4);
}

// Square tiles with grout lines (2 x 2 ft tiles).
function tiles() {
  const speck = fbm(3, 8, 4), fine = valueNoise(9, 128);
  const base = lin([214, 210, 202]);
  return bake((u, v) => {
    const k = 2, tu = u * k, tv = v * k;
    const fu = tu - Math.floor(tu), fv = tv - Math.floor(tv);
    const edge = Math.min(fu, 1 - fu, fv, 1 - fv);
    const grout = edge < 0.012;
    const id = Math.floor(tu) * 7 + Math.floor(tv) * 13;
    const sh = ((id * 2654435761) >>> 0) / 4294967296;
    const mott = speck(u, v) * 0.18 + fine(u * 128, v * 128) * 0.05;
    const rgb = grout ? lin([120, 118, 112]) : base.map((c) => c * (0.9 + sh * 0.08 + mott));
    return { rgb, h: grout ? 0 : 0.6, rough: grout ? 0.9 : 0.18 + mott * 0.4 };
  }, 3);
}

// Concrete (garage, patios).
function concrete() {
  const a = fbm(21, 4, 5), f = valueNoise(23, 128);
  return bake((u, v) => {
    const g = a(u, v), s = f(u * 128, v * 128);
    const c = 0.46 + g * 0.18 + s * 0.05;
    const crack = Math.abs(((u * 2) % 1) - 0.5) < 0.004 || Math.abs(((v * 2) % 1) - 0.5) < 0.004;
    return { rgb: [c, c * 0.99, c * 0.96].map((x) => crack ? x * 0.55 : x), h: g * 0.5 + s * 0.2 - (crack ? 0.3 : 0), rough: 0.8 };
  }, 1.6);
}

// Painted plaster (walls, ceilings): almost flat, with a tiny "orange peel" bump.
function plaster() {
  const a = fbm(31, 8, 4), f = valueNoise(33, 192);
  return bake((u, v) => {
    const g = a(u, v), s = f(u * 192, v * 192);
    const c = 0.74 + g * 0.05 + s * 0.02;
    return { rgb: [c, c * 0.97, c * 0.90], h: g * 0.4 + s * 0.6, rough: 0.82 + s * 0.1 };
  }, 0.6);
}

// Roof (dark shingles, only seen from outside / above).
function roof() {
  const a = fbm(41, 8, 4);
  return bake((u, v) => {
    const row = Math.floor(v * 24), vv = v * 24 - row;
    const sh = ((row * 40503 + Math.floor((u + (row % 2) * 0.5) * 12) * 9973) >>> 0) % 100 / 100;
    const c = 0.16 + a(u, v) * 0.1 + sh * 0.05 - (vv < 0.08 ? 0.07 : 0);
    return { rgb: [c, c * 0.98, c * 0.95], h: vv < 0.08 ? 0 : 0.5 + sh * 0.2, rough: 0.9 };
  }, 2);
}

// Lawn.
function grass() {
  const a = fbm(51, 8, 5), f = valueNoise(53, 256);
  return bake((u, v) => {
    const g = a(u, v), s = f(u * 256, v * 256);
    return { rgb: [0.1 + g * 0.1 + s * 0.04, 0.2 + g * 0.18 + s * 0.08, 0.07 + g * 0.05], h: s, rough: 0.95 };
  }, 2.5);
}

// Make everything once and hand out PBR materials.
let cache = null;
export function makeMaterials(maxAniso = 8) {
  if (cache) return cache;
  const defs = { wood: wood(), tile: tiles(), concrete: concrete(), plaster: plaster(), roof: roof(), grass: grass() };
  const out = {};
  const mk = (name, extra, repeatFt) => {
    const d = defs[name];
    for (const t of Object.values(d)) t.anisotropy = maxAniso;
    out[name] = new THREE.MeshPhysicalMaterial({
      map: d.map, normalMap: d.normalMap, roughnessMap: d.roughnessMap, roughness: 1, metalness: 0,
      normalScale: new THREE.Vector2(1, 1), ...extra });
    out[name].userData.tileFt = repeatFt;       // one picture covers this many feet
  };
  mk('wood', { clearcoat: 0.35, clearcoatRoughness: 0.35 }, 4);
  mk('tile', { clearcoat: 0.6, clearcoatRoughness: 0.08 }, 4);   // shiny tiles: reflections
  mk('concrete', {}, 8);
  out.concrete.normalScale.set(0.6, 0.6);
  mk('plaster', {}, 6);
  out.plaster.normalScale.set(0.22, 0.22);
  mk('roof', {}, 12);
  mk('grass', {}, 10);
  cache = out;
  return out;
}
