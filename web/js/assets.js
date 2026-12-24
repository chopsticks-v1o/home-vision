// assets.js - loads the OPTIONAL generated art from assets/generated/.
// Another program makes these pictures. We first ask the server which ones
// exist (/api/assets), and only load those - so a missing picture never shows
// up as a red 404 in the browser console. Missing -> null -> plain fallback.
import * as THREE from 'three';

const loader = new THREE.TextureLoader();
const BASE = '/assets/generated/';

// Ask the server once which generated files exist. Shared by everyone below.
// If the request fails for any reason we just pretend the folder is empty.
let present = null;
function generatedFiles() {
  // On the Vercel preview there is no art folder - just use the plain look.
  if (window.HV_STATIC || window.HV_REMOTE) present ??= Promise.resolve(new Set());   // remote view: no generated pictures
  present ??= fetch('/api/assets')
    .then((r) => (r.ok ? r.json() : { generated: [] }))
    .then((d) => new Set(d.generated || []))
    .catch(() => new Set());
  return present;
}

// Promise -> THREE.Texture, or null if the file isn't there (yet).
export async function loadOptionalTexture(file) {
  if (!(await generatedFiles()).has(file)) return null;   // not made yet - don't even ask
  return new Promise((resolve) => {
    loader.load(BASE + file,
      (tex) => { tex.colorSpace = THREE.SRGBColorSpace; resolve(tex); },
      undefined,
      () => resolve(null));   // broken image -> null, no crash
  });
}

// How bright is a picture? 0 = black, 1 = white. Used to decide if the skybox
// is dark enough to keep the "night-time FSD" look.
export function averageBrightness(image) {
  const c = document.createElement('canvas');
  c.width = c.height = 32;                 // tiny copy is enough to average
  const g = c.getContext('2d');
  g.drawImage(image, 0, 0, 32, 32);
  const px = g.getImageData(0, 0, 32, 32).data;
  let sum = 0;
  for (let i = 0; i < px.length; i += 4) sum += (0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2]) / 255;
  return sum / (px.length / 4);
}

// Load all the optional art at once. Each entry is a texture or null.
export async function loadArt() {
  const [floor, sky, person, pet, car] = await Promise.all([
    loadOptionalTexture('floor_tex.png'),
    loadOptionalTexture('skybox.png'),
    loadOptionalTexture('icon_person.png'),
    loadOptionalTexture('icon_pet.png'),
    loadOptionalTexture('icon_car.png'),
  ]);
  return { floor, sky, icons: { person, pet, car } };
}

// HUD <img> icons (in index.html they have data-src, not src, so the browser
// doesn't fetch them by itself). If the PNG exists we show it; otherwise we
// swap in a glowing text symbol.
export async function setupHudIconFallbacks() {
  const glyph = { person: '●', pet: '◆', car: '■' };
  const files = await generatedFiles();
  document.querySelectorAll('img[data-fallback]').forEach((img) => {
    const swap = () => {
      const span = document.createElement('span');
      span.className = 'glyph';
      span.textContent = glyph[img.dataset.fallback] || '●';
      img.replaceWith(span);
    };
    if (!files.has(img.dataset.src)) return swap();
    img.addEventListener('error', swap, { once: true });   // listed but broken -> still fall back
    img.src = BASE + img.dataset.src;
  });
}
