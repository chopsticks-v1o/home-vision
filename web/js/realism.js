// realism.js - AI REALISM (v7): a small diffusion model on this PC repaints the Walk-mode view
// so it looks like a real photo (FSD 15 "reality view" style), plus AI FURNITURE textures.
//
//  * Y (or the AI button) = on/off. v15: ON by default when you enter Walk mode on a PC with the AI (your Y choice is
//    remembered; ?ai=0 skips it; game mode still pauses it). Turning it on loads the model on the GPU,
//    turning it off frees the GPU memory again.
//  * When you stand still (or every ~1.5 s) we grab the frame we just drew, send it to
//    server.py (this PC only), and cross-fade the repainted picture over the 3D view.
//    Move and it fades back to the live 3D view until the next repaint.
//  * Click the AI badge to pick how strong the repaint is: LOW (close to the 3D) / MED / HIGH.
//  * U (or AI FURN) = the same model turns each piece of furniture's camera crop into a
//    realistic texture for its 3D block.
//  * F (or FSR 4K) = AMD FidelityFX FSR 1 (EASU upscale + RCAS sharpen, see fsr.js) scales the
//    repainted picture up to 3840x2160 (or your screen's size if smaller) in a WebGL shader.
//    [ and ] change the sharpness. (FSR 2-4 need game-engine motion vectors, so they can't run here.)
//  The frames can include camera dots, so they're treated like footage: memory only, never saved.
import * as THREE from 'three';
import { apiUrl, isLive, REMOTE } from './api.js';
import { gamePaused } from './gamemode.js';
import { createFsr, fsrTargetSize } from './fsr.js';

const LEVELS = ['low', 'med', 'high'];
const STILL_MS = 250, REFRESH_MS = 1500;

export function startRealism({ walk, canvas, reality }) {
  const $ = (id) => document.getElementById(id);
  const btn = $('walk-ai'), fbtn = $('walk-aifurn'), badge = $('ai-badge'), ffsr = $('walk-fsr'), sharp = $('walk-fsr-sharp');
  // two pictures so a new repaint cross-fades over the old one
  const slots = [0, 1].map(() => {
    const im = document.createElement('img');
    im.className = 'ai-overlay'; im.alt = ''; im.decoding = 'async';
    canvas.after(im);
    return { img: im, cv: null, fsr: null, useFsr: false,
             cur() { return this.useFsr ? this.cv : this.img; },
             show() { this.cur().classList.add('show'); },
             hide() { this.img.classList.remove('show'); this.cv?.classList.remove('show'); } };
  });
  let front = 0;
  const st = { on: false, furn: false, cfg: null, busy: false, grab: false, shotPose: null, lastPose: null,
               stillSince: 0, lastSent: 0, level: localStorage.getItem('hv_ai_level') || 'med', ms: null, err: null,
               fsr: localStorage.getItem('hv_fsr') !== '0', sharp: +(localStorage.getItem('hv_fsr_sharp') ?? 0.9), fsrSize: null, fsrErr: null };
  const off = document.createElement('canvas');
  const octx = off.getContext('2d');

  const pose = () => { const s = walk.state; return [s.x, s.z, s.yaw, s.pitch]; };
  const same = (a, b) => a && b && Math.abs(a[0] - b[0]) < 0.08 && Math.abs(a[1] - b[1]) < 0.08 &&
    Math.abs(a[2] - b[2]) < 0.006 && Math.abs(a[3] - b[3]) < 0.006;

  async function post(path, body = {}) {
    const r = await fetch(apiUrl(path), { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    return r.json().catch(() => ({}));
  }
  async function status() {
    try { st.cfg = await (await fetch(apiUrl('/api/realism'), { cache: 'no-store' })).json(); } catch { st.cfg = null; }
    return st.cfg;
  }

  function showBadge() {
    badge.hidden = !(st.on || st.furn) || !walk.active;
    const c = st.cfg;
    let t = 'AI ';
    if (!c || c.state === 'loading') t += '· loading the model…';
    else if (c.state === 'error') t += '· ' + (c.error || 'error');
    else if (c.state === 'paused' || gamePaused()) t += '· game mode: AI paused';
    else if (st.on) t += `· ${c.model_short || 'model'} · ${st.ms != null ? (st.ms / 1000).toFixed(2) + ' s' : '…'} · ${st.level.toUpperCase()}` +
      (st.fsr ? (st.fsrSize ? ` · FSR ${st.fsrSize[0] >= 3840 ? '4K' : st.fsrSize[0] + '×' + st.fsrSize[1]}` : ' · FSR') : '') + (st.fsrErr ? ' · ' + st.fsrErr : '') + (st.err ? ' · ' + st.err : '');
    else t += '· furniture only';
    if (st.furn && c?.state === 'ready') t += ` · furn ${c.furniture_textures ?? 0}`;
    badge.textContent = t;
    btn.textContent = 'AI: ' + (st.on ? 'ON' : 'OFF');
    fbtn.textContent = 'AI FURN: ' + (st.furn ? 'ON' : 'OFF');
    ffsr.textContent = 'FSR 4K: ' + (st.fsr ? 'ON' : 'OFF'); ffsr.classList.toggle('on', st.fsr);
    sharp.hidden = !st.fsr;
    btn.classList.toggle('on', st.on); fbtn.classList.toggle('on', st.furn);
  }
  function hideOverlay() { for (const sl of slots) sl.hide(); }
  // put one repainted picture on screen: through FSR (EASU+RCAS up to 4K) when it's on, else as is
  function paint(slot) {
    slot.useFsr = false;
    if (st.fsr) {
      try {
        if (!slot.fsr) {
          slot.fsr = createFsr();
          if (slot.fsr) { slot.cv = slot.fsr.canvas; slot.cv.className = 'ai-overlay'; canvas.after(slot.cv); }
        }
        if (slot.fsr) {
          const [w, h] = fsrTargetSize();
          if (slot.fsr.render(slot.img, w, h, st.sharp)) { slot.useFsr = true; st.fsrSize = [w, h]; st.fsrErr = null; }
        } else st.fsrErr = 'no WebGL2';
      } catch (e) { st.fsrErr = 'FSR off: ' + e.message.slice(0, 40); st.fsr = false; }
    }
  }
  function redrawFront() {   // sharpness / FSR switch changed: redo the picture that's showing
    const sl = slots[front];
    if (!sl.img.src) return;
    const shown = sl.cur().classList.contains('show');
    sl.hide(); paint(sl); if (shown) sl.show();
    showBadge();
  }

  let poller = null;
  function startPolling() {
    if (poller) return;
    poller = setInterval(async () => {
      if (!st.on && !st.furn) { clearInterval(poller); poller = null; return; }
      await status(); showBadge();
      // game over (v14): the server stopped the worker for the game; load it again since this page still wants it
      if (st.cfg?.state === 'paused' && !st.cfg.game_paused && !gamePaused()) { st.cfg = await post('/api/realism/on'); showBadge(); }
      if (st.furn && st.cfg?.state === 'ready' && !gamePaused()) syncFurniture();
    }, 1000);
  }

  async function setOn(on) {
    if (!isLive() || REMOTE) return;
    st.on = on;
    if (on) { st.cfg = await post('/api/realism/on'); startPolling(); }
    else {
      hideOverlay(); st.shotPose = null;
      if (!st.furn) { st.cfg = await post('/api/realism/off'); reality?.clearFurnitureTextures(); furnVer.clear(); }
    }
    showBadge();
  }
  async function setFurn(on) {
    if (!isLive() || REMOTE) return;
    st.furn = on;
    st.cfg = await post('/api/realism/furniture', { on });
    if (on) startPolling();
    else {
      reality?.clearFurnitureTextures(); furnVer.clear();
      if (!st.on) st.cfg = await post('/api/realism/off');
    }
    showBadge();
  }

  // ---- AI furniture: fetch new textures, hand them to reality.js ----
  const furnVer = new Map();
  const loader = new THREE.TextureLoader();
  async function syncFurniture() {
    let list;
    try { list = await (await fetch(apiUrl('/api/realism/furniture'), { cache: 'no-store' })).json(); } catch { return; }
    for (const it of list.items || []) {
      if (furnVer.get(it.id) === it.v) continue;
      furnVer.set(it.id, it.v);
      try {
        const blob = await (await fetch(apiUrl('/api/realism/furniture/' + it.id), { cache: 'no-store' })).blob();
        const url = URL.createObjectURL(blob);
        loader.load(url, (tex) => {
          URL.revokeObjectURL(url);
          tex.colorSpace = THREE.SRGBColorSpace;
          if (!st.furn || !reality?.setFurnitureTexture(it.id, tex)) { tex.dispose(); furnVer.delete(it.id); }
        }, undefined, () => URL.revokeObjectURL(url));
      } catch { furnVer.delete(it.id); }
    }
  }

  // ---- full-frame repaint ----
  // called by walk.js right after it drew a frame (the WebGL picture is still there)
  function afterRender() {
    if (!st.on || !walk.active) return;
    const now = performance.now(), p = pose();
    if (!same(p, st.lastPose)) st.stillSince = now;
    st.lastPose = p;
    const match = same(p, st.shotPose);
    if (!match) hideOverlay(); else if (slots[front].img.src) slots[front].show();
    const c = st.cfg;
    if (!c || c.state !== 'ready' || st.busy || gamePaused()) return;
    if (now - st.stillSince < STILL_MS) return;
    if (match && now - st.lastSent < REFRESH_MS) return;
    grab(p);
  }
  function grab(p) {
    const c = st.cfg, W = c.width, H = c.height;
    off.width = W; off.height = H;
    const cw = canvas.width, ch = canvas.height, want = W / H;      // centre crop with the model's shape
    let sw = cw, sh = ch;
    if (cw / ch > want) sw = Math.round(ch * want); else sh = Math.round(cw / want);
    octx.drawImage(canvas, (cw - sw) / 2, (ch - sh) / 2, sw, sh, 0, 0, W, H);
    st.busy = true; st.lastSent = performance.now();
    const shot = p.slice();
    off.toBlob(async (blob) => {
      try {
        const r = await fetch(apiUrl('/api/realism/frame'), { method: 'POST', headers: { 'Content-Type': 'image/jpeg', 'X-Realism-Level': st.level }, body: blob });
        if (!r.ok) { const j = await r.json().catch(() => ({})); st.err = r.status === 503 ? null : (j.error || 'HTTP ' + r.status); if (r.status === 503) await status(); return; }
        st.ms = +r.headers.get('X-Realism-Ms') || null; st.err = null;
        const url = URL.createObjectURL(await r.blob());
        if (!st.on) { URL.revokeObjectURL(url); return; }
        const backSlot = slots[1 - front], back = backSlot.img;
        back.onload = () => {
          const oldSlot = slots[front], old = oldSlot.img;
          paint(backSlot);
          front = 1 - front;
          st.shotPose = shot;
          if (same(pose(), shot)) backSlot.show();
          oldSlot.hide();
          setTimeout(() => { if (old.src && oldSlot !== slots[front]) { URL.revokeObjectURL(old.src); old.removeAttribute('src'); } }, 600);
        };
        back.src = url;
      } catch (e) { st.err = 'server?'; }
      finally { st.busy = false; showBadge(); }
    }, 'image/jpeg', 0.88);
  }

  btn.onclick = () => { localStorage.setItem('hv_ai_on', st.on ? '0' : '1'); setOn(!st.on); };
  fbtn.onclick = () => setFurn(!st.furn);
  sharp.value = Math.round(st.sharp * 100);
  ffsr.onclick = () => { st.fsr = !st.fsr; localStorage.setItem('hv_fsr', st.fsr ? '1' : '0'); st.fsrErr = null; if (!st.fsr) st.fsrSize = null; redrawFront(); };
  sharp.oninput = () => { st.sharp = sharp.value / 100; localStorage.setItem('hv_fsr_sharp', st.sharp); redrawFront(); };
  badge.onclick = () => {
    st.level = LEVELS[(LEVELS.indexOf(st.level) + 1) % LEVELS.length];
    localStorage.setItem('hv_ai_level', st.level); st.shotPose = null; st.lastSent = 0; showBadge();
  };
  addEventListener('keydown', (e) => {
    if (!walk.active || e.target?.tagName === 'INPUT' || e.target?.tagName === 'SELECT') return;
    if (e.code === 'KeyY') btn.click();
    if (e.code === 'KeyU') fbtn.click();
    if (e.code === 'KeyF') ffsr.click();
    if (e.code === 'BracketLeft' || e.code === 'BracketRight') {
      sharp.value = Math.max(0, Math.min(100, +sharp.value + (e.code === 'BracketRight' ? 10 : -10))); sharp.oninput();
    }
  });
  // leaving the page: free the GPU memory
  addEventListener('pagehide', () => {
    if (st.on || st.furn) navigator.sendBeacon?.(apiUrl('/api/realism/off'), new Blob(['{}'], { type: 'application/json' }));
  });
  if (!isLive() || REMOTE) { btn.hidden = btn.disabled = fbtn.hidden = fbtn.disabled = ffsr.hidden = ffsr.disabled = sharp.hidden = sharp.disabled = true; }   // remote: no AI pictures
  walk.onRender = afterRender;
  // v15: AI REALISM on by default - once per page, unless Y turned it off before, ?ai=0, or this computer has no AI
  let autoTried = false;
  walk.onEnterHooks = async () => {
    if (autoTried || st.on || !isLive() || REMOTE || localStorage.getItem('hv_ai_on') === '0' || new URLSearchParams(location.search).get('ai') === '0') return;
    autoTried = true;
    const c = await status();
    if (c && !c.no_ai && c.state !== 'error' && walk.active) setOn(true);
  };
  walk.onExitHooks = () => { hideOverlay(); badge.hidden = true; };
  showBadge();
  return { setOn, setFurn, get state() { return st; } };
}
