// faces.js - the FACES panel (N): "show me a face and I will tell you who it is".
//
// perception.py + faces.py (on MehPC) group the faces the cameras see into clusters. Here Chopsticks:
//   * names an unknown cluster (type a name, Enter or NAME) -> that person's marker carries the name
//   * merges two clusters / people that are really the same person
//   * renames or forgets a named person (forget also deletes them from config/faces.json)
// Face pictures come from the server's memory (/api/faces/crop/<id>, this PC's own page only) and
// are never stored by this page. We only ask the server every 2 s while the panel is open.
import { apiUrl, isLive, STATIC, REMOTE } from './api.js';
import { gamePaused } from './gamemode.js';

const POLL_MS = 2000;

export function startFaces({ cameraName = (id) => id } = {}) {
  const $ = (id) => document.getElementById(id);
  const panel = $('faces'), body = $('faces-body'), btn = $('btn-faces'), msg = $('faces-msg');
  if (!panel || !btn) return {};
  if (!isLive() || STATIC || REMOTE) { btn.hidden = true; btn.disabled = true; return {}; }          // names + faces: MehPC's own page only

  body.innerHTML = '<div class="dim small" id="faces-state"></div><h4>ADD PERSON FROM PHOTO</h4><div id="faces-enroll"></div><h4>UNKNOWN FACES</h4><div id="faces-unknown"></div>'
    + '<h4>NAMED PEOPLE</h4><div id="faces-named"></div>';
  // v13.1: add a person from a photo. The file goes straight to this PC's server (FormData); the page never
  // shows or keeps the picture, and the server throws it away right after making the face numbers.
  function enrollBox() {
    const box = $('faces-enroll');
    const file = el('input'); file.type = 'file'; file.accept = 'image/*';
    const name = el('input'); name.type = 'text'; name.maxLength = 40; name.placeholder = 'Name';
    const go = el('button', '', 'ADD');
    const out = el('div', 'dim small', 'Pick a clear photo of one face, type the name, press ADD.');
    for (const x of [file, name]) x.addEventListener('keydown', (e) => e.stopPropagation());
    const run = async () => {
      const f = file.files && file.files[0], n = name.value.trim();
      if (!f || !n) { out.textContent = 'Pick a photo and type a name first.'; return; }
      if (f.size > 12 * 1024 * 1024) { out.textContent = 'That photo is over 12 MB.'; return; }
      go.disabled = true; out.textContent = 'Adding…';
      try {
        const fd = new FormData(); fd.append('name', n); fd.append('image', f, 'photo');
        const r = await fetch(apiUrl('/api/faces/enroll'), { method: 'POST', body: fd });
        const j = await r.json().catch(() => ({}));
        if (r.ok && j.ok) {
          out.textContent = `Added ${j.name}${j.merged ? ' (merged with the old fingerprint)' : ''} · face ${j.face_px}px`
            + (j.warnings?.length ? ' · careful: ' + j.warnings.join(', ') : '');
          name.value = '';
        } else out.textContent = 'Not added: ' + (j.error || 'HTTP ' + r.status) + (j.detail ? ' (' + j.detail + ')' : '');
      } catch (e) { out.textContent = 'Not added: ' + e.message; }
      file.value = '';                                  // forget the file choice
      go.disabled = false; poll();
    };
    go.onclick = run;
    name.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); run(); } });
    box.append(file, name, go, out);
  }
  const rows = new Map();          // 'c:<id>' / 'n:<name>' -> row (kept between polls so typing isn't lost)
  let timer = null, data = null, gen = 0;          // gen: only the newest poll schedules the next one

  const ago = (s) => (s < 60 ? `${Math.round(s)} s` : s < 3600 ? `${Math.round(s / 60)} min` : `${Math.round(s / 3600)} h`) + ' ago';
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  enrollBox();                                       // after el() exists (calling it earlier broke the whole page)

  async function post(path, obj) {
    try {
      const r = await fetch(apiUrl(path), { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(obj) });
      const j = await r.json().catch(() => ({}));
      msg.textContent = r.ok ? 'Done ✓' : 'Not done: ' + (j.error || 'HTTP ' + r.status);
    } catch (e) { msg.textContent = 'Not done: ' + e.message; }
    poll();
  }

  // a text box + button; Enter submits; keys typed here never reach the 3D view's shortcuts
  function nameBox(placeholder, label, onGo) {
    const input = el('input'); input.type = 'text'; input.maxLength = 40; input.placeholder = placeholder;
    const go = el('button', '', label);
    const submit = () => { const v = input.value.trim(); if (v) { onGo(v); input.value = ''; } };
    go.onclick = submit;
    input.addEventListener('keydown', (e) => { e.stopPropagation(); if (e.key === 'Enter') { e.preventDefault(); submit(); } });
    return [input, go];
  }
  function mergeSelect(onPick) {
    const s = el('select'); s.title = 'Merge into…';
    s.onchange = () => { const v = s.value; s.value = ''; if (v) onPick(v); };
    s.addEventListener('keydown', (e) => e.stopPropagation());
    return s;
  }
  function fillMerge(row, selfKey) {
    const opts = [['', 'Merge into…'],
      ...(data.named || []).filter((p) => 'n:' + p.name !== selfKey).map((p) => [p.name, p.name]),
      ...(data.clusters || []).filter((c) => !c.name && 'c:' + c.id !== selfKey).map((c) => [c.id, `unknown ${c.id} (${c.count})`])];
    const key = JSON.stringify(opts);
    if (key === row.mergeKey || document.activeElement === row.merge) return;     // don't yank a dropdown that's open
    row.mergeKey = key;
    row.merge.replaceChildren(...opts.map(([v, t]) => { const o = el('option', '', t); o.value = v; return o; }));
  }
  function setPicture(row, cid, count) {
    const want = cid ? apiUrl(`/api/faces/crop/${encodeURIComponent(cid)}?v=${count}`) : null;
    if (want === row.src) return;
    row.src = want;
    const pic = want ? Object.assign(el('img'), { src: want, alt: 'face' }) : el('div', 'noimg');
    row.pic.replaceWith(pic);
    row.pic = pic;
  }

  function clusterRow(c) {
    const row = { el: el('div', 'face-row'), pic: el('div', 'noimg'), info: el('div', 'small') };
    const [input, go] = nameBox('Who is this?', 'NAME', (name) => post('/api/faces/name', { id: row.id, name }));
    row.merge = mergeSelect((to) => post('/api/faces/merge', { from: row.id, to }));
    const forget = el('button', '', 'FORGET');
    forget.onclick = () => post('/api/faces/forget', { id: row.id });
    const right = el('div');
    const acts = el('div', 'face-acts'); acts.append(input, go, row.merge, forget);
    right.append(row.info, acts);
    row.el.append(row.pic, right);
    return row;
  }
  function namedRow() {
    const row = { el: el('div', 'face-row'), pic: el('div', 'noimg'), info: el('div', 'small') };
    const [input, go] = nameBox('New name', 'RENAME', (new_name) => post('/api/faces/rename', { name: row.name, new_name }));
    row.merge = mergeSelect((to) => post('/api/faces/merge', { from: row.name, to }));
    const forget = el('button', '', 'FORGET');
    forget.onclick = () => {
      if (confirm(`Forget ${row.name}? This also deletes them from faces.json.`)) post('/api/faces/forget', { name: row.name });
    };
    const right = el('div');
    const acts = el('div', 'face-acts'); acts.append(input, go, row.merge, forget);
    right.append(row.info, acts);
    row.el.append(row.pic, right);
    return row;
  }

  function render() {
    const d = data;
    $('faces-state').textContent = !d ? 'asking…'
      : `${d.enabled ? 'on · ' + (d.provider || '') : 'off · ' + d.models} · saving names: ${d.persist ? 'yes (faces.json)' : 'no'}`;
    const want = new Set();
    for (const id of ['faces-unknown', 'faces-named']) $(id).querySelector('.empty')?.remove();
    const place = (box, idx, key, make, update) => {
      want.add(key);
      let row = rows.get(key);
      if (!row) { row = make(); rows.set(key, row); }
      update(row);
      const at = box.children[idx];      // only move rows that aren't in place: moving one blurs a box being typed in
      if (at !== row.el) box.insertBefore(row.el, at || null);
    };
    const clusters = new Map((d?.clusters || []).map((c) => [c.id, c]));
    const byId = (a, b) => +a.id.slice(1) - +b.id.slice(1);       // stable order (oldest first), not "last seen"
    (d?.clusters || []).filter((x) => !x.name).sort(byId).forEach((c, i) => {
      place($('faces-unknown'), i, 'c:' + c.id, () => clusterRow(c), (row) => {
        row.id = c.id;
        row.info.textContent = `${c.count} face${c.count === 1 ? '' : 's'} · seen ${ago(c.last_seen_s)} · ${cameraName(c.cam)}`;
        setPicture(row, c.has_crop ? c.id : null, c.count);
        fillMerge(row, 'c:' + c.id);
      });
    });
    (d?.named || []).forEach((p, i) => {
      place($('faces-named'), i, 'n:' + p.name, () => namedRow(), (row) => {
        row.name = p.name;
        const c = p.cluster && clusters.get(p.cluster);
        row.info.textContent = `${p.name} · ${p.count} face${p.count === 1 ? '' : 's'}` + (c ? ` · seen ${ago(c.last_seen_s)} · ${cameraName(c.cam)}` : '');
        setPicture(row, c?.has_crop ? c.id : null, c?.count ?? 0);
        fillMerge(row, 'n:' + p.name);
      });
    });
    for (const [k, row] of rows) if (!want.has(k)) { row.el.remove(); rows.delete(k); }
    for (const [box, empty] of [['faces-unknown', 'No unknown faces yet.'], ['faces-named', 'Nobody named yet.']]) {
      if (!$(box).querySelector('.face-row')) $(box).appendChild(el('div', 'dim small empty', empty));
    }
  }

  async function poll() {
    clearTimeout(timer); timer = null;
    const my = ++gen;
    if (panel.hidden) return;
    if (document.visibilityState === 'visible' && !gamePaused()) {      // game mode: no face list / crops
      try {
        const r = await fetch(apiUrl('/api/faces'), { cache: 'no-store' });
        data = r.ok ? await r.json() : { enabled: false, models: (await r.json().catch(() => ({}))).error || 'HTTP ' + r.status };
      } catch { data = { enabled: false, models: 'server away' }; }
      if (my !== gen) return;
      if (!panel.hidden) render();
    }
    if (!panel.hidden) timer = setTimeout(poll, POLL_MS);
  }

  function toggle(open = panel.hidden) {
    panel.hidden = !open;
    if (open) poll(); else { clearTimeout(timer); timer = null; }
  }
  btn.onclick = () => toggle();
  $('faces-close').onclick = () => toggle(false);
  addEventListener('keydown', (e) => {
    const t = e.target;
    if (t?.tagName === 'INPUT' || t?.tagName === 'SELECT' || t?.tagName === 'TEXTAREA' || t?.isContentEditable) return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.code === 'KeyN' && !btn.disabled) toggle();     // disabled = NO-AI server
  });
  document.addEventListener('visibilitychange', () => { if (!panel.hidden && document.visibilityState === 'visible') poll(); });
  return { toggle };
}
