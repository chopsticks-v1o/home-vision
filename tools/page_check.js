// page_check.js - load the Home Vision page in headless Chrome; fail on page errors / console errors / blank 3D canvas / FPS "—".
// Needs puppeteer-core (e.g. NODE_PATH=/workspace/home-vision-shot/node_modules) and Chrome at /usr/bin/google-chrome. Run against a server started with MOCK_EVENTS=1 HV_PERCEPTION=0.
// usage: node page_check.js http://127.0.0.1:8095/   (env WAIT ms, default 12000; EXPECT_GAME_PAUSED=1 also needs the GAME MODE badge). No screenshots are saved.
const puppeteer = require('puppeteer-core');
const url = process.argv[2] || 'http://127.0.0.1:8090/';
(async () => {
  const b = await puppeteer.launch({executablePath: '/usr/bin/google-chrome', headless: 'new',
    args: ['--no-sandbox', '--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist']});
  const p = await b.newPage(); await p.setViewport({width: 1280, height: 720});
  const errs = [];
  p.on('console', m => { if (m.type() === 'error') errs.push('console: ' + m.text().slice(0, 400)); });
  p.on('pageerror', e => errs.push('pageerror: ' + (e.stack || e.message).slice(0, 600)));
  p.on('response', r => { if (r.status() >= 400 && !/snapshot|favicon/.test(r.url())) errs.push('HTTP ' + r.status() + ' ' + r.url()); });
  await p.goto(url, {waitUntil: 'domcontentloaded'});
  await new Promise(r => setTimeout(r, +(process.env.WAIT || 12000)));
  const st = await p.evaluate(() => {
    const c = [...document.querySelectorAll('canvas')].sort((a, b) => b.width * b.height - a.width * a.height)[0];
    let lit = -1;
    if (c) { try { const t = document.createElement('canvas'); t.width = 64; t.height = 36; const g = t.getContext('2d'); g.drawImage(c, 0, 0, 64, 36);
      const d = g.getImageData(0, 0, 64, 36).data; lit = 0; for (let i = 0; i < d.length; i += 4) if (d[i] + d[i + 1] + d[i + 2] > 30) lit++; } catch (e) { lit = -2; } }
    const gb = document.getElementById('game-badge');
    return {fps: (document.getElementById('fps') || {}).textContent, canvas: c ? c.width + 'x' + c.height : null, lit,
      game: (document.getElementById('btn-game') || {}).textContent, gameBadge: !!gb && !gb.hidden && gb.offsetParent !== null};
  });
  // the WebGL canvas can't be read back (no preserveDrawingBuffer): grab the page in memory (never written) and count lit pixels
  const shot = await p.screenshot({encoding: 'base64', clip: {x: 400, y: 150, width: 480, height: 400}});
  st.lit = await p.evaluate(async (b64) => { const im = new Image(); im.src = 'data:image/png;base64,' + b64; await im.decode();
    const t = document.createElement('canvas'); t.width = 96; t.height = 80; const g = t.getContext('2d'); g.drawImage(im, 0, 0, 96, 80);
    const d = g.getImageData(0, 0, 96, 80).data; let n = 0; for (let i = 0; i < d.length; i += 4) if (d[i] + d[i + 1] + d[i + 2] > 40) n++; return n; }, shot);
  // v15: the 3D humans. EXPECT_HUMANS=1 -> needs rigged demo people (open the page with ?demo=1) and checks a pretend
  // sitting person (sit pose + facing) injected into the live figures. Only numbers are read - no pictures.
  let humansOk = true;
  if (process.env.EXPECT_HUMANS === '1') {
    st.humans = await p.evaluate(async () => {
      const H = window.__hvHumans; if (!H) return {err: 'no __hvHumans'};
      const rigOk = await H.ready();
      const demo = H.figures().filter((f) => f.src === 'demo');
      const spot = demo[0] || {x: 20, y: 20};
      const feed = () => H.inject([{id: 9001, cls: 'person', x: spot.x, y: spot.y, heading_deg: 90, state: 'sit', speed: 0, vx: 0, vy: 0, name: 'Test'},
                                   {id: 9002, cls: 'dog', x: spot.x + 4, y: spot.y, heading_deg: 0, state: 'stand', vx: 2, vy: 0}]);
      for (let i = 0; i < 6; i++) { feed(); await new Promise((r) => setTimeout(r, 500)); }
      const live = H.figures().filter((f) => f.src === 'live');
      return {rigOk, demo: demo.length, demoRigged: demo.filter((f) => f.cls === 'person' && f.rigged).length,
              demoWalking: demo.filter((f) => f.walkW > 0.3).length, sit: live.find((f) => f.id === 9001), dog: live.find((f) => f.id === 9002),
              tags: [...document.querySelectorAll('.person-name')].map((e) => e.textContent)};
    });
    const h = st.humans, s9 = h.sit || {};
    const paused = process.env.EXPECT_GAME_PAUSED === '1';           // game mode: live figures freeze (no sit-down)
    humansOk = h.rigOk && h.demoRigged > 0 && s9.rigged && (paused ? s9.sitW < 0.1 : s9.sitW > 0.6) && Math.abs(s9.yawDeg) < 25 && !!h.dog && (h.tags || []).includes('Test');
  }
  console.log(JSON.stringify(st));
  console.log('ERRORS:', JSON.stringify(errs, null, 1));
  await b.close();
  const fpsOk = st.fps && /\d/.test(st.fps);
  const gameOk = process.env.EXPECT_GAME_PAUSED !== '1' || st.gameBadge;
  process.exit(errs.length || !fpsOk || !(st.lit > 50) || !gameOk || !humansOk ? 1 : 0);
})();
