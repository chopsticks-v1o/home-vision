// walk_shots.js - headless-Chrome screenshots of Walk mode. Needs: npm i puppeteer-core, Chrome at /usr/bin/google-chrome.
// usage: node tools/walk_shots.js "http://127.0.0.1:8090/?walk=1&demo=0" /tmp/shot- "KITCHEN:200:-5:kitchen" ...   (room:yaw:pitch:tag[:cameraId[:pin]])
const puppeteer = require('puppeteer-core');
const [,, url, outPrefix, ...jobs] = process.argv;   // jobs: "Room:yaw:pitch:tag"
(async () => {
  const b = await puppeteer.launch({executablePath:'/usr/bin/google-chrome', headless:'new',
    args:['--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist']});
  const p = await b.newPage(); await p.setViewport({width:1280,height:720});
  const errs=[];
  p.on('console', m => { if (m.type()==='error'||m.type()==='warning') errs.push(m.type()+': '+m.text().slice(0,300)); });
  p.on('pageerror', e => errs.push('pageerror: '+e.message));
  p.on('response', r => { if (r.status()>=400) errs.push('HTTP '+r.status()+' '+r.url()); });
  p.on('requestfailed', r => errs.push('reqfail: '+r.url()));
  await p.goto(url,{waitUntil:'domcontentloaded'});
  await p.waitForFunction('window.__hvWalk && window.__hvWalk.ready', {timeout:240000, polling:500});
  for (const j of jobs) {
    const [room,yaw,pitch,tag,cam,pin] = j.split(':');
    await p.evaluate((room,yaw,pitch,cam,pin)=>{ const w=window.__hvWalk; w.teleport(room,+yaw,+pitch); if(cam){ w.lookAtCamera(cam); if(pin) w.pin(cam);} }, room,yaw,pitch,cam,pin);
    if(process.env.TIME) await p.evaluate(t=>window.__hvWalk.setTime(t), process.env.TIME);
    await new Promise(r=>setTimeout(r, +(process.env.WAIT||6000)));
    await p.screenshot({path:`${outPrefix}${tag}.png`});
    console.log('shot', tag, JSON.stringify(await p.evaluate(()=>({fps:document.getElementById('fps').textContent, room:document.getElementById('walk-room-name').textContent, q:window.__hvWalk.quality}))));
  }
  console.log('ERRORS:', JSON.stringify(errs,null,1));
  await b.close();
})();
