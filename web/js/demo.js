// demo.js - DEMO MODE: pretend people, pets and a car walking around the house.
//
// The important part: the simulator produces EXACTLY the same message a real
// detector backend will send over the WebSocket:
//
//   { t: 1733860000.12,
//     tracks: [ { id: 3, cls: "person", x: 41.2, y: 30.5, conf: 0.92, cam: "cam_kitchen" }, ... ] }
//
// x / y are in plan feet (same as house.json). So the page can't tell the difference!
import { bestCamera } from './world.js';

const SEND_HZ = 10;                                   // messages per second (like a real tracker)
const SPEED = { person: 4.0, pet: 5.5, car: 9.0 };   // feet per second

const rand = (a, b) => a + Math.random() * (b - a);
const pick = (arr) => arr[Math.floor(Math.random() * arr.length)];

// --- Room graph: which rooms are next to each other ---------------------------
// The traced plan doesn't say which door joins which rooms, so we GUESS: two rooms
// are neighbours if they sit within a wall's thickness of each other and share at
// least 2.5 ft of wall. The pretend "door" is the middle of that shared wall.
// (Only the demo uses this - pretend people may walk through a wall now and then!)
const NEAR_FT = 4.1;
const SHARED_FT = 2.5;
function sharedDoor(a, b) {
  const ox0 = Math.max(a.x, b.x), ox1 = Math.min(a.x + a.w, b.x + b.w);   // overlap left-right
  const oy0 = Math.max(a.y, b.y), oy1 = Math.min(a.y + a.h, b.y + b.h);   // overlap up-down
  const gapY = Math.max(b.y - (a.y + a.h), a.y - (b.y + b.h));            // space between, up-down
  const gapX = Math.max(b.x - (a.x + a.w), a.x - (b.x + b.w));            // space between, left-right
  if (ox1 - ox0 >= SHARED_FT && gapY >= -0.5 && gapY <= NEAR_FT) {
    const top = a.y < b.y ? a : b;
    return { x: (ox0 + ox1) / 2, y: top.y + top.h + Math.max(gapY, 0) / 2 };
  }
  if (oy1 - oy0 >= SHARED_FT && gapX >= -0.5 && gapX <= NEAR_FT) {
    const left = a.x < b.x ? a : b;
    return { x: left.x + left.w + Math.max(gapX, 0) / 2, y: (oy0 + oy1) / 2 };
  }
  return null;
}

function buildGraph(house) {
  const byName = new Map(house.rooms.map((r) => [r.name, r]));
  const links = new Map(house.rooms.map((r) => [r.name, []]));
  house.rooms.forEach((a, i) => {
    for (const b of house.rooms.slice(i + 1)) {
      const door = sharedDoor(a, b);
      if (!door) continue;
      links.get(a.name).push({ to: b.name, door });
      links.get(b.name).push({ to: a.name, door });
    }
  });
  return { byName, links };
}

// Breadth-first search: shortest list of doors from room A to room B.
function findDoors(graph, from, to) {
  const prev = new Map([[from, null]]);
  const queue = [from];
  while (queue.length) {
    const room = queue.shift();
    if (room === to) break;
    for (const { to: next, door } of graph.links.get(room)) {
      if (!prev.has(next)) { prev.set(next, { room, door }); queue.push(next); }
    }
  }
  if (!prev.has(to)) return null;
  const doors = [];
  for (let r = to; prev.get(r); r = prev.get(r).room) doors.unshift({ door: prev.get(r).door, into: r });
  return doors;
}

// A random spot inside a room (not too close to the walls).
function spotIn(room, margin = 2) {
  const m = Math.min(margin, room.w / 3, room.h / 3);
  return { x: rand(room.x + m, room.x + room.w - m), y: rand(room.y + m, room.y + room.h - m) };
}

// --- One walker (person or pet) ---------------------------------------------
class Walker {
  constructor(id, cls, graph, rooms) {
    Object.assign(this, { id, cls, graph, rooms });
    this.room = pick(rooms);
    Object.assign(this, spotIn(graph.byName.get(this.room)));
    this.path = [];
    this.wait = rand(0, 2);
  }
  planTrip() {
    const dest = pick(this.rooms.filter((r) => r !== this.room));
    const doors = findDoors(this.graph, this.room, dest);
    if (!doors) return;
    // Walk: to each door (via the middle of the room we're in), then to a spot in the goal room.
    this.path = [];
    for (const { door, into } of doors) {
      this.path.push({ x: door.x, y: door.y, room: into });
      const r = this.graph.byName.get(into);
      if (into !== dest) this.path.push({ ...spotIn(r, r.w * 0.35), room: into });
    }
    this.path.push({ ...spotIn(this.graph.byName.get(dest)), room: dest });
  }
  step(dt) {
    if (this.wait > 0) { this.wait -= dt; this.vx = this.vy = 0; if (this.wait <= 0) this.sitting = false; return; }
    if (!this.path.length) {
      this.planTrip();
      return;
    }
    const goal = this.path[0];
    const dx = goal.x - this.x, dy = goal.y - this.y;
    const dist = Math.hypot(dx, dy);
    const move = SPEED[this.cls] * dt;
    if (dist <= move) {
      this.x = goal.x; this.y = goal.y; this.room = goal.room;
      this.path.shift();
      // Arrived? Hang out a bit (pets get bored faster).
      if (!this.path.length) {
        this.wait = this.cls === 'pet' ? rand(1, 4) : rand(3, 9);
        this.sitting = this.cls === 'person' && Math.random() < 0.4;       // v15: some stops are a sit-down
        this.vx = this.vy = 0;
      }
    } else {
      this.x += (dx / dist) * move;
      this.y += (dy / dist) * move;
      this.vx = (dx / dist) * SPEED[this.cls]; this.vy = (dy / dist) * SPEED[this.cls];
      this.heading = Math.atan2(dy, dx) * 180 / Math.PI;
    }
  }
}

// --- The car: parks in the garage, drives out, comes back --------------------
class Car {
  constructor(id, garage, outsideDoor) {
    this.id = id;
    this.cls = 'car';
    const doorX = outsideDoor ? outsideDoor.x : garage.x + garage.w / 2;
    this.parked = { x: doorX, y: garage.y + garage.h / 2 };              // parking spot
    this.door = { x: doorX, y: garage.y + garage.h };                   // garage door
    this.away = { x: doorX + 6, y: garage.y + garage.h + 45 };          // end of the driveway
    Object.assign(this, this.parked);
    this.state = 'parked';
    this.timer = rand(6, 12);
    this.visible = true;
  }
  step(dt) {
    const go = (target, nextState) => {
      const dx = target.x - this.x, dy = target.y - this.y, d = Math.hypot(dx, dy);
      const move = SPEED.car * dt * Math.min(1, 0.25 + d / 12);  // slow down near the end
      if (d <= move) { Object.assign(this, target); this.state = nextState; this.timer = rand(5, 10); }
      else { this.x += (dx / d) * move; this.y += (dy / d) * move; }
    };
    this.timer -= dt;
    switch (this.state) {
      case 'parked':  if (this.timer <= 0) this.state = 'leaving'; break;
      case 'leaving': go(this.door, 'out1'); break;
      case 'out1':    go(this.away, 'gone'); break;
      case 'gone':    this.visible = false; if (this.timer <= 0) { this.visible = true; this.state = 'back'; } break;
      case 'back':    go(this.door, 'in1'); break;
      case 'in1':     go(this.parked, 'parked'); break;
    }
  }
}

// --- Public: start the demo. Calls onMessage(msg) SEND_HZ times a second. ----
// Returns a stop() function.
export function startDemo(house, cameras, onMessage, { people = 3, pets = 2 } = {}) {
  const graph = buildGraph(house);
  // Walkers stay indoors (not in the garage - that's the car's place).
  const indoor = house.rooms.map((r) => r.name).filter((n) => n !== 'GARAGE');
  const petRooms = indoor.filter((n) => !/BATH|CLOSET|POWDER|PANTRY|STORAGE/.test(n));

  let nextId = 1;
  const agents = [];
  for (let i = 0; i < people; i++) agents.push(new Walker(nextId++, 'person', graph, indoor));
  for (let i = 0; i < pets; i++) agents.push(new Walker(nextId++, 'pet', graph, petRooms));
  const garage = graph.byName.get('GARAGE');
  // The car's garage door is guessed to be in the middle of the garage's south wall.
  if (garage) agents.push(new Car(nextId++, garage, null));

  // Each agent gets a slightly wobbly confidence so labels look alive.
  const baseConf = new Map(agents.map((a) => [a.id, rand(0.84, 0.95)]));

  let last = performance.now();
  const timer = setInterval(() => {
    const now = performance.now();
    const dt = Math.min(0.25, (now - last) / 1000);
    last = now;
    agents.forEach((a) => a.step(dt));
    const tracks = agents
      .filter((a) => a.visible !== false)
      .map((a) => ({
        id: a.id,
        cls: a.cls,
        x: +a.x.toFixed(2),
        y: +a.y.toFixed(2),
        conf: +Math.min(0.99, baseConf.get(a.id) + rand(-0.03, 0.03)).toFixed(2),
        cam: bestCamera(cameras, a.x, a.y, house.rooms),
        ...(a.cls === 'car' ? {} : {                                         // v15: what the 3D humans need
          vx: +(a.vx || 0).toFixed(2), vy: +(a.vy || 0).toFixed(2),
          state: a.wait > 0 ? (a.sitting ? 'sit' : 'stand') : 'walk',
          heading_deg: a.heading != null ? Math.round(a.heading) : undefined,
        }),
      }));
    onMessage({ t: Date.now() / 1000, tracks });
  }, 1000 / SEND_HZ);

  return () => clearInterval(timer);
}
