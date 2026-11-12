// Naqsha3D front-end: plan graph -> Three.js scene, plus upload / edit / export UI.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { PointerLockControls } from 'three/addons/controls/PointerLockControls.js';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';
import { OBJExporter } from 'three/addons/exporters/OBJExporter.js';

const $ = (id) => document.getElementById(id);
const state = { id: null, graph: null, status: null, file: null, mode: 'orbit', readOnly: false };
// ProcTHOR-trained M3 uses local +z as the "front" of furniture (see train_m3 orientation check)
const FRONT = 1;

// ---------------------------------------------------------------- three.js setup
const viewport = $('viewport');
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.outputColorSpace = THREE.SRGBColorSpace;
viewport.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(getComputedStyle(document.documentElement).getPropertyValue('--view').trim() || '#dfe6ea');
const camera = new THREE.PerspectiveCamera(55, 1, 0.05, 500);
camera.position.set(12, 18, 22);
const orbit = new OrbitControls(camera, renderer.domElement);
orbit.enableDamping = true;
orbit.maxPolarAngle = Math.PI / 2.05;
const walk = new PointerLockControls(camera, renderer.domElement);
scene.add(new THREE.HemisphereLight(0xffffff, 0xb0a890, 2.0), new THREE.AmbientLight(0xffffff, 0.6));
const sun = new THREE.DirectionalLight(0xfff4e0, 1.3);
sun.position.set(-15, 30, -10);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.bias = -0.0005; sun.shadow.normalBias = 0.03;
scene.add(sun, sun.target);
const ground = new THREE.Mesh(new THREE.PlaneGeometry(400, 400), new THREE.MeshStandardMaterial({ color: 0xc9d2c3, roughness: 1 }));
ground.rotation.x = -Math.PI / 2; ground.position.y = -0.02; ground.receiveShadow = true;
scene.add(ground);
let house = new THREE.Group(); scene.add(house);
let floorMeshes = [], wallMeshes = [], labelGroup = new THREE.Group(), furnGroup = new THREE.Group();

function resize() {
  const r = viewport.getBoundingClientRect();
  renderer.setSize(r.width, r.height, false);
  camera.aspect = r.width / Math.max(r.height, 1); camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(viewport); resize();

// ---------------------------------------------------------------- materials
const texLoader = new THREE.TextureLoader();
const texCache = {};
const FALLBACK = { oak_parquet: 0xb88a5a, walnut_wood: 0x6b4a33, white_marble: 0xeeeeea, black_marble: 0x2b2b2b,
  beige_tiles: 0xd9c9a8, grey_tiles: 0xa8adb0, blue_tiles: 0x7fa6c9, white_tiles: 0xf1f1ee, terrazzo: 0xd8d2c4,
  concrete: 0xa9a9a4, brick_pavers: 0xa3553c, grass: 0x6e9b4a, grey_carpet: 0x8d9094, warm_white: 0xf3eee4, white: 0xffffff,
  cream: 0xefe3c4, sage_green: 0xa9bb9b, sky_blue: 0xaecbe0, terracotta: 0xc9744f, brick: 0xa4513a, floral_wallpaper: 0xe9dfe7,
  grey_stone: 0x8f8f8a };
function matFor(key, repeatM = 1.2, side = THREE.FrontSide) {
  const ck = key + repeatM + side;
  if (texCache[ck]) return texCache[ck];
  const m = new THREE.MeshStandardMaterial({ color: FALLBACK[key] ?? 0xdddddd, roughness: 0.85, side });
  if (state.status?.textures?.includes(key)) {
    texLoader.load(`/textures/${key}.jpg`, (t) => {
      t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(1 / repeatM, 1 / repeatM); t.colorSpace = THREE.SRGBColorSpace;
      m.map = t; m.color.set(0xffffff); m.needsUpdate = true;
    });
  }
  return (texCache[ck] = m);
}
const wallCore = new THREE.MeshStandardMaterial({ color: 0xf4f1ea, roughness: 0.9 });
const glass = new THREE.MeshStandardMaterial({ color: 0x9cc7e6, transparent: true, opacity: 0.35, roughness: 0.1, metalness: 0.1 });
const frameMat = new THREE.MeshStandardMaterial({ color: 0x6d5a45, roughness: 0.6 });

// ---------------------------------------------------------------- geometry helpers
const v2 = (p) => new THREE.Vector2(p[0], p[1]);
function box(w, h, d, mat, x, y, z, ry = 0, parent = house) {
  const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat);
  m.position.set(x, y, z); m.rotation.y = ry; m.castShadow = true; m.receiveShadow = true;
  parent.add(m); return m;
}
function wallInfo(w) {
  const a = v2(w.a), b = v2(w.b), d = b.clone().sub(a), L = d.length();
  return { a, b, L, u: d.clone().divideScalar(L || 1) };
}
// Split [0,L] along a wall into solid / door / window pieces.
function pieces(L, ops, ext0, ext1) {
  const cuts = ops.map((o) => [Math.max(0, o.t - o.width / 2), Math.min(L, o.t + o.width / 2), o]).sort((x, y) => x[0] - y[0]);
  const out = []; let pos = -ext0;
  for (const [s0, s1, o] of cuts) {
    if (s0 > pos) out.push([pos, s0, null]);
    if (s1 > Math.max(pos, s0)) out.push([Math.max(pos, s0), s1, o]);
    pos = Math.max(pos, s1);
  }
  if (L + ext1 > pos) out.push([pos, L + ext1, null]);
  return out;
}
// three.js frame: plan (x, y) -> world (x, 0, y); rotation about Y for a direction u=(ux,uy)
const yaw = (u) => -Math.atan2(u.y, u.x);

function buildWalls(g, H) {
  for (const w of g.walls) {
    const { a, L, u } = wallInfo(w);
    if (L < 1e-3) continue;
    const ops = g.openings.filter((o) => o.wall === w.id);
    for (const [s0, s1, o] of pieces(L, ops, w.thickness / 2, w.thickness / 2)) {
      const len = s1 - s0; if (len < 1e-3) continue;
      const c = a.clone().add(u.clone().multiplyScalar((s0 + s1) / 2));
      const segs = !o ? [[0, H]] : o.type === 'door' ? [[o.height, H]] : [[0, o.sill], [o.sill + o.height, H]];
      for (const [y0, y1] of segs) {
        if (y1 - y0 < 1e-3) continue;
        const m = box(len, y1 - y0, w.thickness, wallCore, c.x, (y0 + y1) / 2, c.y, yaw(u));
        wallMeshes.push(m);
      }
      if (o && o.type === 'window') {
        box(len, o.height, 0.02, glass, c.x, o.sill + o.height / 2, c.y, yaw(u)).castShadow = false;
        box(len, 0.05, w.thickness + 0.02, frameMat, c.x, o.sill, c.y, yaw(u));
      }
      if (o && o.type === 'door') {  // open door leaf for readability
        const leaf = box(0.04, o.height, len, frameMat, 0, o.height / 2, 0, 0);
        const hinge = a.clone().add(u.clone().multiplyScalar(s0));
        const n = new THREE.Vector2(-u.y, u.x);
        const p = hinge.clone().add(n.clone().multiplyScalar(len / 2 + w.thickness / 2));
        leaf.position.set(p.x, o.height / 2, p.y); leaf.rotation.y = yaw(u);
      }
    }
  }
}

// interior wall finish per room: thin skins along each room edge, with openings cut out
function buildSkins(g, H) {
  for (const r of g.rooms) {
    const mat = matFor(r.wall || 'warm_white', 1.5);
    const P = r.polygon;
    for (let i = 0; i < P.length; i++) {
      const a = v2(P[i]), b = v2(P[(i + 1) % P.length]);
      const d = b.clone().sub(a), L = d.length(); if (L < 0.05) continue;
      const u = d.clone().divideScalar(L);
      // openings close to this edge, expressed along the edge
      const ops = [];
      for (const o of g.openings) {
        const w = g.walls.find((x) => x.id === o.wall); if (!w) continue;
        const wi = wallInfo(w);
        if (Math.abs(wi.u.dot(u)) < 0.98) continue;
        const c = wi.a.clone().add(wi.u.clone().multiplyScalar(o.t));
        const rel = c.clone().sub(a); const across = Math.abs(rel.x * u.y - rel.y * u.x);
        if (across > w.thickness / 2 + 0.1) continue;
        const t = rel.dot(u); if (t < -o.width / 2 || t > L + o.width / 2) continue;
        ops.push({ ...o, t });
      }
      // skin sits 2 mm inside the room (polygons are CCW or CW: push towards centroid)
      const cen = P.reduce((s, p) => s.add(v2(p)), new THREE.Vector2()).divideScalar(P.length);
      let n = new THREE.Vector2(-u.y, u.x);
      if (n.dot(cen.clone().sub(a)) < 0) n.negate();
      for (const [s0, s1, o] of pieces(L, ops, 0, 0)) {
        const len = s1 - s0; if (len < 1e-3) continue;
        const c = a.clone().add(u.clone().multiplyScalar((s0 + s1) / 2)).add(n.clone().multiplyScalar(0.004));
        const segs = !o ? [[0, H]] : o.type === 'door' ? [[o.height, H]] : [[0, o.sill], [o.sill + o.height, H]];
        for (const [y0, y1] of segs) {
          if (y1 - y0 < 1e-3) continue;
          const m = new THREE.Mesh(new THREE.PlaneGeometry(len, y1 - y0), mat);
          m.position.set(c.x, (y0 + y1) / 2, c.y);
          m.rotation.y = yaw(u) + (n.dot(new THREE.Vector2(-u.y, u.x)) > 0 ? Math.PI : 0);
          m.receiveShadow = true; house.add(m);
        }
      }
    }
  }
}

function buildFloors(g) {
  for (const r of g.rooms) {
    const shape = new THREE.Shape(r.polygon.map((p) => new THREE.Vector2(p[0], -p[1])));
    const geo = new THREE.ShapeGeometry(shape);
    const m = new THREE.Mesh(geo, matFor(r.floor || 'beige_tiles', r.floor === 'grass' ? 2 : 1.2));
    m.rotation.x = -Math.PI / 2; m.position.y = 0.005; m.receiveShadow = true;
    m.userData.roomId = r.id;
    house.add(m); floorMeshes.push(m);
  }
}

function label(text, sub) {
  const c = document.createElement('canvas'); c.width = 512; c.height = 160;
  const x = c.getContext('2d');
  x.fillStyle = 'rgba(255,255,255,0.88)'; x.beginPath(); x.roundRect(6, 6, 500, 148, 28); x.fill();
  x.fillStyle = '#1d2433'; x.textAlign = 'center';
  x.font = 'bold 56px system-ui, sans-serif'; x.fillText(text, 256, 74);
  x.font = '40px system-ui, sans-serif'; x.fillStyle = '#596173'; x.fillText(sub, 256, 128);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: t, depthTest: false, transparent: true }));
  s.scale.set(3.2, 1.0, 1); s.renderOrder = 10; return s;
}

// ---------------------------------------------------------------- procedural furniture (low-poly)
const C = (hex) => new THREE.MeshStandardMaterial({ color: hex, roughness: 0.75 });
const M = { wood: C(0x8b5e3c), dark: C(0x3b3330), fabric: C(0x6c7a89), white: C(0xf2f2f0), cream: C(0xe8dcc3), steel: C(0xb8bcc0),
  green: C(0x4f7d3a), pot: C(0xa8613f), blue: C(0x5b7fa6), black: C(0x222222), sheet: C(0xdfe7ef), red: C(0x9c3b3b) };
function legs(g, w, d, h, mat, r = 0.03) {
  for (const [sx, sz] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) box(r * 2, h, r * 2, mat, sx * (w / 2 - r * 1.5), h / 2, sz * (d / 2 - r * 1.5), 0, g);
}
function furniture(f) {
  const g = new THREE.Group(); const w = f.w, d = f.d, back = -FRONT * d / 2;
  switch (f.category) {
    case 'Bed':
      box(w, 0.3, d, M.wood, 0, 0.15, 0, 0, g); box(w * 0.96, 0.18, d * 0.92, M.sheet, 0, 0.39, FRONT * d * 0.03, 0, g);
      box(w, 0.9, 0.08, M.wood, 0, 0.45, back + FRONT * 0.04, 0, g);
      for (const s of (w > 1.2 ? [-1, 1] : [0])) box(Math.min(0.6, w * 0.4), 0.12, 0.35, M.white, s * w * 0.24, 0.53, back + FRONT * 0.3, 0, g);
      box(w * 0.96, 0.05, d * 0.5, M.blue, 0, 0.5, FRONT * d * 0.22, 0, g); break;
    case 'Sofa': case 'ArmChair':
      box(w, 0.42, d, M.fabric, 0, 0.21, 0, 0, g); box(w, 0.45, 0.2, M.fabric, 0, 0.62, back + FRONT * 0.1, 0, g);
      box(0.16, 0.25, d, M.fabric, -w / 2 + 0.08, 0.54, 0, 0, g); box(0.16, 0.25, d, M.fabric, w / 2 - 0.08, 0.54, 0, 0, g); break;
    case 'DiningTable': case 'Desk': box(w, 0.04, d, M.wood, 0, 0.74, 0, 0, g); legs(g, w, d, 0.72, M.wood); break;
    case 'CoffeeTable': box(w, 0.04, d, M.wood, 0, 0.42, 0, 0, g); legs(g, w, d, 0.4, M.wood); break;
    case 'SideTable': box(w, 0.55, d, M.wood, 0, 0.275, 0, 0, g); break;
    case 'Chair': case 'Stool':
      box(w, 0.04, d, M.wood, 0, 0.45, 0, 0, g); legs(g, w, d, 0.43, M.wood, 0.02);
      if (f.category === 'Chair') box(w, 0.45, 0.04, M.wood, 0, 0.7, back + FRONT * 0.02, 0, g); break;
    case 'Dresser': box(w, 0.8, d, M.wood, 0, 0.4, 0, 0, g); break;
    case 'Wardrobe': box(w, 2.0, d, M.wood, 0, 1.0, 0, 0, g); break;
    case 'Shelf': case 'ShelvingUnit': case 'Bookcase': box(w, 1.8, d, M.wood, 0, 0.9, 0, 0, g); break;
    case 'TVStand': box(w, 0.5, d, M.dark, 0, 0.25, 0, 0, g); box(Math.min(w * 0.9, 1.3), 0.7, 0.05, M.black, 0, 0.88, back + FRONT * 0.1, 0, g); break;
    case 'Television': box(w, 0.7, 0.05, M.black, 0, 0.9, 0, 0, g); break;
    case 'CounterTop': case 'Dishwasher': box(w, 0.86, d, M.cream, 0, 0.43, 0, 0, g); box(w, 0.04, d, M.dark, 0, 0.88, 0, 0, g); break;
    case 'Fridge': box(w, 1.8, d, M.steel, 0, 0.9, 0, 0, g); break;
    case 'Toilet': box(w * 0.8, 0.4, d * 0.65, M.white, 0, 0.2, FRONT * d * 0.15, 0, g); box(w, 0.75, d * 0.3, M.white, 0, 0.38, back + FRONT * d * 0.15, 0, g); break;
    case 'Sink': box(w, 0.85, d, M.white, 0, 0.425, 0, 0, g); break;
    case 'Bathtub': box(w, 0.55, d, M.white, 0, 0.275, 0, 0, g); box(w - 0.12, 0.02, d - 0.12, M.blue, 0, 0.56, 0, 0, g); break;
    case 'HousePlant': {
      const pot = new THREE.Mesh(new THREE.CylinderGeometry(w * 0.3, w * 0.24, 0.35, 12), M.pot); pot.position.y = 0.175; g.add(pot);
      const leaf = new THREE.Mesh(new THREE.IcosahedronGeometry(w * 0.45, 0), M.green); leaf.position.y = 0.65; g.add(leaf); break; }
    case 'FloorLamp': {
      const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.02, 1.5, 6), M.black); pole.position.y = 0.75; g.add(pole);
      const shade = new THREE.Mesh(new THREE.ConeGeometry(0.2, 0.25, 12, 1, true), M.cream); shade.position.y = 1.55; g.add(shade); break; }
    case 'GarbageCan': { const c = new THREE.Mesh(new THREE.CylinderGeometry(w / 2, w / 2.3, 0.45, 10), M.steel); c.position.y = 0.225; g.add(c); break; }
    default: box(w, 0.6, d, M.cream, 0, 0.3, 0, 0, g);
  }
  g.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
  g.position.set(f.x, 0, f.y); g.rotation.y = THREE.MathUtils.degToRad(f.angle);
  g.userData.furniture = f.id;
  return g;
}

// ---------------------------------------------------------------- build scene
function build(g, refit = false) {
  scene.remove(house); house.traverse((o) => { if (o.geometry) o.geometry.dispose(); });
  house = new THREE.Group(); floorMeshes = []; wallMeshes = [];
  labelGroup = new THREE.Group(); furnGroup = new THREE.Group();
  const H = g.wall_height || 3.0;
  buildFloors(g); buildWalls(g, H); buildSkins(g, H);
  for (const f of g.furniture || []) furnGroup.add(furniture(f));
  for (const r of g.rooms) {
    const c = r.polygon.reduce((s, p) => [s[0] + p[0], s[1] + p[1]], [0, 0]).map((v) => v / r.polygon.length);
    const s = label(r.name || r.type, `${r.area.toFixed(1)} m² · ${(r.area * 10.764).toFixed(0)} ft²`);
    s.position.set(c[0], H + 0.6, c[1]); labelGroup.add(s);
  }
  house.add(furnGroup, labelGroup);
  furnGroup.visible = $('show-furn').checked; labelGroup.visible = $('show-labels').checked;
  scene.add(house);
  const bb = new THREE.Box3().setFromObject(house);
  const ctr = bb.getCenter(new THREE.Vector3()), size = bb.getSize(new THREE.Vector3());
  sun.target.position.copy(ctr); sun.position.copy(ctr).add(new THREE.Vector3(-0.6, 1.2, -0.4).multiplyScalar(Math.max(size.x, size.z) + 10));
  const R = Math.max(size.x, size.z) * 0.8 + 6;
  Object.assign(sun.shadow.camera, { left: -R, right: R, top: R, bottom: -R, far: R * 6 }); sun.shadow.camera.updateProjectionMatrix();
  if (refit) { orbit.target.copy(ctr); camera.position.copy(ctr).add(new THREE.Vector3(0.45, 0.85, 1).multiplyScalar(Math.max(size.x, size.z) * 0.62 + 3)); }
  $('hint').textContent = 'Drag to orbit · scroll to zoom · double-click a room to walk inside';
}

// ---------------------------------------------------------------- modes
function setMode(m) {
  state.mode = m;
  for (const id of ['mode-orbit', 'mode-top', 'mode-walk']) $(id).classList.toggle('on', id === 'mode-' + m);
  if (m !== 'walk' && walk.isLocked) walk.unlock();
  orbit.enabled = m !== 'walk';
  if (m === 'top' && state.graph) {
    const bb = new THREE.Box3().setFromObject(house); const c = bb.getCenter(new THREE.Vector3()); const s = bb.getSize(new THREE.Vector3());
    orbit.target.copy(c); camera.position.set(c.x, Math.max(s.x, s.z) * 1.3 + 5, c.z + 0.01);
    labelGroup.visible = $('show-labels').checked;
  }
  if (m === 'orbit' && state.graph) build(state.graph, true);
  if (m === 'walk') $('hint').textContent = 'Double-click a room to enter · WASD / arrows to move · mouse to look · Esc to exit';
}
$('mode-orbit').onclick = () => setMode('orbit');
$('mode-top').onclick = () => setMode('top');
$('mode-walk').onclick = () => setMode('walk');
$('show-labels').onchange = (e) => (labelGroup.visible = e.target.checked);
$('show-furn').onchange = (e) => (furnGroup.visible = e.target.checked);

const ray = new THREE.Raycaster(); const mouse = new THREE.Vector2();
renderer.domElement.addEventListener('dblclick', (e) => {
  if (!state.graph) return;
  const r = renderer.domElement.getBoundingClientRect();
  mouse.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(mouse, camera);
  const hit = ray.intersectObjects(floorMeshes)[0]; if (!hit) return;
  enterRoom(hit.object.userData.roomId);
});
function enterRoom(rid) {
  const room = state.graph.rooms.find((r) => r.id === rid); if (!room) return;
  setMode('walk'); highlightRoom(rid);
  const c = room.polygon.reduce((s, p) => [s[0] + p[0], s[1] + p[1]], [0, 0]).map((v) => v / room.polygon.length);
  camera.position.set(c[0], 1.6, c[1]); camera.rotation.set(0, 0, 0); labelGroup.visible = false;
  walk.lock();
}
walk.addEventListener('unlock', () => { if (state.mode === 'walk') { labelGroup.visible = $('show-labels').checked; } });
const keys = {};
addEventListener('keydown', (e) => (keys[e.code] = true)); addEventListener('keyup', (e) => (keys[e.code] = false));
const clock = new THREE.Clock();
function stepWalk(dt) {
  if (!walk.isLocked) return;
  const sp = (keys.ShiftLeft ? 3 : 1.6) * dt;
  const f = (keys.KeyW || keys.ArrowUp ? 1 : 0) - (keys.KeyS || keys.ArrowDown ? 1 : 0);
  const s = (keys.KeyD || keys.ArrowRight ? 1 : 0) - (keys.KeyA || keys.ArrowLeft ? 1 : 0);
  if (!f && !s) return;
  const dir = new THREE.Vector3(); camera.getWorldDirection(dir); dir.y = 0; dir.normalize();
  const right = new THREE.Vector3().crossVectors(dir, camera.up).normalize();
  const mv = dir.multiplyScalar(f).add(right.multiplyScalar(s)).normalize();
  ray.set(new THREE.Vector3(camera.position.x, 1.0, camera.position.z), mv); ray.far = 0.35 + sp;
  if (ray.intersectObjects(wallMeshes).length === 0) camera.position.addScaledVector(mv, sp);
  ray.far = Infinity;
}
renderer.setAnimationLoop(() => { const dt = Math.min(clock.getDelta(), 0.1); stepWalk(dt); if (orbit.enabled) orbit.update(); renderer.render(scene, camera); });

// ---------------------------------------------------------------- UI helpers
function toast(msg, ms = 3200) { const t = $('toast'); t.textContent = msg; t.hidden = false; clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), ms); }
function busy(on, text = 'Working…') { $('busy').hidden = !on; $('busy-text').textContent = text; }
async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch {} throw new Error(m); }
  return r.json();
}
const jpost = (path, body) => api(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });

function show(res, refit = true) {
  state.id = res.id ?? state.id; state.graph = res.graph;
  build(state.graph, refit); renderRooms();
  for (const s of ['rooms-section', 'export-section']) $(s).hidden = false;
  $('edit-section').hidden = state.readOnly;
  if (res.images && Object.values(res.images).some(Boolean)) {
    $('steps').hidden = false;
    for (const k of ['input', 'clean', 'parse']) { const im = $('img-' + k); im.src = res.images[k] || ''; im.parentElement.hidden = !res.images[k]; }
    const m = state.graph.meta || {};
    const t = m.timings_s ? Object.entries(m.timings_s).map(([k, v]) => `${k} ${v.toFixed(2)}s`).join(' · ') : '';
    $('timing').textContent = `${t}${m.wall_clock_s ? ` · total ${m.wall_clock_s}s` : ''} · scale from ${m.scale_from || '?'}`;
  }
  if (!state.readOnly) history.replaceState(null, '', `/view/${state.id}`);
}

function renderRooms() {
  const ul = $('rooms'); ul.innerHTML = '';
  const types = state.status?.room_types || {};
  for (const r of state.graph.rooms) {
    const li = document.createElement('li'); li.dataset.room = r.id;
    const nm = document.createElement('span'); nm.className = 'name';
    nm.innerHTML = `${r.name} <span class="area">${r.area.toFixed(1)} m²</span>`;
    nm.title = 'Walk into this room'; nm.onclick = () => enterRoom(r.id);
    const sel = document.createElement('select'); sel.disabled = state.readOnly; sel.ariaLabel = `type of ${r.name}`;
    for (const [k, v] of Object.entries(types)) sel.add(new Option(v, k, false, k === r.type));
    sel.onchange = () => runOp({ op: 'set_room_type', room: r.id, type: sel.value });
    li.append(nm, sel); ul.append(li);
  }
}
function highlightRoom(rid) { for (const li of $('rooms').children) li.classList.toggle('sel', li.dataset.room === rid); }

function chat(cls, html) { const d = document.createElement('div'); d.className = cls; d.innerHTML = html; $('chat').append(d); $('chat').scrollTop = 1e9; }
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

async function runOp(op) {
  try { const r = await jpost(`/api/project/${state.id}/op`, { op }); if (!r.ok) return toast(r.message); state.graph = r.graph; build(r.graph); renderRooms(); toast(r.message); }
  catch (e) { toast(e.message); }
}

// ---------------------------------------------------------------- upload & generate
const drop = $('drop');
drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', (e) => { e.preventDefault(); drop.classList.remove('over'); if (e.dataTransfer.files[0]) pick(e.dataTransfer.files[0]); });
$('file').addEventListener('change', (e) => e.target.files[0] && pick(e.target.files[0]));
function pick(f) {
  state.file = f; const im = $('preview'); im.src = URL.createObjectURL(f); im.hidden = false; $('drop-text').hidden = true;
  $('go').disabled = !(state.status?.m2);
}
$('go').onclick = async () => {
  if (!state.file) return;
  const fd = new FormData();
  fd.append('image', state.file); fd.append('plot', $('plot').value); fd.append('width_ft', $('width').value || 0);
  fd.append('use_m1', $('use-m1').checked); fd.append('furnish', false);  // M3 runs after the house is shown
  busy(true, 'Cleaning sketch (M1) → parsing plan (M2) → building 3D…');
  try {
    const r = await api('/api/process', { method: 'POST', body: fd }); $('chat').innerHTML = ''; show(r); setMode('orbit');
    if ($('furnish').checked) furnishInBackground(r.id);
  }
  catch (e) { toast('Failed: ' + e.message, 6000); }
  finally { busy(false); }
};
async function furnishInBackground(pid) {
  $('hint').textContent = 'M3 LayoutFormer is furnishing the rooms…';
  try {
    const r = await jpost(`/api/project/${pid}/furnish?seed=1`);
    if (state.id === pid) { state.graph = r.graph; build(r.graph); renderRooms(); toast(`Furnished: ${r.graph.furniture.length} items`); }
  } catch (e) { toast('Furnishing failed: ' + e.message); }
  $('hint').textContent = 'Drag to orbit · scroll to zoom · double-click a room to walk inside';
}
$('demo').onclick = async () => {
  busy(true, 'Loading demo house…');
  try { const r = await jpost('/api/demo'); $('chat').innerHTML = ''; $('steps').hidden = true; show(r); setMode('orbit'); } catch (e) { toast(e.message); } finally { busy(false); }
};

// ---------------------------------------------------------------- edits
const EXAMPLES = ['make the kitchen 2 feet bigger', 'convert bedroom 3 into a store', 'change the floor of all rooms to white marble',
  'add a plant to the TV lounge', 'ڈرائنگ روم کو بڑا کر دیں', 'bedroom 1 ki deewaron ka rang sage green kar do'];
for (const ex of EXAMPLES) { const b = document.createElement('button'); b.type = 'button'; b.textContent = ex; b.dir = 'auto'; b.onclick = () => { $('edit-text').value = ex; $('edit-text').focus(); }; $('examples').append(b); }
$('edit-form').onsubmit = async (e) => {
  e.preventDefault(); const text = $('edit-text').value.trim(); if (!text || !state.id) return;
  chat('u', esc(text)); $('edit-text').value = '';
  busy(true, 'M4 edit agent is thinking…');
  try {
    const r = await jpost(`/api/project/${state.id}/edit`, { text });
    const ops = r.ops?.length ? `<code>${esc(JSON.stringify(r.ops))}</code>` : '';
    chat(r.ok ? 'a' : 'a err', `${esc(r.message)}${ops}<code>via ${esc(r.backend || '')}${r.seconds ? ` · ${r.seconds}s` : ''}</code>`);
    if (r.ok) { state.graph = r.graph; build(r.graph); renderRooms(); }
  } catch (err) { chat('a err', esc(err.message)); }
  finally { busy(false); }
};
$('undo').onclick = async () => { const r = await jpost(`/api/project/${state.id}/undo`); state.graph = r.graph; build(r.graph); renderRooms(); toast(r.message); };
$('refurnish').onclick = async () => {
  busy(true, 'M3 is generating furniture…');
  try { const r = await jpost(`/api/project/${state.id}/furnish`); state.graph = r.graph; build(r.graph); } catch (e) { toast(e.message); } finally { busy(false); }
};

// ---------------------------------------------------------------- exports
function download(blob, name) { const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000); }
function exportGroup() { const g = house.clone(true); g.remove(g.children.find((c) => c === labelGroup)); return g; }
$('glb').onclick = () => new GLTFExporter().parse(exportGroup(), (buf) => download(new Blob([buf], { type: 'model/gltf-binary' }), `naqsha3d_${state.id}.glb`), (e) => toast(String(e)), { binary: true });
$('obj').onclick = () => download(new Blob([new OBJExporter().parse(exportGroup())], { type: 'text/plain' }), `naqsha3d_${state.id}.obj`);
$('pdf').onclick = () => (location.href = `/api/project/${state.id}/pdf`);
$('json').onclick = () => (location.href = `/api/project/${state.id}/json`);
$('share').onclick = async () => { const url = `${location.origin}/view/${state.id}`; try { await navigator.clipboard.writeText(url); toast('Link copied: ' + url); } catch { toast(url, 8000); } };

// ---------------------------------------------------------------- boot
(async function boot() {
  try {
    state.status = await api('/api/status');
    const s = state.status;
    $('status').textContent = `M1 ${s.m1 ? '✓' : '✗'} · M2 ${s.m2 ? '✓' : '✗'} · M3 ${s.m3 ? '✓' : '✗'} · M4 ${s.agent === 'ready' ? 'LLM ✓' : 'rules'} · M5 ${s.textures.length} textures · ${s.device}`;
    for (const [k, [a, b]] of Object.entries(s.plots)) $('plot').add(new Option(`${k.replace('_', ' ')} (${a}×${b} ft)`, k));
    if (!s.m2) $('drop-text').textContent = 'M2 weights missing - put them in ./weights (see README)';
  } catch (e) { $('status').textContent = 'server unreachable'; }
  const m = location.pathname.match(/^\/view\/(\w+)/);
  if (m) {
    try { const r = await api(`/api/project/${m[1]}`); state.readOnly = new URLSearchParams(location.search).has('readonly'); show(r); setMode('orbit'); }
    catch (e) { toast('Project not found'); }
  }
})();
