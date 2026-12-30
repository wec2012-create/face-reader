// Runs all face analysis. Images never leave this device.
// Normally a worker; iPhones older than iOS 16.4 load it straight into the page instead.
import * as ort from './lib/ort.wasm.bundle.min.mjs';

const EMOTIONS = ['Angry', 'Contempt', 'Disgusted', 'Afraid', 'Happy', 'Neutral', 'Sad', 'Surprised'];
const IGNORED = 1;                 // "Contempt" mostly fires on slight smiles
const MATCH = 0.50;                // similarity needed to call it the same person
const SWAP = 0.20;                 // below this, somebody else is now in that spot
const MIN_FACE = 40, MIN_EMOTION = 0.40, MIN_SCORE = 0.75, NMS = 0.3;
const RECOGNISE_EVERY = 400, EXPRESSION_EVERY = 160;
const MAX_JOBS = 3;                // face checks per live frame, so the picture stays responsive
const SFACE_POINTS = [38.2946, 51.6963, 73.5318, 51.5014, 56.0252, 71.7366, 41.5493, 92.3655, 70.7299, 92.2041];

let detector, recogniser, reader;
let people = [];                   // [{id, prints: [Float32Array]}]
let tracks = [], nextId = 1;

const makeCanvas = (w, h) => typeof OffscreenCanvas === 'function' ? new OffscreenCanvas(w, h)
  : Object.assign(document.createElement('canvas'), { width: w, height: h });
const canvas = (w, h) => makeCanvas(w, h).getContext('2d', { willReadFrequently: true });
const toJpeg = c => c.convertToBlob ? c.convertToBlob({ type: 'image/jpeg', quality: 0.85 })
  : new Promise(ok => c.toBlob(ok, 'image/jpeg', 0.85));
const small = canvas(32, 32), aligned = canvas(112, 112), level = canvas(224, 224);
let detectBuffer = new Float32Array(0);
const faceBuffer = new Float32Array(3 * 112 * 112), moodBuffer = new Float32Array(3 * 224 * 224);

async function load({ wasm, yunet, sface, emotion }) {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmBinary = wasm;
  ort.env.logLevel = 'error';
  const options = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
  detector = await ort.InferenceSession.create(new Uint8Array(yunet), options);
  recogniser = await ort.InferenceSession.create(new Uint8Array(sface), options);
  reader = await ort.InferenceSession.create(new Uint8Array(emotion), options);
}

async function run(session, tensor) {
  const out = await session.run({ [session.inputNames[0]]: tensor });
  tensor.dispose();
  return out;
}

async function detect(image, longSide) {
  const scale = Math.min(1, longSide / Math.max(image.width, image.height));
  const w = Math.round(image.width * scale), h = Math.round(image.height * scale);
  const W = Math.ceil(w / 32) * 32, H = Math.ceil(h / 32) * 32;
  if (small.canvas.width !== W || small.canvas.height !== H) { small.canvas.width = W; small.canvas.height = H; }
  small.setTransform(1, 0, 0, 1, 0, 0);
  small.fillStyle = '#000';
  small.fillRect(0, 0, W, H);
  small.imageSmoothingQuality = 'medium';
  small.drawImage(image, 0, 0, w, h);
  const px = small.getImageData(0, 0, W, H).data, n = W * H;
  if (detectBuffer.length !== 3 * n) detectBuffer = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {                     // this model wants blue, green, red
    detectBuffer[i] = px[i * 4 + 2];
    detectBuffer[n + i] = px[i * 4 + 1];
    detectBuffer[2 * n + i] = px[i * 4];
  }
  const out = await run(detector, new ort.Tensor('float32', detectBuffer, [1, 3, H, W]));
  const found = [];
  for (const s of [8, 16, 32]) {
    const cls = out['cls_' + s].data, obj = out['obj_' + s].data;
    const box = out['bbox_' + s].data, kps = out['kps_' + s].data, cols = W / s;
    for (let i = 0; i < cls.length; i++) {
      const score = Math.sqrt(Math.min(1, Math.max(0, cls[i])) * Math.min(1, Math.max(0, obj[i])));
      if (score < MIN_SCORE) continue;
      const c = i % cols, r = Math.floor(i / cols);
      const bw = Math.exp(box[i * 4 + 2]) * s, bh = Math.exp(box[i * 4 + 3]) * s;
      const points = [];
      for (let k = 0; k < 5; k++) {
        points.push((kps[i * 10 + 2 * k] + c) * s / scale, (kps[i * 10 + 2 * k + 1] + r) * s / scale);
      }
      found.push({
        score, points,
        box: [((c + box[i * 4]) * s - bw / 2) / scale, ((r + box[i * 4 + 1]) * s - bh / 2) / scale, bw / scale, bh / scale],
      });
    }
  }
  found.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const f of found) if (keep.every(k => iou(k.box, f.box) <= NMS)) keep.push(f);
  return keep;
}

function iou(a, b) {
  const x = Math.max(0, Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0]));
  const y = Math.max(0, Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1]));
  return x * y / (a[2] * a[3] + b[2] * b[3] - x * y + 1e-6);
}

const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

async function faceprint(image, points) {
  // Best rotate + scale + move that lines the five landmarks up with the model's template.
  let mx = 0, my = 0, ux = 0, uy = 0;
  for (let k = 0; k < 5; k++) {
    mx += points[2 * k] / 5; my += points[2 * k + 1] / 5;
    ux += SFACE_POINTS[2 * k] / 5; uy += SFACE_POINTS[2 * k + 1] / 5;
  }
  let a = 0, b = 0, d = 1e-9;
  for (let k = 0; k < 5; k++) {
    const sx = points[2 * k] - mx, sy = points[2 * k + 1] - my;
    const tx = SFACE_POINTS[2 * k] - ux, ty = SFACE_POINTS[2 * k + 1] - uy;
    a += sx * tx + sy * ty; b += sx * ty - sy * tx; d += sx * sx + sy * sy;
  }
  a /= d; b /= d;
  aligned.setTransform(1, 0, 0, 1, 0, 0);
  aligned.fillStyle = '#000';
  aligned.fillRect(0, 0, 112, 112);
  aligned.setTransform(a, b, -b, a, ux - a * mx + b * my, uy - b * mx - a * my);
  aligned.drawImage(image, 0, 0);
  const px = aligned.getImageData(0, 0, 112, 112).data, n = 112 * 112;
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) faceBuffer[c * n + i] = px[i * 4 + c];
  const out = await run(recogniser, new ort.Tensor('float32', faceBuffer, [1, 3, 112, 112]));
  const v = Float32Array.from(out[recogniser.outputNames[0]].data);
  const length = Math.sqrt(dot(v, v)) + 1e-9;
  return v.map(x => x / length);
}

async function expression(image, { box, points }) {
  const [x, y, w, h] = box, cx = x + w / 2, cy = y + h / 2;
  const angle = Math.atan2(points[3] - points[1], points[2] - points[0]);   // level the eyes
  const s = 224 / (Math.max(w, h) * 1.2), c = Math.cos(angle) * s, q = Math.sin(angle) * s;
  level.setTransform(1, 0, 0, 1, 0, 0);
  level.fillStyle = '#777';
  level.fillRect(0, 0, 224, 224);
  level.setTransform(c, -q, q, c, 112 - c * cx - q * cy, 112 + q * cx - c * cy);
  level.drawImage(image, 0, 0);
  const px = level.getImageData(0, 0, 224, 224).data, n = 224 * 224;
  const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) moodBuffer[k * n + i] = (px[i * 4 + k] / 255 - mean[k]) / std[k];
  const out = await run(reader, new ort.Tensor('float32', moodBuffer, [1, 3, 224, 224]));
  const logits = Array.from(out[reader.outputNames[0]].data);
  logits[IGNORED] = -Infinity;
  const top = Math.max(...logits), e = logits.map(v => Math.exp(v - top)), sum = e.reduce((p, v) => p + v, 0);
  return e.map(v => v / sum);
}

function associate(faces, now) {
  const pairs = [];
  tracks.forEach((t, ti) => faces.forEach((f, fi) => {
    const reach = Math.hypot(f.box[0] + f.box[2] / 2 - t.box[0] - t.box[2] / 2,
      f.box[1] + f.box[3] / 2 - t.box[1] - t.box[3] / 2) / Math.max(f.box[2], t.box[2], 1);
    const overlap = iou(t.box, f.box);
    if (overlap > 0.15 || reach < 0.6) pairs.push([overlap - reach, ti, fi]);
  }));
  pairs.sort((a, b) => b[0] - a[0]);
  const usedT = new Set(), usedF = new Set();
  for (const [, ti, fi] of pairs) {
    if (usedT.has(ti) || usedF.has(fi)) continue;
    usedT.add(ti); usedF.add(fi);
    Object.assign(tracks[ti], faces[fi], { seen: now });
  }
  faces.forEach((f, fi) => {
    if (!usedF.has(fi)) {
      tracks.push({ ...f, id: nextId++, seen: now, mood: null, prints: [], scores: new Map(),
        person: null, thumb: null, nextPrint: 0, nextMood: 0 });
    }
  });
}

async function recognise(image, t, now) {
  const v = await faceprint(image, t.points);
  if (t.prints.length && Math.max(...t.prints.map(p => dot(p, v))) < SWAP) {
    t.prints = []; t.scores.clear(); t.mood = null;
  }
  t.prints.push(v);                    // in memory only, unless this person is added
  if (t.prints.length > 8) t.prints.shift();
  const [x, y, w, h] = t.box, side = Math.max(w, h) * 1.4, s = 160 / side;
  t.thumb ??= makeCanvas(160, 160);
  const g = t.thumb.getContext('2d');
  g.setTransform(1, 0, 0, 1, 0, 0);
  g.fillStyle = '#222220';
  g.fillRect(0, 0, 160, 160);
  g.setTransform(s, 0, 0, s, 80 - s * (x + w / 2), 80 - s * (y + h / 2));
  g.drawImage(image, 0, 0);
  for (const p of people) {
    const best = Math.max(...p.prints.map(q => dot(q, v)));
    t.scores.set(p.id, t.scores.has(p.id) ? 0.6 * t.scores.get(p.id) + 0.4 * best : best);
  }
  t.nextPrint = now + RECOGNISE_EVERY;
}

async function guess(image, t, now) {
  const p = await expression(image, t);
  t.mood = t.mood ? t.mood.map((v, i) => 0.55 * v + 0.45 * p[i]) : p;
  t.nextMood = now + EXPRESSION_EVERY;
}

function assignNames(live) {           // best match wins; one person can't be two faces at once
  live.forEach(t => { t.person = null; });
  const pairs = live.flatMap(t => [...t.scores].filter(([, s]) => s >= MATCH).map(([id, s]) => [s, t, id]));
  pairs.sort((a, b) => b[0] - a[0]);
  const taken = new Set();
  for (const [, t, id] of pairs) if (t.person === null && !taken.has(id)) { t.person = id; taken.add(id); }
}

async function frame({ image, still }) {
  const now = performance.now();
  if (still) tracks = [];
  associate(await detect(image, still ? 1024 : 512), now);
  const live = tracks.filter(t => t.seen === now);
  const jobs = [];
  for (const t of live) {
    if (now >= t.nextPrint && Math.min(t.box[2], t.box[3]) >= MIN_FACE) jobs.push([t.nextPrint, recognise, t]);
    if (now >= t.nextMood) jobs.push([t.nextMood, guess, t]);
  }
  jobs.sort((a, b) => a[0] - b[0]);
  for (const [, job, t] of still ? jobs : jobs.slice(0, MAX_JOBS)) await job(image, t, now);
  assignNames(live);
  tracks = tracks.filter(t => now - t.seen < 1000 || still);
  const faces = live.map(t => {
    const i = t.mood ? t.mood.indexOf(Math.max(...t.mood)) : -1, p = i < 0 ? 0 : t.mood[i];
    return { id: t.id, box: t.box, person: t.person, ready: t.prints.length > 0,
      emotion: p >= MIN_EMOTION ? EMOTIONS[i] : 'Unsure', confidence: p };
  });
  return { faces, width: image.width, height: image.height, ms: performance.now() - now };
}

async function snapshot({ id }) {
  const t = tracks.find(t => t.id === id);
  if (!t || !t.prints.length) return null;
  const prints = [];                   // skip near-identical views
  for (const p of t.prints) if (prints.every(q => dot(p, q) < 0.985)) prints.push(p);
  return { thumb: await toJpeg(t.thumb), prints };
}

function setPeople(list) {
  people = list.filter(p => p.prints.length);
  for (const t of tracks) { t.scores.clear(); t.person = null; t.nextPrint = 0; }
}

export async function handle(data) {
  let result = null;
  try {
    if (data.type === 'load') await load(data.files);
    else if (data.type === 'frame') result = await frame(data);
    else if (data.type === 'snapshot') result = await snapshot(data);
    else if (data.type === 'people') setPeople(data.people);
    else if (data.type === 'reset') tracks = [];
  } finally {
    data.image?.close?.();
  }
  return result;
}

if (typeof document === 'undefined') {
  self.onmessage = async ({ data }) => {
    try {
      self.postMessage({ call: data.call, result: await handle(data) });
    } catch (e) {
      self.postMessage({ call: data.call, error: String(e?.message ?? e) });
    }
  };
}
