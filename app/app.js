import * as store from './store.js';

const $ = id => document.getElementById(id);
const video = $('video'), photo = $('photo'), overlay = $('overlay'), sheet = $('sheet'), body = $('sheetbody');
const FILES = {     // exact sizes, so a half-finished download is never used
  wasm: ['lib/ort-wasm-simd-threaded.wasm', 14848852],
  yunet: ['models/yunet.onnx', 229689],
  sface: ['models/sface.onnx', 38688787],
  emotion: ['models/emotion.onnx', 16039595],
};
const MODEL_CACHE = 'face-reader-models-1';
let mode = 'home', facing = 'user', stream = null, faces = [], size = [1, 1], names = new Map(), session = 0;
let wasRunning = false, wakeLock = null;
const shown = new Map();       // smoothed box positions
let saveVisits = localStorage.getItem('visits') !== 'off';

// ---- small helpers ----
function el(tag, props = {}, ...children) {
  const { onclick, ...rest } = props;
  const e = Object.assign(document.createElement(tag), rest);
  if (onclick) e.addEventListener('click', onclick);
  e.append(...children);
  return e;
}
const when = t => {
  const d = new Date(t), days = Math.round((new Date().setHours(0, 0, 0, 0) - new Date(t).setHours(0, 0, 0, 0)) / 864e5);
  const day = days === 0 ? 'Today' : days === 1 ? 'Yesterday' : d.toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' });
  return `${day} ${d.toLocaleTimeString(undefined, { hour: 'numeric', minute: '2-digit' })}`;
};
const lasting = s => s < 60 ? `${Math.floor(s)} sec` : s < 3600 ? `${Math.floor(s / 60)} min` : `${Math.floor(s / 3600)} hr ${Math.floor(s % 3600 / 60)} min`;
const dataURL = blob => new Promise((ok, no) => {
  const r = new FileReader();
  r.onload = () => ok(r.result);
  r.onerror = () => no(r.error);
  r.readAsDataURL(blob);
});

// ---- worker ----
const waiting = new Map();
let calls = 0, worker = null, broken = null, inPage = null;
if (typeof OffscreenCanvas === 'function') {
  worker = new Worker('worker.js', { type: 'module' });
  worker.onmessage = ({ data }) => {
    const w = waiting.get(data.call);
    waiting.delete(data.call);
    data.error ? w.no(new Error(data.error)) : w.ok(data.result);
  };
  worker.onerror = () => {
    broken = new Error("The face models couldn't run. Close and reopen the page, and check that your phone is up to date.");
    waiting.forEach(w => w.no(broken));
    waiting.clear();
  };
} else {
  inPage = import('./worker.js');
}
async function ask(type, message = {}, transfer = []) {
  if (inPage) return (await inPage).handle({ type, ...message });
  if (broken) throw broken;
  return new Promise((ok, no) => {
    waiting.set(++calls, { ok, no });
    worker.postMessage({ type, call: calls, ...message }, transfer);
  });
}

let loaded = null;
function load() {
  loaded ??= loadModels().catch(e => { loaded = null; throw e; });
  return loaded;
}
async function loadModels() {
  const total = Object.values(FILES).reduce((n, [, s]) => n + s, 0), files = {};
  const cache = await caches.open(MODEL_CACHE).catch(() => null);
  let got = 0;
  $('loading').hidden = false;
  try {
    for (const [key, [path, bytes]] of Object.entries(FILES)) {
      let buffer = await (await cache?.match(path).catch(() => null))?.arrayBuffer();
      if (buffer?.byteLength !== bytes) {
        const response = await fetch(path);
        if (!response.ok) throw new Error('download');
        const reader = response.body.getReader(), all = new Uint8Array(bytes);
        let at = 0;
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          if (at + value.length > bytes) throw new Error('download');
          all.set(value, at);
          at += value.length;
          $('bar').value = (got + at) / total;
          $('loadtext').textContent = `Downloading once: ${Math.round((got + at) / 1e6)} of ${Math.round(total / 1e6)} MB`;
        }
        if (at !== bytes) throw new Error('download');
        buffer = all.buffer;
        await cache?.put(path, new Response(buffer.slice(0))).catch(() => {});
      }
      files[key] = buffer;
      got += bytes;
      $('bar').value = got / total;
    }
    $('loadtext').textContent = 'Getting ready…';
    await ask('load', { files }, Object.values(files));
  } catch (e) {
    throw e.message === 'download' || e instanceof TypeError
      ? new Error("The download didn't finish. Check your connection and try again.") : e;
  } finally {
    $('loading').hidden = true;
  }
}

// ---- modes ----
function show(next) {
  mode = next;
  $('home').hidden = next !== 'home';
  $('homepeople').hidden = next !== 'home';
  $('controls').hidden = next === 'home';
  video.hidden = next !== 'camera';
  photo.hidden = next !== 'photo';
  $('flip').disabled = next !== 'camera';
  faces = [];
  shown.clear();
  chips();
}

function release() {
  session++;
  stream?.getTracks().forEach(t => t.stop());
  stream = null;
  video.srcObject = null;
  wakeLock?.release().catch(() => {});
  wakeLock = null;
  store.flush().catch(() => {});
}

function goHome(message = '') {
  release();
  show('home');
  $('error').textContent = message;
}

const cameraProblem = e => ({
  NotAllowedError: 'Camera access is off. Allow it for this site in your phone\'s settings, then try again.',
  NotFoundError: 'No camera was found.',
  NotReadableError: 'Another app is using the camera. Close it and try again.',
}[e.name] ?? e.message);

async function startCamera() {
  release();
  const mine = session;
  $('error').textContent = '';
  $('start').disabled = $('pick').disabled = true;
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("This browser can't use the camera. Open the page in Safari.");
    const got = await navigator.mediaDevices.getUserMedia({
      audio: false, video: { facingMode: facing, width: { ideal: 1280 }, height: { ideal: 720 } } });
    if (mine !== session) return got.getTracks().forEach(t => t.stop());
    stream = got;
    video.srcObject = got;
    got.getVideoTracks()[0].addEventListener('ended', () => { if (stream === got) goHome('The camera stopped.'); });
    await load();
    if (mine !== session) return;
    await ask('reset');
    video.classList.toggle('mirror', facing === 'user');
    show('camera');
    await video.play();
    wakeLock = await navigator.wakeLock?.request('screen').catch(() => null);
    loop(mine);
  } catch (e) {
    if (mine === session) goHome(cameraProblem(e));
  } finally {
    $('start').disabled = $('pick').disabled = false;
  }
}

async function loop(mine) {
  let failures = 0;
  while (mine === session) {
    if (video.readyState < 2 || !video.videoWidth) { await new Promise(r => setTimeout(r, 50)); continue; }
    try {
      const image = await createImageBitmap(video);
      const result = await ask('frame', { image }, [image]);
      if (mine !== session) return;
      failures = 0;
      update(result, true);
    } catch (e) {
      if (++failures > 5 && mine === session) return goHome(e.message);
    }
    await new Promise(requestAnimationFrame);
  }
}

async function openPhoto(file) {
  release();
  const mine = session;
  $('error').textContent = '';
  try {
    const image = await createImageBitmap(file, { imageOrientation: 'from-image' })
      .catch(() => { throw new Error("That photo couldn't be opened."); });
    const scale = Math.min(1, 2048 / Math.max(image.width, image.height));
    photo.width = Math.round(image.width * scale);
    photo.height = Math.round(image.height * scale);
    photo.getContext('2d').drawImage(image, 0, 0, photo.width, photo.height);
    image.close();
    await load();
    if (mine !== session) return;
    show('photo');
    await readPhoto();
  } catch (e) {
    if (mine === session) goHome(e.message);
  }
}
async function readPhoto() {
  if (mode !== 'photo') return;
  const mine = session, image = await createImageBitmap(photo);
  const result = await ask('frame', { image, still: true }, [image]);
  if (mine === session) update(result, false);
}

function update(result, live) {
  faces = result.faces.map(f => ({ ...f, name: names.get(f.person) }));
  size = [result.width, result.height];
  window.lastMs = result.ms;
  if (live && saveVisits) faces.forEach(f => { if (f.name) store.seen(f.person, f.emotion); });
  chips();
}

// ---- drawing ----
function place(box) {
  const W = overlay.clientWidth, H = overlay.clientHeight;
  const s = (mode === 'camera' ? Math.max : Math.min)(W / size[0], H / size[1]);
  const w = box[2] * s, h = box[3] * s;
  let x = box[0] * s + (W - size[0] * s) / 2;
  if (mode === 'camera' && facing === 'user') x = W - x - w;
  return [x, box[1] * s + (H - size[1] * s) / 2, w, h];
}

function draw() {
  requestAnimationFrame(draw);
  const dpr = devicePixelRatio || 1, W = overlay.clientWidth, H = overlay.clientHeight;
  if (overlay.width !== Math.round(W * dpr) || overlay.height !== Math.round(H * dpr)) {
    overlay.width = Math.round(W * dpr);
    overlay.height = Math.round(H * dpr);
  }
  const g = overlay.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  if (mode === 'home') return;
  for (const id of shown.keys()) if (!faces.some(f => f.id === id)) shown.delete(id);
  g.font = '600 15px -apple-system, system-ui, sans-serif';
  g.textBaseline = 'middle';
  g.textAlign = 'center';
  const tags = [];
  for (const f of [...faces].sort((a, b) => a.box[1] - b.box[1])) {
    const to = place(f.box), from = shown.get(f.id) ?? to;
    const [x, y, w, h] = from.map((v, i) => v + (to[i] - v) * 0.4);
    shown.set(f.id, [x, y, w, h]);
    g.strokeStyle = f.name ? '#4cc38a' : '#d0d0ca';
    g.lineWidth = 3;
    g.beginPath();
    g.roundRect(x, y, w, h, 10);
    g.stroke();
    if (x + w / 2 < 0 || x + w / 2 > W) continue;      // cropped out of view, so no label
    let name = f.name ?? 'Unknown';
    if (name.length > 18) name = name.slice(0, 17) + '…';
    const fit = label => {
      const wide = g.measureText(label).width + 18, top = y - 34 < 4 ? y + h + 6 : y - 34;
      return [Math.min(Math.max(x + w / 2 - wide / 2, 4), Math.max(4, W - wide - 4)), top, wide];
    };
    const covers = (t, r) => t[0] < r[0] + r[2] && t[0] + t[2] > r[0] && t[1] < r[1] + r[3] && t[1] + 28 > r[1];
    let text = `${name}  ${f.emotion}`, tag = fit(text);
    if (tags.some(t => covers(tag, [...t, 28])) || faces.some(o => o !== f && covers(tag, place(o.box)))) {
      text = f.name ? name : f.emotion;                // crowded: the buttons below still show both
      tag = fit(text);
    }
    let [tx, ty, tw] = tag;
    for (let i = 0; i <= tags.length; i++) {
      const hit = tags.find(t => covers([tx, ty, tw], [...t, 28]));
      if (!hit) break;
      ty = hit[1] + 30;
    }
    tags.push([tx, ty, tw]);
    g.fillStyle = 'rgb(13 13 12 / .82)';
    g.beginPath();
    g.roundRect(tx, ty, tw, 28, 8);
    g.fill();
    g.fillStyle = '#f2f2ef';
    g.fillText(text, tx + tw / 2, ty + 14.5);
  }
}

const chipButtons = new Map();
function chips() {             // reuse buttons so a tap isn't lost when the list refreshes
  for (const [id, b] of chipButtons) if (!faces.some(f => f.id === id)) { b.remove(); chipButtons.delete(id); }
  for (const f of faces) {
    let b = chipButtons.get(f.id);
    if (!b) {
      b = el('button', { onclick: () => tapFace(f.id) });
      chipButtons.set(f.id, b);
      $('chips').append(b);
    }
    const text = f.name ? `${f.name}: ${f.emotion}` : `Add unknown: ${f.emotion}`;
    if (b.textContent !== text) b.textContent = text;
    b.classList.toggle('known', !!f.name);
  }
}

overlay.addEventListener('click', e => {
  const hit = faces.find(f => {
    const [x, y, w, h] = place(f.box);
    return e.clientX >= x - 12 && e.clientX <= x + w + 12 && e.clientY >= y - 12 && e.clientY <= y + h + 12;
  });
  if (hit) tapFace(hit.id);
});

// ---- sheets ----
let sheetUrl = null;
function openSheet(...content) {
  body.replaceChildren(...content);
  if (!sheet.open) sheet.showModal();
  sheet.scrollTop = 0;
}
sheet.addEventListener('close', () => { body.replaceChildren(); if (sheetUrl) URL.revokeObjectURL(sheetUrl); sheetUrl = null; });
sheet.addEventListener('click', e => { if (e.target === sheet) sheet.close(); });
const closeButton = (text = 'Close') => el('button', { textContent: text, onclick: () => sheet.close() });

async function tapFace(id) {
  const face = faces.find(f => f.id === id);
  if (!face) return;
  const snap = await ask('snapshot', { id }).catch(() => null);
  if (face.name) return personSheet(face.person, snap);
  if (snap) return addSheet(snap);
  openSheet(el('h2', { textContent: 'Move closer' }), el('p', { textContent: 'That face is too small or too brief to save.' }), closeButton());
}

function addSheet(snap, startName = '') {
  sheetUrl = URL.createObjectURL(snap.thumb);
  const name = el('input', { type: 'text', placeholder: 'Name', maxLength: 80, value: startName, autocomplete: 'off' });
  name.setAttribute('aria-label', 'Name');
  const notes = el('textarea', { placeholder: 'Notes (optional)', rows: 2, maxLength: 5000 });
  notes.setAttribute('aria-label', 'Notes');
  const consent = el('input', { type: 'checkbox' });
  const hint = el('p', { className: 'note', hidden: true });
  const save = el('button', { className: 'primary', textContent: 'Save', disabled: true });
  let existing = null, list = [];
  const check = () => {
    existing = list.find(p => p.name.toLowerCase() === name.value.trim().toLowerCase()) ?? null;
    hint.hidden = !existing;
    hint.textContent = existing ? `Adds these views to ${existing.name}, so they're recognised more reliably.` : '';
    notes.hidden = !!existing;
    save.disabled = !name.value.trim() || !consent.checked;
  };
  name.addEventListener('input', check);
  consent.addEventListener('change', check);
  store.people().then(p => { list = p; check(); });
  save.addEventListener('click', async () => {
    save.disabled = true;
    try {
      await store.savePerson(existing ? { ...existing, prints: [...existing.prints, ...snap.prints] } : {
        id: crypto.randomUUID(), name: name.value.trim(), notes: notes.value.trim(), added: Date.now(),
        photo: await dataURL(snap.thumb), prints: snap.prints });
      navigator.storage?.persist?.().catch(() => {});
      sheet.close();
      await changed();
    } catch (e) {
      hint.hidden = false;
      hint.textContent = `That couldn't be saved: ${e.message}`;
      save.disabled = false;
    }
  });
  openSheet(el('h2', { textContent: 'Who is this?' }),
    el('div', { className: 'row' }, el('img', { className: 'face', src: sheetUrl, alt: 'The face you tapped' }), el('div', { className: 'grow' }, name)),
    hint, notes,
    el('label', { className: 'check' }, consent, "They said it's OK to save their face (a parent's OK if they're a kid)"),
    save, closeButton('Cancel'));
}

async function personSheet(id, snap = null) {
  const person = (await store.people()).find(p => p.id === id);
  if (!person) return;
  const visits = await store.visits(id), totals = {};
  visits.forEach(v => Object.entries(v.emotions).forEach(([k, s]) => { totals[k] = (totals[k] ?? 0) + s; }));
  const sum = Object.values(totals).reduce((a, b) => a + b, 0);
  const name = el('input', { type: 'text', value: person.name, maxLength: 80, autocomplete: 'off' });
  name.setAttribute('aria-label', 'Name');
  const notes = el('textarea', { value: person.notes, placeholder: 'Notes', rows: 2, maxLength: 5000 });
  notes.setAttribute('aria-label', 'Notes');
  const problem = el('p', { className: 'note' });
  const content = [
    el('div', { className: 'row' }, el('img', { className: 'face', src: person.photo || 'icon-180.png', alt: '' }),
      el('div', { className: 'grow' }, name, el('p', { className: 'note', textContent: visits.length
        ? `Last seen: ${when(visits[0].ended)}. ${visits.length} visit${visits.length > 1 ? 's' : ''}, ${lasting(visits.reduce((n, v) => n + (v.ended - v.started) / 1000, 0))} on camera.`
        : 'Not seen on the live camera yet' }))),
    notes, problem,
  ];
  if (sum > 0) {
    const bars = el('dl', { className: 'bars' });
    Object.entries(totals).sort((a, b) => b[1] - a[1]).forEach(([k, s]) => {
      const share = s / sum, bar = el('i');
      bar.style.width = `${share * 80}%`;
      bars.append(el('dt', { textContent: k }), el('dd', { title: lasting(s) }, bar, share < 0.01 ? '<1%' : `${Math.round(share * 100)}%`));
    });
    content.push(el('h3', { textContent: "How they've looked (share of time)" }), bars);
  }
  if (visits.length) {
    content.push(el('h3', { textContent: 'Visits' }), el('ul', { className: 'visits' }, ...visits.slice(0, 50).map(v =>
      el('li', {}, el('span', { textContent: when(v.started) }), el('span', { textContent: lasting((v.ended - v.started) / 1000) })))));
  }
  content.push(el('button', { className: 'primary', textContent: 'Save', onclick: async () => {
    const wanted = name.value.trim();
    if (!wanted) return;
    if ((await store.people()).some(p => p.id !== id && p.name.toLowerCase() === wanted.toLowerCase())) {
      problem.textContent = 'Someone else already has that name.';
      return;
    }
    await store.savePerson({ ...person, name: wanted, notes: notes.value.trim() });
    sheet.close();
    changed();
  } }));
  if (snap) content.push(el('button', { textContent: 'Wrong person, or improve', onclick: () => addSheet(snap, person.name) }));
  content.push(
    el('button', { textContent: 'Clear visits', disabled: !visits.length, onclick: async () => {
      if (!confirm(`Delete all of ${person.name}'s visits? They'll still be recognised.`)) return;
      await store.clearVisits(id);
      personSheet(id, snap);
    } }),
    el('button', { className: 'danger', textContent: 'Delete person', onclick: async () => {
      if (!confirm(`Delete ${person.name}, including their face data, photo, notes and visits? This can't be undone.`)) return;
      names.delete(id);
      await store.deletePerson(id);
      sheet.close();
      changed();
    } }), closeButton());
  openSheet(...content);
}

async function peopleSheet(message = '') {
  const list = await store.people();
  const toggle = el('input', { type: 'checkbox', checked: saveVisits });
  toggle.addEventListener('change', () => { saveVisits = toggle.checked; localStorage.setItem('visits', saveVisits ? 'on' : 'off'); });
  openSheet(el('h2', { textContent: 'People' }),
    ...(message ? [el('p', { textContent: message })] : []),
    ...(list.length ? list.map(p => el('button', { className: 'person', onclick: () => personSheet(p.id) },
      el('img', { src: p.photo || 'icon-180.png', alt: '' }), el('span', { textContent: p.name })))
      : [el('p', { className: 'note', textContent: 'Nobody saved yet. Start the camera and tap a face to add someone.' })]),
    el('label', { className: 'check' }, toggle, 'Save when people are seen and how they looked'),
    el('p', { className: 'note', textContent: 'Saved only on this phone. Safari can clear it, so make a backup now and then. The backup file contains face data, so keep it private.' }),
    el('div', { className: 'row' },
      el('button', { className: 'grow', textContent: 'Back up', disabled: !list.length, onclick: backup }),
      el('button', { className: 'grow', textContent: 'Restore', onclick: () => $('restorefile').click() })),
    el('button', { className: 'danger', textContent: 'Delete everything', disabled: !list.length, onclick: async () => {
      if (!confirm("Delete every saved person and all visits? This can't be undone.")) return;
      names.clear();
      await store.deleteEverything();
      await changed();
      peopleSheet('Everything was deleted.');
    } }), closeButton());
}

async function backup() {
  const file = new File([await store.backup()], `face-reader-backup-${new Date().toISOString().slice(0, 10)}.json`, { type: 'application/json' });
  if (navigator.canShare?.({ files: [file] })) {
    try { await navigator.share({ files: [file] }); return; } catch (e) { if (e.name === 'AbortError') return; }
  }
  const url = URL.createObjectURL(file);
  el('a', { href: url, download: file.name }).click();
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

async function changed() {
  const list = await store.people();
  names = new Map(list.map(p => [p.id, p.name]));
  await ask('people', { people: list.map(({ id, prints }) => ({ id, prints })) });
  await readPhoto();
}

// ---- wiring ----
$('start').onclick = startCamera;
$('stop').onclick = () => goHome();
$('flip').onclick = () => { facing = facing === 'user' ? 'environment' : 'user'; startCamera(); };
$('pick').onclick = $('photobtn').onclick = () => $('file').click();
$('peoplebtn').onclick = $('homepeople').onclick = () => peopleSheet();
$('file').onchange = e => { const f = e.target.files[0]; e.target.value = ''; if (f) openPhoto(f); };
$('restorefile').onchange = async e => {
  const f = e.target.files[0];
  e.target.value = '';
  if (!f) return;
  let message;
  try {
    const n = await store.restore(await f.text());
    message = `Restored ${n} ${n === 1 ? 'person' : 'people'}.`;
    await changed();
  } catch { message = "That file isn't a Face Reader backup."; }
  peopleSheet(message);
};
document.addEventListener('visibilitychange', () => {   // the camera is never left on in the background
  if (document.hidden) {
    wasRunning = mode === 'camera';
    if (wasRunning) release();
  } else if (wasRunning) {
    wasRunning = false;
    startCamera();
  }
});

const standalone = navigator.standalone || matchMedia('(display-mode: standalone)').matches;
$('install').hidden = standalone || !/iPhone|iPad/.test(navigator.userAgent);
show('home');
draw();
try {
  await store.start();
  await changed();
} catch (e) {
  $('error').textContent = e === broken ? e.message : "Saving isn't available here. Private browsing can cause this.";
}
if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(() => {});
document.documentElement.dataset.ready = '1';
