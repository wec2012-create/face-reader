// Saved people live in this browser's own database, on this device only.
const VISIT_GAP = 30_000, SAVE_EVERY = 3000, MAX_PRINTS = 40;
const open = new Map();
let db;

const done = req => new Promise((ok, no) => { req.onsuccess = () => ok(req.result); req.onerror = () => no(req.error); });
const finished = tx => new Promise((ok, no) => { tx.oncomplete = ok; tx.onerror = tx.onabort = () => no(tx.error); });

export async function start() {
  const req = indexedDB.open('face-reader', 1);
  req.onupgradeneeded = () => {
    req.result.createObjectStore('people', { keyPath: 'id' });
    req.result.createObjectStore('visits', { keyPath: 'id' }).createIndex('person', 'person');
  };
  db = await done(req);
}

export const people = async () =>
  (await done(db.transaction('people').objectStore('people').getAll())).sort((a, b) => a.name.localeCompare(b.name));

export const visits = async id => {
  await flush();
  const list = await done(db.transaction('visits').objectStore('visits').index('person').getAll(id));
  return list.sort((a, b) => b.started - a.started);
};

export async function savePerson(person) {
  person.prints = person.prints.slice(-MAX_PRINTS);
  const tx = db.transaction('people', 'readwrite');
  tx.objectStore('people').put(person);
  await finished(tx);
}

export async function clearVisits(id) {
  open.delete(id);
  const tx = db.transaction('visits', 'readwrite');
  const keys = await done(tx.objectStore('visits').index('person').getAllKeys(id));
  keys.forEach(k => tx.objectStore('visits').delete(k));
  await finished(tx);
}

export async function deletePerson(id) {
  const tx = db.transaction('people', 'readwrite');
  tx.objectStore('people').delete(id);
  await finished(tx);
  await clearVisits(id);
}

export async function deleteEverything() {
  open.clear();
  const tx = db.transaction(['people', 'visits'], 'readwrite');
  tx.objectStore('people').clear();
  tx.objectStore('visits').clear();
  await finished(tx);
}

export function seen(id, emotion, now = Date.now()) {
  let v = open.get(id);
  if (!v || now - v.ended > VISIT_GAP) {
    if (v) write(v);
    v = { id: crypto.randomUUID(), person: id, started: now, ended: now, emotions: {}, saved: 0 };
    open.set(id, v);
  }
  const step = (now - v.ended) / 1000;
  if (step > 0 && step < 1.5) v.emotions[emotion] = (v.emotions[emotion] ?? 0) + step;
  v.ended = now;
  if (now - v.saved > SAVE_EVERY) { v.saved = now; write(v).catch(() => {}); }
}

async function write(v) {
  const { saved, ...row } = v;
  const tx = db.transaction('visits', 'readwrite');
  tx.objectStore('visits').put(structuredClone(row));
  await finished(tx);
}

export const flush = () => Promise.all([...open.values()].map(write));

// ---- backup ----
export async function backup() {
  await flush();
  const list = await people();
  const all = await done(db.transaction('visits').objectStore('visits').getAll());
  return JSON.stringify({ app: 'face-reader', version: 1, visits: all,
    people: list.map(p => ({ ...p, prints: p.prints.map(v => Array.from(v, x => +x.toFixed(6))) })) });
}

const text = (v, max) => String(v ?? '').slice(0, max);
const number = v => { if (!Number.isFinite(v)) throw new Error('bad number'); return v; };

export async function restore(json) {
  const data = JSON.parse(json);
  if (data?.app !== 'face-reader' || !Array.isArray(data.people) || !Array.isArray(data.visits)) throw new Error('not a backup');
  const list = data.people.map(p => ({
    id: text(p.id, 60), name: text(p.name, 80), notes: text(p.notes, 5000), added: number(p.added),
    photo: /^data:image\/jpeg;base64,[A-Za-z0-9+/=]+$/.test(p.photo) ? p.photo : '',
    prints: p.prints.slice(0, MAX_PRINTS).map(v => {
      if (v.length !== 128) throw new Error('bad face data');
      return Float32Array.from(v, number);
    }),
  }));
  const rows = data.visits.map(v => ({
    id: text(v.id, 60), person: text(v.person, 60), started: number(v.started), ended: number(v.ended),
    emotions: Object.fromEntries(Object.entries(v.emotions ?? {}).map(([k, s]) => [text(k, 20), number(s)])),
  }));
  const tx = db.transaction(['people', 'visits'], 'readwrite');
  list.forEach(p => tx.objectStore('people').put(p));
  rows.forEach(v => tx.objectStore('visits').put(v));
  await finished(tx);
  return list.length;
}
