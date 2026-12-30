"""Drives the site in WebKit (Safari's engine) as an iPhone.
Usage: python tools/test.py <folder of test photos> <output folder> [webkit|msedge] [live url]"""
import functools, http.server, json, sys, threading, time
from pathlib import Path
from playwright.sync_api import sync_playwright

photos, out = Path(sys.argv[1]), Path(sys.argv[2])
APP = Path(__file__).resolve().parent.parent / "app"
out.mkdir(exist_ok=True)

class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a): pass

engine = sys.argv[3] if len(sys.argv) > 3 else "webkit"
if len(sys.argv) > 4:
    server, url = None, sys.argv[4]
else:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(APP)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://localhost:{server.server_port}/"

def check(name, ok, extra=""):
    print("PASS" if ok else "FAIL", name, extra, flush=True)

FAKE_CAMERA = """
navigator.mediaDevices ??= {};
navigator.mediaDevices.getUserMedia = async c => {
  window.asked = c.video.facingMode;
  const im = new Image(); im.src = window.fakePhoto; await im.decode();
  const k = document.createElement('canvas'); k.width = 1280; k.height = 960; const g = k.getContext('2d'); let i = 0;
  const t = setInterval(() => { i++; g.drawImage(im, 40 * Math.sin(i / 30) - 40, -40, 1360, 1085); }, 33);
  const s = k.captureStream(30); window.fakeTrack = s.getVideoTracks()[0]; return s; };
0
"""
def wait(expression, timeout=30000):     # the page's security policy blocks Playwright's own wait_for_function
    end = time.time() + timeout / 1000
    while not page.evaluate(expression):
        if time.time() > end: raise TimeoutError(expression[:90])
        page.wait_for_timeout(40)

names = lambda: page.eval_on_selector_all("#chips button", "b => b.map(x => x.textContent)")

def photo(name):
    page.set_input_files("#file", str(photos / f"{name}.jpg"))
    page.wait_for_timeout(200)
    wait("document.querySelectorAll('#chips button').length > 0", timeout=60000)
    page.wait_for_timeout(500)

with sync_playwright() as p:
    browser = p.webkit.launch() if engine == "webkit" else p.chromium.launch(channel=engine)
    ctx = browser.new_context(**{**p.devices["iPhone 15 Pro Max"], "service_workers": "allow"})
    page = ctx.new_page()
    problems, outside = [], []
    page.on("pageerror", lambda e: problems.append(str(e)))
    page.on("console", lambda m: problems.append(m.text) if m.type == "error" else None)
    page.on("request", lambda r: outside.append(r.url) if not r.url.startswith((url, "blob:", "data:")) or r.method != "GET" else None)
    page.goto(url)
    wait("document.documentElement.dataset.ready")
    page.screenshot(path=out / "1-home.png")
    t = time.time(); photo("KSC-04pd1239")
    got = names(); check("7 faces, all unknown", len(got) == 7 and all("unknown" in g for g in got), f"{time.time()-t:.1f}s {got[:2]}")
    page.screenshot(path=out / "2-photo.png")
    # add everyone through the real form
    for i in range(7):
        page.locator("#chips button", has_text="Add unknown").first.click()
        save = page.locator("dialog button.primary"); save.wait_for()
        page.fill("dialog input[type=text]", f"Person {i + 1}")
        if i == 0:
            check("needs consent before saving", save.is_disabled()); page.screenshot(path=out / "3-add.png")
        page.check("dialog input[type=checkbox]"); save.click()
        wait(f"[...document.querySelectorAll('#chips button')].some(b => b.textContent.startsWith('Person {i + 1}:'))", timeout=15000)
    check("all 7 added and recognised", not any("unknown" in n for n in names()))
    photo("s114e6751"); got = [n.split(":")[0] for n in names()]
    check("same people in a different photo", len(set(got)) == 7 and all(g.startswith("Person") for g in got), names())
    for n in ("iss004-s-002", "iss073-s-002", "S83-29016"):
        photo(n); check(f"strangers stay unknown {n}", len(names()) >= 3 and all("unknown" in x for x in names()), len(names()))
    # reload: still there, no second download
    page.reload(); wait("document.documentElement.dataset.ready")
    t = time.time(); photo("s114e6751"); check("remembered after reopening", sum("Person" in n for n in names()) == 7, f"{time.time()-t:.1f}s")
    # camera
    import base64
    data = "data:image/jpeg;base64," + base64.b64encode((photos / "KSC-04pd1239.jpg").read_bytes()).decode()
    page.click("#stop"); page.evaluate("d => { window.fakePhoto = d }", data); page.evaluate(FAKE_CAMERA)
    can_fake = page.evaluate("'captureStream' in HTMLCanvasElement.prototype")
    if not can_fake: print("SKIP live camera: this browser can't fake one")
    else: page.click("#start")
    try:
        if not can_fake: raise StopIteration
        wait("[...document.querySelectorAll('#chips button')].filter(b => b.textContent.startsWith('Person')).length >= 3", timeout=20000)
        ms = []
        for _ in range(20): page.wait_for_timeout(200); ms.append(page.evaluate("window.lastMs"))
        check("live camera recognises people", True, f"{sum(ms)/len(ms):.0f} ms per frame here, {len(names())} faces")
        page.screenshot(path=out / "4-camera.png")
        page.click("#flip"); page.wait_for_timeout(1500); check("flip asks for back camera", page.evaluate("window.asked") == "environment")
        page.click("#stop"); check("stop turns the camera off", page.evaluate("fakeTrack.readyState") == "ended")
    except StopIteration: pass
    except Exception as e:
        check("live camera", False, str(e)[:200] + " | " + page.inner_text("#error")); page.screenshot(path=out / "4-camera.png")
    # people, visits, backup, delete, restore
    page.click("#homepeople"); page.locator("dialog .person").first.click(); page.wait_for_timeout(400)
    page.screenshot(path=out / "5-person.png")
    visits = page.evaluate("async () => { const s = await import('./store.js'); await s.start(); return (await Promise.all((await s.people()).map(p => s.visits(p.id)))).flat().length }")
    check("camera visits were saved", visits >= 3 or not can_fake, visits)
    saved = page.evaluate("async () => { const s = await import('./store.js'); return s.backup() }")
    check("backup holds everyone", len(json.loads(saved)["people"]) == 7, f"{len(saved)//1024} KB")
    page.on("dialog", lambda d: d.accept())
    page.locator("dialog button", has_text="Delete person").click(); page.wait_for_timeout(500)
    page.click("#homepeople"); page.wait_for_timeout(500); check("one person deleted", page.locator("dialog .person").count() == 6, page.locator("dialog .person").count())
    page.screenshot(path=out / "6-people.png")
    page.locator("dialog button", has_text="Delete everything").click(); page.wait_for_timeout(500)
    left = json.loads(page.evaluate("async () => { const s = await import('./store.js'); return s.backup() }"))
    check("delete everything leaves nothing", not left["people"] and not left["visits"])
    (out / "b.json").write_text(saved); page.set_input_files("#restorefile", str(out / "b.json")); page.wait_for_timeout(800)
    check("backup restores", page.locator("dialog .person").count() == 7)
    (out / "bad.json").write_text('{"app":"x"}'); page.set_input_files("#restorefile", str(out / "bad.json")); page.wait_for_timeout(400)
    check("bad backup refused", "isn't a Face Reader backup" in page.inner_text("dialog"))
    if server:
        page.wait_for_timeout(1000); server.shutdown(); server.server_close()
        try:
            page.reload(); wait("document.documentElement.dataset.ready", timeout=10000)
            photo("s114e6751"); check("works with no internet", sum("Person" in n for n in names()) == 7)
        except Exception as e: check("works with no internet", False, str(e)[:200])
        problems = [x for x in problems if "Failed to load resource" not in x and "Could not connect" not in x]
    # Playwright's own screenshot styling is blocked by the page's security policy in WebKit
    problems = [x for x in problems if not (engine == "webkit" and "Refused to apply a stylesheet" in x)]
    check("nothing sent anywhere else", not outside, outside[:3])
    check("no errors", not problems, problems[:5])
    browser.close()
