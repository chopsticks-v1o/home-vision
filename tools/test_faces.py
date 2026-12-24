"""
test_faces.py - box tests for faces.py (v13 face recognition). Synthetic pictures / embeddings ONLY:
no real faces, no camera frames, nothing written outside a temp folder.

Run it:   python3 tools/test_faces.py        (Windows: py -3.12 tools\\test_faces.py)

    a) YuNet decode + NMS: a hand-made head tensor with one face at a known place (+ a weaker duplicate)
    b) alignment: the template landmarks map to themselves; a scaled / turned / moved face comes back
    c) clustering: 3 synthetic identities -> 3 clusters; naming, track names, merge, forget, cap
    d) config/faces.json round trip in a temp dir: named people only, numbers only, forget, flag off
    e) API routes with a temp Faces (name / merge / rename / forget / crop) + this-PC-only checks
    f) the real models (HV_FACE_TEST_MODELS, default /workspace/hv-models13) on CPU on a random picture
"""
import io
import json
import math
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import faces as F  # noqa: E402

failures = 0
TMP = Path(tempfile.mkdtemp(prefix="hv-faces-test-"))


def check(what, ok):
    global failures
    print(("ok   " if ok else "FAIL ") + what)
    failures += not ok
    return ok


def ident(seed):
    return F.unit(np.random.default_rng(seed).standard_normal(128))


def noisy(base, rng, k=0.8):
    return F.unit(base + rng.standard_normal(128) / math.sqrt(128) * k)


def jpeg(seed=0, size=96):
    """A synthetic thumbnail (coloured noise) - stands in for a face crop."""
    from PIL import Image
    a = np.random.default_rng(seed).integers(0, 255, (size, size, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG")
    return buf.getvalue()


def res(e, q=1.0, seed=0):
    return {"emb": e, "q": q, "crop": jpeg(seed)}


# ---- a) decode + NMS -------------------------------------------------------------------
def test_decode():
    outs = {}
    for s in (8, 16, 32):
        n = (640 // s) ** 2
        outs[f"cls_{s}"] = np.zeros((1, n, 1), np.float32)
        outs[f"obj_{s}"] = np.zeros((1, n, 1), np.float32)
        outs[f"bbox_{s}"] = np.zeros((1, n, 4), np.float32)
        outs[f"kps_{s}"] = np.zeros((1, n, 10), np.float32)
    s, row, col = 16, 10, 20
    i = row * 40 + col
    outs["cls_16"][0, i, 0], outs["obj_16"][0, i, 0] = 0.95, 0.9
    outs["bbox_16"][0, i] = [0.5, 0.5, math.log(4), math.log(5)]          # centre (328, 168), 64 x 80
    outs["kps_16"][0, i] = [-1, -1, 2, -1, 0.5, 0.5, -0.5, 2, 1.5, 2]
    j = i + 1                                                              # weaker duplicate one cell right
    outs["cls_16"][0, j, 0], outs["obj_16"][0, j, 0] = 0.8, 0.8
    outs["bbox_16"][0, j] = [-0.4, 0.5, math.log(4), math.log(5)]
    outs["cls_32"][0, 5, 0], outs["obj_32"][0, 5, 0] = 1.7, 0.2            # clamped to 1 -> sqrt(0.2) < 0.6: dropped
    f = F.decode_yunet(outs)
    check(f"decode: one face after NMS (got {len(f)})", len(f) == 1)
    if len(f):
        x, y, w, h = f[0, :4]
        check(f"decode: box {x:.1f},{y:.1f} {w:.1f}x{h:.1f} == 296,128 64x80", np.allclose([x, y, w, h], [296, 128, 64, 80], atol=1e-3))
        want = np.array([(col - 1) * s, (row - 1) * s, (col + 2) * s, (row - 1) * s, (col + 0.5) * s, (row + 0.5) * s,
                         (col - 0.5) * s, (row + 2) * s, (col + 1.5) * s, (row + 2) * s])
        check("decode: landmarks at (col+k)*stride, (row+k)*stride", np.allclose(f[0, 4:14], want, atol=1e-3))
        check(f"decode: score sqrt(cls*obj) = {f[0, 14]:.4f}", abs(f[0, 14] - math.sqrt(0.95 * 0.9)) < 1e-5)
    far = dict(outs)
    far["bbox_16"] = outs["bbox_16"].copy()
    far["bbox_16"][0, j] = [8, 0.5, math.log(4), math.log(5)]              # same score, no overlap -> kept
    check("decode: a non-overlapping second face is kept", len(F.decode_yunet(far)) == 2)
    junk = {k: np.random.default_rng(1).uniform(-50, 50, v.shape).astype(np.float32) for k, v in outs.items()}
    with np.errstate(all="raise"):
        g = F.decode_yunet(junk)
    check(f"decode: garbage heads -> {g.shape} array, finite, <= 50 faces", g.ndim == 2 and g.shape[1] == 15 and len(g) <= 50 and np.isfinite(g).all())


# ---- b) alignment ----------------------------------------------------------------------
def pattern(n=112):
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    a = np.stack([xx * 2, yy * 2, 128 + 60 * np.sin(xx / 7) * np.cos(yy / 9)], -1)
    return np.clip(a, 0, 255).astype(np.uint8)


def test_align():
    T = np.array(F.TEMPLATE)
    M = F.similarity(T, T)
    check("align: template -> template is the identity", np.allclose(M, [[1, 0, 0], [0, 1, 0]], atol=1e-9))
    P = pattern()
    out = F.align(P, T)
    check(f"align: picture with template landmarks comes back unchanged (max diff {np.abs(out.astype(int) - P).max()})",
          np.abs(out.astype(int) - P).max() <= 1)
    from PIL import Image
    sc, ang, t = 2.3, math.radians(25), np.array([150.0, 90.0])          # template -> picture
    R = sc * np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    kps = T @ R.T + t
    Ri = np.linalg.inv(R)
    inv = np.hstack([Ri, (-Ri @ t)[:, None]])                              # picture -> template (PIL wants output -> input)
    big = np.asarray(Image.fromarray(P).transform((420, 420), Image.AFFINE, tuple(inv.ravel()), resample=Image.BILINEAR))
    M = F.similarity(kps, T)
    err = np.abs((kps @ M[:, :2].T + M[:, 2]) - T).max()
    check(f"align: recovered transform maps the landmarks onto the template (err {err:.2e} px)", err < 1e-6)
    back = F.align(big, kps)
    d = np.abs(back.astype(int) - P)[10:-10, 10:-10].mean()
    check(f"align: scaled 2.3x + turned 25 deg face comes back (mean diff {d:.2f})", d < 4)
    good = [(40, 50), (72, 50), (56, 70), (44, 90), (70, 90)]
    check("gate: frontal face passes", F.frontal(good))
    check("gate: nose outside the eyes fails", not F.frontal([(40, 50), (72, 50), (80, 70), (44, 90), (70, 90)]))
    c, s_ = math.cos(math.radians(45)), math.sin(math.radians(45))
    tilt = [(56 + (x - 56) * c - (y - 70) * s_, 70 + (x - 56) * s_ + (y - 70) * c) for x, y in good]
    check("gate: 45 deg tilt fails", not F.frontal(tilt))
    flat, noise = np.full((112, 112), 120.0), np.random.default_rng(0).uniform(0, 255, (112, 112))
    check(f"gate: blur check flat={F.laplacian_var(flat):.1f} noise={F.laplacian_var(noise):.0f}",
          F.laplacian_var(flat) == 0 and F.laplacian_var(noise) > 1000)


# ---- c) clustering ---------------------------------------------------------------------
def test_clusters():
    fc = F.Faces(TMP / "c.json", persist=False, enabled=True)
    bases = [ident(s) for s in (11, 12, 13)]
    rng = np.random.default_rng(5)
    got = {}
    for k in range(60):
        who = k % 3
        cid = fc.observe(noisy(bases[who], rng), res(None, q=k), "kitchen", 1000 + k)
        got.setdefault(who, set()).add(cid)
    unknown = [c for c in fc.clusters.values() if not c["name"]]
    check(f"clusters: 3 identities x 20 noisy faces -> {len(unknown)} clusters", len(unknown) == 3)
    check("clusters: each identity always lands in its own cluster", all(len(v) == 1 for v in got.values())
          and len(set().union(*got.values())) == 3)
    ca, cb, cc = (next(iter(got[i])) for i in range(3))
    check("clusters: counts 20 each, best crop kept", all(fc.clusters[c]["count"] == 20 and fc.clusters[c]["crop"] for c in (ca, cb, cc)))
    fc.name_cluster(ca, "  Ali\x07ce\n ")
    check("name: control characters stripped -> 'Alice'", "Alice" in fc.named and fc.name_of(ca) == "Alice")
    cid = fc.observe(noisy(bases[0], rng), res(None), "office", 2000)
    check("name: a later face of that person is labelled Alice", fc.name_of(cid) == "Alice" and cid == ca)
    for bad in ("", "x" * 41, "c12", 5):
        try:
            fc.name_cluster(cb, bad)
            check(f"name: {bad!r} refused", False)
        except ValueError:
            check(f"name: {str(bad)[:12]!r} refused", True)
    # a person track: gets the name, keeps it through one odd face, switches after two
    t = {"id": "p1"}
    for k in range(3):
        fc.assign(t, res(noisy(bases[0], rng)), "office", 3000 + k)
    check(f"track: named Alice after faces on it (n={t.get('face_n')})", t.get("name") == "Alice" and t["face_n"] == 3)
    check("track: named + checked -> not looked at again for a while", not fc.wants(t, 3005) and fc.wants(t, 3002 + F.RECHECK_S + 1))
    fc.assign(t, res(noisy(bases[1], rng)), "office", 3010)
    check("track: one face of somebody else -> still Alice", t["name"] == "Alice")
    fc.assign(t, res(noisy(bases[1], rng)), "office", 3011)
    check("track: two in a row -> switches (unknown now)", t["name"] is None and t["face_cluster"] == cb)
    # the track average re-identifies a weak single face
    t2 = {"id": "p2"}
    fc.assign(t2, res(noisy(bases[0], rng, 0.5)), "hall", 4000)
    weak = F.unit(bases[0] + rng.standard_normal(128) / math.sqrt(128) * 2.2)       # cos ~0.4 on its own
    fc.assign(t2, res(weak), "hall", 4001)
    check("track: running mean keeps the name on a weak face", t2["name"] == "Alice")
    # merge: unknown into unknown, unknown into a person, person into person
    fc.merge(cc, cb)
    check("merge: cluster into cluster -> one cluster, counts add up", cc not in fc.clusters and fc.clusters[cb]["count"] >= 40)
    check("merge: tracks on the old cluster follow it", fc.resolve(cc) == cb)
    fc.name_cluster(cb, "Bob")
    fc.merge("Bob", "Alice")
    check("merge: person into person -> only Alice left", set(fc.named) == {"Alice"} and fc.name_of(cb) == "Alice")
    fc.rename("Alice", "Alicia")
    check("rename: track names follow", fc.name_of(t2["face_cluster"]) == "Alicia" and fc.name_of(ca) == "Alicia")
    fc.forget(name="Alicia")
    check("forget: person gone, track name gone", not fc.named and fc.name_of(t2["face_cluster"]) is None)
    fc2 = F.Faces(TMP / "c2.json", persist=False, enabled=True)
    for s in range(60):
        fc2.observe(ident(100 + s), res(None), "hall", 5000 + s)
    check(f"cap: 60 strangers -> {len(fc2.clusters)} clusters (<= {F.MAX_CLUSTERS})", len(fc2.clusters) == F.MAX_CLUSTERS)
    try:
        fc2.forget(cid="c1")
        check("forget: dropped cluster -> KeyError", False)
    except KeyError:
        check("forget: dropped cluster -> KeyError", True)
    last = max(fc2.clusters, key=lambda c: int(c[1:]))
    fc2.forget(cid=last)
    check("forget: cluster removed", last not in fc2.clusters and fc2.crop_jpeg(last) is None)


# ---- d) persistence --------------------------------------------------------------------
def test_persist():
    store = TMP / "p" / "faces.json"
    fc = F.Faces(store, persist=True, enabled=True)
    rng = np.random.default_rng(9)
    a, b, c = ident(21), ident(22), ident(23)
    for k in range(10):
        for base in (a, b, c):
            fc.observe(noisy(base, rng), res(None, seed=k), "kitchen", 100 + k)
    check("persist: nothing written before anyone is named", not store.exists())
    ca = fc.best_cluster(a)[0]
    cb = fc.best_cluster(b)[0]
    fc.name_cluster(ca, "Alice")
    fc.name_cluster(cb, "Bob")
    raw = store.read_text(encoding="utf-8")
    doc = json.loads(raw)
    names = [p["name"] for p in doc["people"]]
    check(f"persist: only named people saved {names}", names == ["Alice", "Bob"] and doc["version"] == 1)
    allowed = {"name", "embedding", "count", "updated"}
    numbers = all(set(p) == allowed and len(p["embedding"]) == 128 and all(isinstance(v, float) for v in p["embedding"])
                  and isinstance(p["count"], int) and isinstance(p["updated"], float) for p in doc["people"])
    check("persist: numbers only (name, 128 floats, count, updated)", numbers)
    check("persist: no picture data in the file", all(k not in raw for k in ("crop", "jpeg", "/9j/", "base64", "kitchen")) and len(raw) < 20000)
    check("persist: no temp file left", not list(store.parent.glob("*.tmp")))
    fc2 = F.Faces(store, persist=True, enabled=True)
    cos = float(np.dot(fc2.named["Alice"]["emb"], fc.named["Alice"]["emb"]))
    check(f"persist: reload -> same people, same centre (cos {cos:.6f})", set(fc2.named) == {"Alice", "Bob"} and cos > 0.99999)
    check("persist: reloaded people have no pictures", not fc2.clusters)
    cid = fc2.observe(noisy(a, rng), res(None), "office", 500)
    check("persist: after restart a new face of Alice is labelled", fc2.name_of(cid) == "Alice")
    fc2.saved_at, before = 0, store.stat().st_mtime_ns
    time.sleep(0.01)
    fc2.observe(noisy(a, rng), res(None), "office", 501)
    check("persist: drifting centre saved (at most once a minute)", store.stat().st_mtime_ns != before)
    before = store.stat().st_mtime_ns
    fc2.observe(noisy(a, rng), res(None), "office", 502)
    check("persist: not again within the minute", store.stat().st_mtime_ns == before)
    fc2.forget(name="Bob")
    doc = json.loads(store.read_text(encoding="utf-8"))
    check("persist: forget removes Bob from faces.json at once", [p["name"] for p in doc["people"]] == ["Alice"])
    off = TMP / "off" / "faces.json"
    fo = F.Faces(off, persist=False, enabled=True)
    for k in range(5):
        fo.observe(noisy(a, rng), res(None), "kitchen", k)
    fo.name_cluster(next(iter(fo.clusters)), "Alice")
    fo.rename("Alice", "Al")
    fo.forget(name="Al")
    check("persist off: nothing ever written", not off.exists() and not off.parent.exists())
    bad = TMP / "bad.json"
    bad.write_text('{"version": 1, "people": [{"name": "X", "embedding": [1, 2]}, {"name": "\\u0007", "embedding": ' + json.dumps([0.1] * 128) + "}]}")
    check("persist: a broken / odd file loads nobody (no crash)", not F.Faces(bad, persist=True, enabled=True).named)


# ---- e) API routes ---------------------------------------------------------------------
def test_api():
    import server
    from http.server import ThreadingHTTPServer
    store = TMP / "api" / "faces.json"
    fc = F.Faces(store, persist=True, enabled=True)
    rng = np.random.default_rng(3)
    a, b, c = ident(31), ident(32), ident(33)
    for k in range(6):
        for i, base in enumerate((a, b, c)):
            fc.observe(noisy(base, rng), res(None, q=k, seed=10 * i + k), "kitchen", time.time())
    ca, cb, cc = (fc.best_cluster(x)[0] for x in (a, b, c))
    server.FACES = fc
    server.Handler.log_message = lambda *a: None          # quiet test output
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    httpd.daemon_threads = True
    port = httpd.server_address[1]
    server.CORS_ORIGINS.update(server.allowed_origins(port))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"

    def call(path, body=None, headers=None, ctype="application/json"):
        h = dict(headers or {})
        data = None
        if body is not None:
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            h["Content-Type"] = ctype
        req = urllib.request.Request(base + path, data=data, method="POST" if body is not None else "GET", headers=h)
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, r.headers, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers, e.read()

    try:
        st, hd, body = call("/api/faces")
        d = json.loads(body)
        check(f"api: GET /api/faces -> {st}, {len(d['clusters'])} clusters, no-store", st == 200 and len(d["clusters"]) == 3
              and hd.get("Cache-Control") == "no-store" and d["persist"] is True and d["models"] == "waiting for perception")
        text = body.decode()
        check("api: no embeddings / pictures in the JSON", all(k not in text for k in ("emb", '"crop"', "/9j/", "JFIF")) and len(text) < 5000)
        st, hd, img = call(f"/api/faces/crop/{ca}")
        check(f"api: crop -> {st} {hd.get('Content-Type')} {hd.get('Cache-Control')}", st == 200 and hd.get("Content-Type") == "image/jpeg"
              and hd.get("Cache-Control") == "no-store" and img[:2] == b"\xff\xd8")
        for path in ("/api/faces/crop/c999", "/api/faces/crop/..%2F..%2Fetc", "/api/faces/crop/f1", "/api/faces/nope"):
            st, *_ = call(path)
            check(f"api: {path} -> {st}", st == 404)
        evil = {"Origin": "http://evil.example"}
        for path in ("/api/faces", f"/api/faces/crop/{ca}"):
            st, *_ = call(path, headers=evil)
            check(f"api: {path} from another web site -> {st}", st == 403)
            st, *_ = call(path, headers={"Sec-Fetch-Site": "cross-site"})
            check(f"api: {path} embedded by another web site -> {st}", st == 403)
        st, *_ = call(f"/api/faces/crop/{ca}", headers={"Origin": server.VERCEL_PREVIEW_ORIGINS[0]})
        check(f"api: crop from the Vercel preview origin -> {st} (this PC's page only)", st == 403)
        st, *_ = call("/api/faces/name", {"id": ca, "name": "Alice"}, headers=evil)
        check(f"api: POST name from another web site -> {st}", st == 403 and not fc.named)
        st, *_ = call("/api/faces/name", {"id": ca, "name": "Alice"}, headers={"Sec-Fetch-Site": "cross-site"})
        check(f"api: POST name marked cross-site -> {st}", st == 403 and not fc.named)
        st, *_ = call("/api/faces/name", b"id=c1&name=Alice", ctype="application/x-www-form-urlencoded")
        check(f"api: POST as a form (not JSON) -> {st}", st == 415)
        st, _, body = call("/api/faces/name", {"id": ca, "name": "x" * 41})
        check(f"api: 41-char name -> {st}", st == 400)
        st, *_ = call("/api/faces/name", {"id": "c999", "name": "Alice"})
        check(f"api: name an unknown cluster id -> {st}", st == 404)
        st, *_ = call("/api/faces/name", {"id": ca, "name": ["Alice"]})
        check(f"api: name that isn't text -> {st}", st == 400)
        st, _, body = call("/api/faces/name", {"id": ca, "name": "Ali\u0000ce\t"})
        check(f"api: name -> {st} {json.loads(body)}", st == 200 and json.loads(body)["name"] == "Alice" and "Alice" in fc.named)
        check("api: naming wrote faces.json", store.exists() and json.loads(store.read_text())["people"][0]["name"] == "Alice")
        st, *_ = call("/api/faces/merge", {"from": cb, "to": cc})
        check(f"api: merge cluster into cluster -> {st}", st == 200 and cb not in fc.clusters)
        st, *_ = call("/api/faces/merge", {"from": cc, "to": "Alice"})
        check(f"api: merge cluster into Alice -> {st}", st == 200 and fc.name_of(cc) == "Alice")
        st, *_ = call("/api/faces/merge", {"from": "Alice", "to": "Alice"})
        check(f"api: merge into itself -> {st}", st == 400)
        st, *_ = call("/api/faces/rename", {"name": "Alice", "new_name": "Chopsticks"})
        check(f"api: rename -> {st}", st == 200 and set(fc.named) == {"Chopsticks"})
        st, *_ = call("/api/faces/rename", {"name": "Nobody", "new_name": "X"})
        check(f"api: rename a stranger -> {st}", st == 404)
        d = json.loads(call("/api/faces")[2])
        check(f"api: named list {d['named']}", [p["name"] for p in d["named"]] == ["Chopsticks"])
        st, *_ = call("/api/faces/forget", {"name": "Chopsticks"})
        check(f"api: forget Chopsticks -> {st}, gone from faces.json", st == 200 and not fc.named and json.loads(store.read_text())["people"] == [])
        st, *_ = call("/api/faces/forget", {"id": "c999"})
        check(f"api: forget unknown cluster -> {st}", st == 404)
        # this-PC-only also means the client address (the server only listens on 127.0.0.1 anyway)
        far = SimpleNamespace(headers={}, client_address=("192.168.1.20", 5000), server=SimpleNamespace(server_port=port))
        far.local_only = lambda: server.Handler.local_only(far)
        near = SimpleNamespace(headers={}, client_address=("127.0.0.1", 5000), server=SimpleNamespace(server_port=port))
        near.local_only = lambda: server.Handler.local_only(near)
        check("api: another computer on the network -> refused", not server.Handler.face_local(far) and server.Handler.face_local(near))
        # /api/reality people carry the name, nothing else about the face
        import perception as P
        R = P.Reality(None, lambda: [], None, None, approx_file=TMP / "approx.json", faces_file=TMP / "r.json")
        R.faces = fc
        fc.name_cluster(fc.observe(noisy(a, rng), res(None), "kitchen", time.time()), "Alice")
        cid = fc.observe(noisy(a, rng), res(None), "kitchen", time.time())
        R.people["p1"] = {"id": "p1", "cls": "person", "x": 1, "y": 2, "seen": time.time(), "face_cluster": cid,
                          "_face_sum": noisy(a, rng), "face_n": 3, "name": "Alice"}
        R.people["p2"] = {"id": "p2", "cls": "person", "x": 5, "y": 2, "seen": time.time()}
        s = R.summary()
        p1 = next(p for p in s["people"] if p["id"] == "p1")
        p2 = next(p for p in s["people"] if p["id"] == "p2")
        check(f"reality: people[] gets the name {p1.get('name')!r}", p1.get("name") == "Alice" and "name" not in p2)
        check("reality: no face numbers in /api/reality", not any(k.startswith(("_face", "face")) for p in s["people"] for k in p))
        json.dumps(s)
    finally:
        httpd.shutdown()
        server.FACES = None


# ---- f) the real models --------------------------------------------------------------------
def cartoon(W, H, cx, cy, r, seed=0):
    """A hand-drawn cartoon face (ellipse, eyes, nose, mouth) on a plain wall - not a real person."""
    from PIL import Image, ImageDraw, ImageFilter
    im = Image.new("RGB", (W, H), (90, 110, 130))
    d = ImageDraw.Draw(im)
    d.ellipse([cx - r, cy - int(r * 1.3), cx + r, cy + int(r * 1.3)], fill=(225, 180, 150))
    for ex in (-0.4, 0.4):
        d.ellipse([cx + ex * r - r * 0.15, cy - r * 0.43, cx + ex * r + r * 0.15, cy - r * 0.27], fill=(255, 255, 255))
        d.ellipse([cx + ex * r - r * 0.07, cy - r * 0.42, cx + ex * r + r * 0.07, cy - r * 0.28], fill=(40, 30, 20))
        d.line([cx + ex * r - r * 0.2, cy - r * 0.6, cx + ex * r + r * 0.2, cy - r * 0.6], fill=(60, 40, 30), width=max(2, r // 12))
    d.polygon([(cx, cy - r * 0.2), (cx - r * 0.12, cy + r * 0.2), (cx + r * 0.12, cy + r * 0.2)], fill=(200, 150, 120))
    d.chord([cx - r * 0.35, cy + r * 0.35, cx + r * 0.35, cy + r * 0.75], 0, 180, fill=(150, 60, 60))
    a = np.asarray(im.filter(ImageFilter.GaussianBlur(1))).astype(np.int16)
    a += np.random.default_rng(seed).integers(-6, 7, a.shape, dtype=np.int16)          # a little sensor noise
    return np.clip(a, 0, 255).astype(np.uint8)


def test_models():
    folder = Path(os.environ.get("HV_FACE_TEST_MODELS", "/workspace/hv-models13"))
    fc = F.Faces(TMP / "m.json", persist=False, enabled=True)
    empty = TMP / "no-models"
    empty.mkdir(exist_ok=True)
    check("models: missing files -> off, 'models missing', no crash", not fc.load_models(empty) and fc.state == "models missing" and not fc.ready())
    if not any((folder / n).exists() for n in F.DETECT_FILES):
        print(f"skip real models: none in {folder} (set HV_FACE_TEST_MODELS)")
        return
    t0 = time.perf_counter()
    ok = fc.load_models(folder, ["CPUExecutionProvider"])
    check(f"models: loaded on {fc.models.provider if ok else '-'} in {(time.perf_counter() - t0) * 1000:.0f} ms", ok and fc.state == "ok")
    if not ok:
        return
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    fc.models.detect(img)                                               # warm-up
    t0 = time.perf_counter()
    for _ in range(5):
        f = fc.models.detect(img)
    det_ms = (time.perf_counter() - t0) * 200
    check(f"models: YuNet on a random 1280x720 picture -> {f.shape} faces, {det_ms:.1f} ms", f.ndim == 2 and f.shape[1] == 15)
    face = rng.integers(0, 255, (112, 112, 3), dtype=np.uint8)
    fc.models.embed(face)
    t0 = time.perf_counter()
    for _ in range(5):
        e = fc.models.embed(face)
    emb_ms = (time.perf_counter() - t0) * 200
    check(f"models: SFace -> {e.shape}, |e| = {np.linalg.norm(e):.4f}, {emb_ms:.1f} ms", e.shape == (128,) and abs(np.linalg.norm(e) - 1) < 1e-4)
    t0 = time.perf_counter()
    r, why = fc.analyze(img, [500, 100, 760, 700])
    check(f"models: person box on noise -> {why!r} ({(time.perf_counter() - t0) * 1000:.1f} ms)", r is None and why in ("no face", "low score", "not frontal", "small", "blurry"))
    # a drawn cartoon face: YuNet must find it where it was drawn (checks decode + letterbox maths end to end)
    cx, cy, r = 640, 220, 60
    pic = cartoon(1280, 720, cx, cy, r)
    f = fc.models.detect(pic)
    if check(f"models: cartoon face found ({len(f)} faces, score {f[0, 14] if len(f) else 0:.2f})", len(f) >= 1):
        k = f[0, 4:14].reshape(5, 2)
        want = [(cx - 0.4 * r, cy - 0.35 * r), (cx + 0.4 * r, cy - 0.35 * r), (cx, cy + 0.1 * r)]
        err = max(math.hypot(*(k[i] - want[i])) for i in range(3))
        check(f"models: eyes + nose landmarks within {err:.1f} px of the drawing (r = {r})", err < 0.25 * r)
    box = [cx - 2 * r, cy - 1.6 * r, cx + 2 * r, cy - 1.6 * r + 7.5 * r]      # a person standing under that head
    t0 = time.perf_counter()
    r1, why = fc.analyze(pic, box)
    one_ms = (time.perf_counter() - t0) * 1000
    check(f"models: analyze the person box -> {why!r} ({one_ms:.1f} ms) w={r1 and r1['w']} sharp={r1 and r1['sharp']}",
          why == "ok" and r1["emb"].shape == (128,) and r1["crop"][:2] == b"\xff\xd8")
    if r1:
        from PIL import Image
        th = Image.open(io.BytesIO(r1["crop"]))
        check(f"models: thumbnail {th.size} <= 160 x 160", max(th.size) <= 160)
        r2, _ = fc.analyze(cartoon(1280, 720, cx + 40, cy, r, seed=1), [v + (40 if i % 2 == 0 else 0) for i, v in enumerate(box)])
        cos = float(np.dot(r1["emb"], r2["emb"])) if r2 else -1
        check(f"models: same drawing moved + new noise -> cos {cos:.3f} >= {F.SAME}", cos >= F.SAME)
    # the perception hook: a fake picture with a fake person track (no camera, no HQ fetch)
    import perception as P
    R = P.Reality(None, lambda: [], None, None, approx_file=TMP / "approx.json", faces_file=TMP / "r2.json")
    R.faces = fc
    R.people["p1"] = {"id": "p1", "cls": "person", "x": 1, "y": 2, "seen": time.time()}
    R.face_step({"id": "kitchen"}, img, [{"cls": "person", "box": [500, 100, 760, 700], "track": "p1"},
                                         {"cls": "person", "box": [10, 10, 20, 30], "track": "p1"}], time.time())
    check(f"perception: face step ran, ms face = {R.ms.get('face')}, checks {fc.stats}", R.ms.get("face", 0) > 0 and "face_try" in R.people["p1"])
    # small face in the normal picture -> one HQ snapshot (read-only, fake camera here), at most every HQ_EVERY_S
    from PIL import Image
    big = cartoon(2560, 1440, 1280, 440, 60)
    small = np.asarray(Image.fromarray(big).resize((1280, 720)))
    calls = []

    class FakeLive:
        def snapshot(self, uid, hq=False, package=False):
            calls.append(hq)
            buf = io.BytesIO()
            Image.fromarray(big).save(buf, "JPEG", quality=92)
            return buf.getvalue(), "image/jpeg"
    R = P.Reality(FakeLive(), lambda: [], None, None, approx_file=TMP / "approx.json", faces_file=TMP / "r3.json")
    R.faces = fc
    box = [580, 172, 700, 502]                                          # face estimate 48 px < HQ_BELOW
    hq_ms = []
    for dt in (0, 1.5, 3.5):
        R.people["p1"] = {"id": "p1", "cls": "person", "x": 1, "y": 2, "seen": time.time()}
        fc.tokens = F.RATE
        R.face_step({"id": "kitchen", "unifi_id": "x"}, small, [{"cls": "person", "box": box, "track": "p1"}], 10000 + dt)
        hq_ms.append(R.ms["face"])
    check(f"perception: HQ snapshots {calls} (t=0, not at 1.5 s, again at 3.5 s), face step ms {hq_ms}", calls == [True, True])
    check("perception: the HQ face was found and clustered", R.people["p1"].get("face_cluster") is not None)
    print(f"timing (CPU, this box): YuNet {det_ms:.1f} ms + SFace {emb_ms:.1f} ms per face check; "
          f"whole face step {hq_ms[1]:.0f} ms (normal picture) / {hq_ms[0]:.0f} ms (with a 2560x1440 HQ decode)")


def test_enroll():
    """v13.1: POST /api/faces/enroll (multipart + raw body) with cartoon / noise pictures; RAM only, numbers only."""
    import server
    from http.server import ThreadingHTTPServer
    from PIL import Image
    folder = Path(os.environ.get("HV_FACE_TEST_MODELS", "/workspace/hv-models13"))
    if not any((folder / n).exists() for n in F.DETECT_FILES):
        print(f"skip enroll: no models in {folder}")
        return
    store = TMP / "enroll" / "faces.json"
    fc = F.Faces(store, persist=True, enabled=True)
    check("enroll: models load", fc.load_models(folder, ["CPUExecutionProvider"]))
    server.FACES = fc
    server.Handler.log_message = lambda *a: None
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    httpd.daemon_threads = True
    port = httpd.server_address[1]
    server.CORS_ORIGINS.update(server.allowed_origins(port))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"

    def jpg(arr, q=92, fmt="JPEG"):
        b = io.BytesIO()
        Image.fromarray(arr).save(b, fmt, quality=q)
        return b.getvalue()

    def multipart(name, data, fname="p.jpg"):
        bd = "----hvtest1234"
        body = (f'--{bd}\r\nContent-Disposition: form-data; name="name"\r\n\r\n{name}\r\n'
                f'--{bd}\r\nContent-Disposition: form-data; name="image"; filename="{fname}"\r\nContent-Type: image/jpeg\r\n\r\n').encode()
        return body + data + f"\r\n--{bd}--\r\n".encode(), f"multipart/form-data; boundary={bd}"

    def post(path, body, ctype, headers=None):
        h = {"Content-Type": ctype, **(headers or {})}
        req = urllib.request.Request(base + path, data=body, method="POST", headers=h)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def files_here():
        return sorted(str(p.relative_to(TMP)) for p in TMP.rglob("*") if p.is_file())
    try:
        two = cartoon(1280, 720, 400, 300, 50)
        big = cartoon(1280, 720, 900, 360, 110, seed=2)
        two = np.where(big > 0, big, two)                      # replace by: big face only; then paste a small one below
        small_face = cartoon(1280, 720, 200, 200, 45, seed=3)
        scene = big.copy()
        scene[100:300, 100:300] = small_face[100:300, 100:300]
        st, j = post("/api/faces/enroll", *multipart("Alex", jpg(scene)))
        check(f"enroll: multipart -> {st} {j}", st == 200 and j["ok"] and j["name"] == "Alex" and not j["merged"] and j["faces_found"] >= 1)
        check(f"enroll: the largest face was used (face_px {j.get('face_px')} ~ 2*110*0.8)", j.get("face_px", 0) > 100)
        st, j2 = post("/api/faces/enroll?name=Alex", jpg(big, fmt="PNG"), "image/png")
        check(f"enroll: raw image body + ?name= -> {st}, merged={j2.get('merged')}, named_count={j2.get('named_count')}",
              st == 200 and j2["merged"] and j2["named_count"] == 1)
        doc = store.read_text()
        data = json.loads(doc)
        check(f"enroll: faces.json holds only name + 128 numbers ({len(doc)} bytes)",
              len(doc) < 4000 and [p["name"] for p in data["people"]] == ["Alex"] and len(data["people"][0]["embedding"]) == 128
              and "/9j/" not in doc and "base64" not in doc.lower())
        check("enroll: response has no image / embedding", "embedding" not in json.dumps(j) and "emb" not in j)
        st, j = post("/api/faces/enroll", *multipart("Noise", jpg(np.random.default_rng(1).integers(0, 255, (480, 640, 3), dtype=np.uint8))))
        check(f"enroll: non-face (noise) rejected cleanly -> {st} {j.get('error')}", st == 400 and j["ok"] is False and j["error"] == "no face found")
        st, j = post("/api/faces/enroll", *multipart("Wall", jpg(np.full((300, 300, 3), 120, np.uint8))))
        check(f"enroll: plain wall rejected -> {st} {j.get('error')}", st == 400 and j["error"] == "no face found")
        st, j = post("/api/faces/enroll", *multipart("Bad", b"this is not a picture"))
        check(f"enroll: not an image -> {st} {j.get('error')}", st == 400 and j["error"] == "bad image")
        st, j = post("/api/faces/enroll", *multipart("   ", jpg(big)))
        check(f"enroll: empty name -> {st} {j.get('error')}", st == 400 and j["error"] == "name required")
        st, j = post("/api/faces/enroll", *multipart("x" * 41, jpg(big)))
        check(f"enroll: 41-character name -> {st} {j.get('error')}", st == 400)
        st, j = post("/api/faces/enroll?name=Big", b"\xff\xd8" + bytes(13 * 1024 * 1024), "image/jpeg")
        check(f"enroll: 13 MB upload -> {st} {j.get('error')}", st == 413)
        st, j = post("/api/faces/enroll", *multipart("Evil", jpg(big)), headers={"Sec-Fetch-Site": "cross-site"})
        check(f"enroll: cross-site request refused -> {st}", st == 403)
        st, j = post("/api/faces/enroll", b"{}", "application/json")
        check(f"enroll: JSON body -> {st}", st == 415)
        st, j = post("/api/faces/enroll?name=Rot", jpg(big.transpose(1, 0, 2)[::-1].copy()), "image/jpeg")
        check(f"enroll: rotated photo (no EXIF) -> {st} {j.get('error', 'ok')}", st in (200, 400))
        after = [f for f in files_here() if f.startswith("enroll/")]
        check(f"enroll: nothing on disk but the test's faces.json ({after})", after == ["enroll/faces.json"])
        # forget removes from the file; then a live cluster that looks like the person gets the name at enroll
        emb = fc.named["Alex"]["emb"].copy()
        post("/api/faces/forget", json.dumps({"name": "Alex"}).encode(), "application/json")
        check("enroll: forget removes the person from faces.json", "Alex" not in store.read_text())
        rng = np.random.default_rng(5)
        for k in range(3):
            fc.observe(noisy(emb, rng, 0.05), res(None, q=k, seed=k), "kitchen", time.time())
        unnamed = [c for c in fc.status()["clusters"] if not c["name"]]
        st, j = post("/api/faces/enroll", *multipart("Alex", jpg(big)))
        left = [c for c in fc.status()["clusters"] if not c["name"]]
        check(f"enroll: live clusters like Alex merged in (unnamed {len(unnamed)} -> {len(left)})",
              st == 200 and len(unnamed) >= 1 and len(left) < len(unnamed))
        # flag off: nothing is written
        off = F.Faces(TMP / "enroll" / "off.json", persist=False, enabled=True)
        off.load_models(folder, ["CPUExecutionProvider"])
        off.enroll("Zed", jpg(big))
        check("enroll: persist off -> no file written", not (TMP / "enroll" / "off.json").exists() and "Zed" in off.named)
    finally:
        httpd.shutdown()


if __name__ == "__main__":
    for t in (test_decode, test_align, test_clusters, test_persist, test_api, test_models, test_enroll):
        print(f"--- {t.__name__}")
        try:
            t()
        except Exception as e:  # noqa: BLE001 - report and keep going
            import traceback
            traceback.print_exc()
            check(f"{t.__name__} crashed: {type(e).__name__}: {e}", False)
    import shutil
    shutil.rmtree(TMP, ignore_errors=True)
    print("ALL PASSED" if not failures else f"{failures} FAILED")
    sys.exit(1 if failures else 0)
