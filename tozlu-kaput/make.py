"""Tozlu Kaput kurgu motoru: bölüm.json -> görsel indir, seslendir, kurgula, miksle.
Kullanım: python make.py bolumler/sahin-demo.json --work CALISMA_KLASORU --voice model.onnx --font Anton.ttf [--still 3.5 ...]"""
import argparse, io, json, math, os, re, subprocess, sys, wave, html
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import wiki

W, H, FPS, SR = 1920, 1080, 30, 48000
AMBER, WHITE, DARK = (245, 179, 1), (255, 255, 255), (16, 15, 13)
GAP, LEAD, TAIL = 0.32, 0.25, 1.9
INTER = "/usr/share/fonts/opentype/inter/Inter-%s.otf"
E = None  # hazırlanmış bölüm (işçi süreçlere aktarılır)

def ease(x): x = min(1, max(0, x)); return 1 - (1 - x) ** 3
def smooth(x): x = min(1, max(0, x)); return x * x * (3 - 2 * x)

# ---------- hazırlık ----------
def strip(s): return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s or ""))).strip()

def fetch(ep, work):
    names = []
    for l in ep["lines"]:
        for s in l["shots"]:
            names += [n for n in s.get("imgs", [s.get("img")]) if n and n not in names]
    d = f"{work}/media"; os.makedirs(d, exist_ok=True)
    meta_p = f"{d}/meta.json"; meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
    miss = [n for n in names if n not in meta]
    for i in range(0, len(miss), 50): meta.update(wiki.files(miss[i:i + 50]))
    json.dump(meta, open(meta_p, "w"), ensure_ascii=False)
    out = {}
    for n in names:
        i = meta[n]; m = i["extmetadata"]; lic = m.get("LicenseShortName", {}).get("value", "")
        if not re.match(r"(CC0|CC BY|Public domain)", lic) or re.search(r"NC|ND", lic):
            sys.exit(f"Lisans uygun değil: {n} ({lic})")
        p = f"{d}/{re.sub(r'[^A-Za-z0-9.]+', '_', n)}"
        if not os.path.exists(p):
            im = Image.open(io.BytesIO(wiki.get(i.get("thumburl") or i["url"]))).convert("RGB"); im.thumbnail((3000, 3000)); im.save(p, quality=93)
        out[n] = dict(path=p, author=strip(m.get("Artist", {}).get("value"))[:60] or "Bilinmiyor", lic=lic, page=i["descriptionurl"])
    return out

def tts(ep, work, voice):
    from piper_tts import PiperVoice
    from piper_tts.config import SynthesisConfig
    v = None; d = f"{work}/voice"; os.makedirs(d, exist_ok=True); t = LEAD
    for k, l in enumerate(ep["lines"]):
        p, key = f"{d}/{k}.wav", f"{d}/{k}.txt"
        if not (os.path.exists(key) and open(key).read() == l["say"] and os.path.exists(p)):
            v = v or PiperVoice.load(voice)
            with wave.open(p, "wb") as w: v.synthesize_wav(l["say"], w, syn_config=SynthesisConfig(length_scale=ep.get("tempo", 1.0)))
            open(key, "w").write(l["say"])
        with wave.open(p) as w: dur = w.getnframes() / w.getframerate()
        l.update(wav=p, start=t, end=t + dur); t += dur + l.get("gap", GAP)
    ep["dur"] = ep["lines"][-1]["end"] + TAIL

def plan(ep):
    shots = []; L = ep["lines"]
    for k, l in enumerate(L):
        a = 0 if k == 0 else l["start"] - GAP / 2
        b = ep["dur"] if k == len(L) - 1 else L[k + 1]["start"] - GAP / 2
        tot = sum(s.get("w", 1) for s in l["shots"]); t = a
        for s in l["shots"]:
            e = t + (b - a) * s.get("w", 1) / tot; shots.append({**s, "a": t, "b": e}); t = e
        chunks = []
        for sen in re.split(r"(?<=[.?!:])\s+", l["sub"]):  # cümleyi eşit uzunlukta parçalara böl
            ws = sen.split(" "); k2 = math.ceil(len(sen) / 36); cur = []; done = 0
            for i, w in enumerate(ws):
                cur.append(w); done += len(w) + 1
                m = len([1 for x in chunks if x[0] is sen]) + 1
                if i == len(ws) - 1 or (m < k2 and done >= len(sen) * m / k2 - 3): chunks.append((sen, cur)); cur = []
        chunks = [x[1] for x in chunks]
        c = [" ".join(x) for x in chunks]; n = sum(len(x) + 3 for x in c); t = l["start"]; l["caps"] = []
        for x in c:
            e = t + (l["end"] - l["start"]) * (len(x) + 3) / n; l["caps"].append((t, e, x)); t = e
    ep["shots"] = shots

# ---------- çizim ----------
@lru_cache(64)
def font(size, kind="big"): return ImageFont.truetype(E["font"] if kind == "big" else INTER % kind, size)

@lru_cache(10)
def cover(path, w, h, fx, fy):
    """Görseli w×h oranına kırpar, yakınlaşma payı için 1.25 kat büyük tutar."""
    im = Image.open(path).convert("RGB"); r = w / h; iw, ih = im.size
    cw, ch = (iw, iw / r) if iw / ih < r else (ih * r, ih)
    x, y = (iw - cw) * fx, (ih - ch) * fy
    return im.resize((int(w * 1.25), int(h * 1.25)), Image.LANCZOS, box=(x, y, x + cw, y + ch))

def kb(s, name, p, w=W, h=H):
    f = s.get("focus", [.5, .5]); im = cover(E["media"][name]["path"], w, h, *f)
    mv = s.get("move", "in"); z = {"in": 1.0 + .16 * p, "out": 1.16 - .16 * p}.get(mv, 1.13)
    cw, ch = im.width / z, im.height / z; mx, my = im.width - cw, im.height - ch
    x = mx * {"left": 1 - p, "right": p}.get(mv, f[0]); y = my * f[1]
    k = cw / w
    im = im.transform((w, h), Image.AFFINE, (k, 0, x, 0, k, y), Image.BICUBIC)
    return im

@lru_cache(1)
def vignette():
    y, x = np.mgrid[0:H, 0:W]; r = np.hypot((x - W / 2) / (W / 2), (y - H / 2) / (H / 2))
    a = np.clip((r - .55) * .62, 0, .62); a = np.maximum(a, np.clip((y / H - .66) * 1.7, 0, .55))
    im = Image.new("RGBA", (W, H), (10, 8, 5, 0)); im.putalpha(Image.fromarray((a * 255).astype("uint8"))); return im

@lru_cache(8)
def grain(k):
    n = np.random.default_rng(k).normal(0, 1, (H // 2, W // 2))
    return Image.fromarray(np.clip(np.abs(n) * 6, 0, 30).astype("uint8")).resize((W, H)), (255, 236, 200) if k % 2 else (0, 0, 0)

@lru_cache(1)
def motes():
    r = np.random.default_rng(7); return r.random((70, 5))

def dust(im, t, amt=1):
    lay = Image.new("L", (W // 2, H // 2), 0); d = ImageDraw.Draw(lay)
    for a, b, c, e, f in motes()[:int(70 * amt)]:
        x = ((a + t * (.008 + .02 * c)) % 1) * W / 2; y = ((b - t * (.006 + .012 * e)) % 1) * H / 2
        r = 1 + 2.4 * c; d.ellipse((x - r, y - r, x + r, y + r), fill=int(50 + 110 * f * (.6 + .4 * math.sin(t * 2 + a * 9))))
    im.paste((255, 226, 170), (0, 0), lay.filter(ImageFilter.GaussianBlur(1.2)).resize((W, H)))

def text(d, xy, s, f, fill=WHITE, anchor="la", sh=5):
    if sh: d.text((xy[0] + sh, xy[1] + sh), s, font=f, fill=(0, 0, 0), anchor=anchor)
    d.text(xy, s, font=f, fill=fill, anchor=anchor)

def title(im, s, lt):
    """Büyük başlık: alttan kayarak maskeyle açılır. '*' ile başlayan satır sarı."""
    rows = s["title"].split("|"); size = s.get("size", 170); f = font(size); y = s.get("ty", 90)
    for i, r in enumerate(rows):
        p = ease((lt - .12 - i * .13) / .38)
        if p <= 0: continue
        col = AMBER if r[0] == "*" else WHITE; r = r.lstrip("*"); w = int(f.getlength(r)) + 40; h = int(size * 1.36)
        m = Image.new("RGBA", (w, h), (0, 0, 0, 0)); text(ImageDraw.Draw(m), (8, h - 18 + (1 - p) * h), r, f, col, "ls", 6)
        im.paste(m, (90, y), m); y += int(size * 1.22)

def counter(im, s, lt, d):
    p = ease(lt / 1.5); v = int(s["count"] * p); v = v if p < 1 else s["count"]
    dr = ImageDraw.Draw(im); text(dr, (W / 2, 540), f"{v:,}".replace(",", "."), font(330), AMBER, "ms", 9)
    text(dr, (W / 2, 660), s["label"], font(74), WHITE, "ms", 5)

def split(s, lt, p):
    """Üç dikey panel: sırayla düşer, isim etiketi gelir."""
    im = Image.new("RGB", (W, H), DARK); n = len(s["imgs"]); g = 10; w = (W - g * (n - 1)) // n; at = s.get("at", [0] * n)
    for i, name in enumerate(s["imgs"]):
        q = ease((lt - at[i]) / .45)
        if q <= 0: continue
        fo = s.get("foci", [[.5, .5]] * n)[i]; x = i * (w + g); y = int((1 - q) * -H)
        im.paste(kb({"focus": fo, "move": "in"}, name, p, w, H), (x, y))
        d = ImageDraw.Draw(im); d.rectangle((x, y + 730, x + w, y + 880), fill=AMBER)
        d.text((x + w / 2, y + 805), s["names"][i], font=font(112), fill=DARK, anchor="mm")
    return im

def diagram(s, lt, p):
    """Arkadan itiş şeması: motor -> şaft -> arka aks (yandan)."""
    im = Image.new("RGB", (W, H), (24, 23, 21)); d = ImageDraw.Draw(im)
    for x in range(0, W, 60): d.line((x, 0, x, H), fill=(33, 31, 28))
    for y in range(0, H, 60): d.line((0, y, W, y), fill=(33, 31, 28))
    body = [(250, 600), (262, 500), (330, 470), (640, 448), (800, 300), (1190, 292), (1370, 440), (1620, 455), (1660, 500), (1668, 610), (1590, 640), (330, 640)]
    q = smooth(lt / .7); pts = body + [body[0]]; tot = sum(math.dist(a, b) for a, b in zip(pts, pts[1:])); left = tot * q
    for a, b in zip(pts, pts[1:]):
        l = math.dist(a, b); k = min(1, left / l)
        if k <= 0: break
        d.line((a, (a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k)), fill=(225, 220, 210), width=7); left -= l
    if q >= 1: d.line([(700, 446), (820, 322), (1000, 318), (1000, 444), (700, 446)], fill=(120, 116, 108), width=4); d.line([(1030, 444), (1030, 318), (1180, 316), (1300, 442), (1030, 444)], fill=(120, 116, 108), width=4)
    for cx, drive in ((490, 0), (1390, 1)):
        on = drive and lt > 1.7; c = AMBER if on else (150, 146, 138); r = 104
        d.ellipse((cx - r, 640 - r, cx + r, 640 + r), fill=(24, 23, 21), outline=c, width=16)
        an = lt * (5 if on else 0)
        for k in range(5):
            a = an + k * math.tau / 5; d.line((cx + 22 * math.cos(a), 640 + 22 * math.sin(a), cx + 74 * math.cos(a), 640 + 74 * math.sin(a)), fill=c, width=9)
    e = ease((lt - .6) / .4)
    if e > 0:
        d.rounded_rectangle((400, 510, 400 + 190 * e, 600), 10, fill=AMBER); d.rectangle((600, 540, 600 + 90 * e, 596), fill=(200, 146, 0))
        if e >= 1: d.text((495, 555), "MOTOR", font=font(50), fill=DARK, anchor="mm")
    e = ease((lt - 1.0) / .7); x1 = 690 + 690 * e
    if e > 0:
        d.line((690, 570, x1, 570 + 62 * e), fill=AMBER, width=14)
        for k in range(8):
            u = ((k / 8 + lt * .55) % 1)
            if u < e: x, y = 690 + 690 * u, 570 + 62 * u; d.polygon([(x - 10, y - 15), (x + 14, y), (x - 10, y + 15)], fill=WHITE)
    if lt > .5: d.text((495, 790), "ÖNDE MOTOR", font=font(64), fill=WHITE, anchor="mm")
    if lt > 1.7: d.text((1390, 790), "ARKADAN İTİŞ", font=font(64), fill=AMBER, anchor="mm")
    return im

def missing(im, s, lt):
    d = ImageDraw.Draw(im)
    for i, r in enumerate(s["missing"]):
        q = ease((lt - .25 - i * .8) / .3)
        if q <= 0: continue
        y = 200 + i * 190; x = 110 - (1 - q) * 300
        d.rounded_rectangle((x, y, x + 760, y + 150), 14, fill=(20, 18, 16)); d.rectangle((x, y, x + 14, y + 150), fill=(214, 48, 38))
        d.text((x + 190, y + 75), r, font=font(84), fill=WHITE, anchor="lm")
        d.line((x + 65, y + 42, x + 131, y + 108), fill=(214, 48, 38), width=18); d.line((x + 131, y + 42, x + 65, y + 108), fill=(214, 48, 38), width=18)

def endcard(im, s, lt):
    q = ease((lt - s.get("delay", 0)) / .5)
    if q <= 0: return im
    im = Image.blend(im, Image.new("RGB", (W, H), DARK), .72 * q); d = ImageDraw.Draw(im); y = 430 + (1 - q) * 60
    f = font(230); a, b = "TOZLU ", "KAPUT"; wa = f.getlength(a); x = (W - wa - f.getlength(b)) / 2
    d.text((x, y), a, font=f, fill=WHITE, anchor="lm"); d.text((x + wa, y), b, font=f, fill=AMBER, anchor="lm")
    d.rectangle((W / 2 - 330 * q, y + 170, W / 2 + 330 * q, y + 180), fill=AMBER)
    d.text((W / 2, y + 250), "Kaputu aç, hikâyeyi dinle.", font=font(54, "SemiBold"), fill=WHITE, anchor="mm")
    return im

def base(s, t):
    lt = t - s["a"]; p = min(1, max(0, lt / (s["b"] - s["a"]))); k = s.get("kind")
    if k == "diagram": return diagram(s, lt, p)
    im = split(s, lt, p) if k == "split" else kb(s, s["img"], p)
    if s.get("dim"): im = Image.blend(im, Image.new("RGB", (W, H), (12, 9, 5)), s["dim"])
    return im

def frame(n):
    t = n / FPS; S = E["shots"]; i = next((k for k, s in enumerate(S) if t < s["b"]), len(S) - 1); s = S[i]; lt = t - s["a"]
    im = base(s, t)
    if i and lt < .2 and s.get("kind") != "split": im = Image.blend(base(S[i - 1], S[i - 1]["b"]), im, smooth((lt + 1 / FPS) / .2))
    flat = s.get("kind") == "diagram"
    if not flat: im.paste(vignette(), (0, 0), vignette())
    dust(im, t, s.get("dust", .45)); g, c = grain(n % 8); im.paste(c, (0, 0), g)
    if s.get("title"): title(im, s, lt)
    if s.get("count"): counter(im, s, lt, s["b"] - s["a"])
    if s.get("missing"): missing(im, s, lt)
    if s.get("end"): im = endcard(im, s, lt)
    d = ImageDraw.Draw(im)
    ns = [x for x in s.get("imgs", [s.get("img")]) if x]
    if ns:
        cr = "Foto: " + "  •  ".join(f"{E['media'][x]['author'][:30]} / {E['media'][x]['lic']}" for x in dict.fromkeys(ns)) + "  (Wikimedia Commons)"
        text(d, (W - 28, H - 20), cr, font(20, "Medium"), (215, 210, 200), "rs", 2)
    if not s.get("end"): text(d, (W - 40, 36), "TOZLU KAPUT", font(38), (235, 230, 220), "ra", 3)
    for l in E["lines"]:
        for a, b, x in l["caps"]:
            if a <= t < b: d.text((W / 2, 985), x, font=font(56, "ExtraBold"), fill=WHITE, anchor="mm", stroke_width=6, stroke_fill=(0, 0, 0))
    k = min(1, t / .3, (E["dur"] - t) / .6)
    return im if k >= 1 else Image.blend(Image.new("RGB", (W, H)), im, max(0, k))

def init(ep): global E; E = ep

def chunk(a):
    i, n0, n1, out = a
    p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-threads", "1", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    for n in range(n0, n1): p.stdin.write(frame(n).tobytes())
    p.stdin.close()
    if p.wait(): raise RuntimeError("ffmpeg")
    return out

# ---------- ses ----------
def sound(ep, work):
    N = int(ep["dur"] * SR); r = np.random.default_rng(3); vo = np.zeros(N)
    for l in ep["lines"]:
        with wave.open(l["wav"]) as w: x = np.frombuffer(w.readframes(w.getnframes()), "<i2") / 32768; s0 = w.getframerate()
        y = np.interp(np.arange(int(len(x) * SR / s0)) * s0 / SR, np.arange(len(x)), x); k = int(l["start"] * SR); vo[k:k + len(y)] += y[:N - k]
    vo /= np.abs(vo).max() / .8
    t = np.arange(N) / SR; mu = np.zeros(N); bar = 60 / 92 * 4; nt = lambda m: 440 * 2 ** ((m - 69) / 12)
    chords = [(45, 57, 60, 64), (41, 57, 60, 65), (48, 55, 60, 64), (43, 55, 59, 62)]  # Am F C G, tamamen sentez
    for b in range(int(ep["dur"] / bar) + 1):
        c = chords[b % 4]; a = int(b * bar * SR); L = int(bar * 1.15 * SR); e = min(N, a + L)
        if a >= N: break
        u = np.arange(e - a) / SR; env = np.minimum(1, u / .5) * np.minimum(1, np.maximum(0, (bar * 1.15 - u)) / .5)
        for m in c[1:]: mu[a:e] += .05 * env * (np.sin(math.tau * nt(m) * u) + .4 * np.sin(math.tau * nt(m) * 1.004 * u) + .2 * np.sin(math.tau * nt(m) * 2 * u))
        for q in range(8):
            z = a + int(q * bar / 8 * SR); e2 = min(N, z + int(.32 * SR))
            if z >= N: break
            v = np.arange(e2 - z) / SR; mu[z:e2] += .16 * np.exp(-v * 9) * np.sin(math.tau * nt(c[0]) * v)
            if b >= 2: mu[z:e2] += .022 * np.exp(-v * 60) * r.normal(0, 1, e2 - z)
            if b >= 2 and q in (0, 4): mu[z:e2] += .3 * np.exp(-v * 14) * np.sin(math.tau * (48 * v + 9 * (1 - np.exp(-v * 30))))
    fx = np.zeros(N)
    for s in ep["shots"][1:]:
        L = int(.4 * SR); a = max(0, int(s["a"] * SR) - L // 2); e = min(N, a + L); u = np.linspace(0, 1, e - a); n = r.normal(0, 1, e - a)
        n = np.convolve(n, np.ones(24) / 24, "same"); fx[a:e] += .22 * n * np.sin(math.pi * u) ** 2
        if s.get("hit"):
            a = int(s["a"] * SR); e = min(N, a + int(.9 * SR)); v = np.arange(e - a) / SR; fx[a:e] += .4 * np.exp(-v * 5) * np.sin(math.tau * (42 * v + 6 * (1 - np.exp(-v * 12))))
    en = np.convolve(np.abs(vo[::480]), np.ones(30) / 30, "same"); duck = 1 - .55 * np.clip(np.interp(np.arange(N), np.arange(len(en)) * 480, en) / .06, 0, 1)
    fade = np.minimum(1, np.minimum(t / .8, (ep["dur"] - t) / 1.6)).clip(0)
    out = f"{work}/mix.wav"; x = np.clip((vo + mu * duck * .62 * fade + fx * .7) * .85, -1, 1)
    with wave.open(out, "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((x * 32767).astype("<i2").tobytes())
    return out

def credits(ep, path):
    L = [f"{ep['title']} - görsel kaynakları (Wikimedia Commons)", ""]
    for n, m in ep["media"].items(): L.append(f"- {n} | {m['author']} | {m['lic']} | {m['page']}")
    L += ["", "Görseller kırpıldı, renk ve hareket eklendi.", "Metin kaynakları:"] + ["- " + s for s in ep["sources"]]
    L += ["", "Müzik ve efektler: kodla sentezlendi.", "Ses: " + ep["voice_note"]]
    open(path, "w").write("\n".join(L) + "\n")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ep"); ap.add_argument("--work", required=True); ap.add_argument("--voice", required=True); ap.add_argument("--font", required=True)
    ap.add_argument("--still", nargs="*", type=float); a = ap.parse_args(); work = a.work; os.makedirs(work, exist_ok=True)
    ep = json.load(open(a.ep)); ep["font"] = a.font
    ep["media"] = fetch(ep, work); tts(ep, work, a.voice); plan(ep); init(ep); print(f"süre {ep['dur']:.1f} sn, {len(ep['shots'])} plan", flush=True)
    if a.still is not None:
        ts = a.still or [s["a"] + (s["b"] - s["a"]) * .75 for s in ep["shots"]]; c = Image.new("RGB", (1920, 362 * ((len(ts) + 2) // 3)))
        with ProcessPoolExecutor(4, initializer=init, initargs=(ep,)) as x:
            for i, im in enumerate(x.map(frame, [int(t * FPS) for t in ts])): c.paste(im.resize((638, 359)), (i % 3 * 641, i // 3 * 362))
        c.save(f"{work}/stills.png"); return
    N = int(ep["dur"] * FPS); C = 16; js = [(i, N * i // C, N * (i + 1) // C, f"{work}/p{i:02d}.mp4") for i in range(C)]
    with ProcessPoolExecutor(4, initializer=init, initargs=(ep,)) as x: parts = list(x.map(chunk, js))
    open(f"{work}/list.txt", "w").write("".join(f"file '{p}'\n" for p in parts)); mix = sound(ep, work); out = f"{work}/{ep['slug']}.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", f"{work}/list.txt", "-i", mix, "-c:v", "copy", "-af", "loudnorm=I=-14:TP=-1.5:LRA=9,aresample=48000", "-c:a", "aac", "-b:a", "192k", "-ac", "2", "-movflags", "+faststart", "-shortest", out], check=True)
    credits(ep, f"{work}/{ep['slug']}-kaynaklar.txt"); print(out)

if __name__ == "__main__": main()
