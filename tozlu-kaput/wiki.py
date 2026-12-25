"""Wikimedia'dan nazik indirme: tek tek istek, Retry-After'a uyar, sınırlı deneme."""
import json, time, urllib.request, urllib.parse, urllib.error

UA = "TozluKaputBot/0.1"

def get(url, tries=12):
    for n in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r:
                data = r.read()
            time.sleep(1)
            return data
        except urllib.error.HTTPError as e:
            if e.code != 429 or n == tries - 1:
                raise
            time.sleep(int(e.headers.get("Retry-After") or 30) + 1)  # sitenin istediği süre kadar bekle

def api(host, **p):
    p.update(format="json")
    return json.loads(get(f"https://{host}/w/api.php?" + urllib.parse.urlencode(p)))

def extract(lang, title):
    r = api(f"{lang}.wikipedia.org", action="query", prop="extracts", explaintext=1, redirects=1, titles=title)
    return next(iter(r["query"]["pages"].values())).get("extract", "")

def search(q, limit=40):
    r = api("commons.wikimedia.org", action="query", generator="search", gsrsearch=q, gsrnamespace=6,
            gsrlimit=limit, prop="imageinfo", iiprop="url|size|mime|extmetadata", iiurlwidth=1920)
    return sorted(r.get("query", {}).get("pages", {}).values(), key=lambda x: x["index"])

def files(names):
    """Dosya adları -> {ad: imageinfo} (tek istek, en fazla 50)."""
    r = api("commons.wikimedia.org", action="query", titles="|".join("File:" + n for n in names), prop="imageinfo",
            iiprop="url|size|mime|extmetadata", iiurlwidth=1920)
    return {p["title"][5:]: p["imageinfo"][0] for p in r["query"]["pages"].values() if "imageinfo" in p}
