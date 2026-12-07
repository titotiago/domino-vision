"""Download freely licensed domino photos from Wikimedia Commons, with attribution."""
import json, sys, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path

API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "domino-vision-research/0.1 (generic client)"}
OUT = Path("data/real/commons")


def api(**params):
    params.update(format="json")
    req = urllib.request.Request(API + "?" + urllib.parse.urlencode(params), headers=UA)
    return json.load(fetch(req))


def fetch(req, tries=6):
    for k in range(tries):
        try:
            time.sleep(1.0)
            return urllib.request.urlopen(req, timeout=60)
        except urllib.error.HTTPError as e:
            if e.code != 429 or k == tries - 1:
                raise
            wait = int(e.headers.get("Retry-After") or 0) or 15 * (k + 1)
            print("rate limited, waiting", wait, flush=True)
            time.sleep(min(wait, 120))


def search(query, limit=200):
    titles, cont = [], {}
    while len(titles) < limit:
        d = api(action="query", list="search", srsearch=query, srnamespace=6, srlimit=50, **cont)
        titles += [s["title"] for s in d["query"]["search"]]
        if "continue" not in d:
            break
        cont = {"sroffset": d["continue"]["sroffset"]}
    return titles


def category(cat, limit=500):
    titles, cont = [], {}
    while len(titles) < limit:
        d = api(action="query", list="categorymembers", cmtitle=cat, cmtype="file", cmlimit=200, **cont)
        titles += [s["title"] for s in d["query"]["categorymembers"]]
        if "continue" not in d:
            break
        cont = {"cmcontinue": d["continue"]["cmcontinue"]}
    return titles


titles = set()
for c in ["Category:Dominoes", "Category:Domino games", "Category:Dominoes players", "Category:People playing dominoes",
          "Category:Domino tiles", "Category:Double-six dominoes"]:
    try:
        t = category(c); print(c, len(t)); titles |= set(t)
    except Exception as e:
        print(c, "failed", e)
for q in ["dominoes game table", "domino game in progress", "jogo de dominó", "partida de dominó", "juego de dominó mesa", "dominoes chain"]:
    t = search(q, 150); print(q, len(t)); titles |= set(t)
titles = sorted(t for t in titles if t.lower().endswith((".jpg", ".jpeg", ".png")))
print("candidates", len(titles))
meta = {}
for i in range(0, len(titles), 40):
    d = api(action="query", titles="|".join(titles[i:i + 40]), prop="imageinfo", iiprop="url|extmetadata|size", iiurlwidth=1280)
    for p in d["query"]["pages"].values():
        ii = (p.get("imageinfo") or [None])[0]
        if not ii or ii.get("width", 0) < 700:
            continue
        em = ii.get("extmetadata", {})
        meta[p["title"]] = {"thumb": ii.get("thumburl") or ii["url"], "page": ii["descriptionurl"],
                            "license": em.get("LicenseShortName", {}).get("value"), "artist": em.get("Artist", {}).get("value")}
    time.sleep(0.2)
# A photo keeps the file name it got the first time, so its credit in
# sources.json can never drift onto another picture when the results change.
OUT.mkdir(parents=True, exist_ok=True)
known = {}
if (OUT / "sources.json").exists():
    known = {t: v["file"] for t, v in json.load(open(OUT / "sources.json")).items() if v.get("file")}
taken = {int(f[1:5]) for f in known.values()}
for title, old in json.load(open(OUT / "sources.json")).items() if known else ():
    meta.setdefault(title, old)   # keep credits of photos that no longer show up in the search
n, k = 0, 0
for title, m in sorted(meta.items()):
    if title in known:
        m["file"] = known[title]
    else:
        while k in taken:
            k += 1
        taken.add(k)
        m["file"] = f"c{k:04d}.jpg"
    dest = OUT / m["file"]
    if dest.exists():
        n += 1; continue
    try:
        req = urllib.request.Request(m["thumb"], headers=UA)
        dest.write_bytes(fetch(req).read()); n += 1
    except Exception as e:
        print("skip", title, e); m["file"] = None
json.dump(meta, open(OUT / "sources.json", "w"), indent=1, ensure_ascii=False)
print("downloaded", n)
