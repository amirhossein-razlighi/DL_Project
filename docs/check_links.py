"""Tiny link checker: fetch the page from a local static server and check every local asset returns 200.
Usage: uv run python -m http.server 8765 -d docs &  then  uv run python docs/check_links.py http://localhost:8765/
(assets/video/* are expected to be missing until the video is added)."""
import re
import sys
import urllib.error
import urllib.request
from urllib.parse import urljoin

base = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8765/"
html = urllib.request.urlopen(base).read().decode()
refs = set(re.findall(r'(?:src|href)="([^"#][^"]*)"', html))
refs |= set(re.findall(r"url\(['\"]?([^)'\"]+)", html))
css = [r for r in refs if r.endswith(".css")]
for c in css:
    txt = urllib.request.urlopen(urljoin(base, c)).read().decode()
    refs |= set(re.findall(r"url\(['\"]?([^)'\"]+)", txt))
bad = 0
for r in sorted(refs):
    if r.startswith(("http", "data:", "mailto")):
        continue
    try:
        code = urllib.request.urlopen(urljoin(base, r)).status
    except urllib.error.HTTPError as e:
        code = e.code
    note = "  (expected: video not yet added)" if r.startswith("assets/video/") and code == 404 else ""
    print(code, r, note)
    bad += code != 200 and not note
print("OK" if not bad else f"{bad} broken")
