"""Download the three PHerc0139 wraps the benchmark uses (4.7 MB).

    python bench/fetch.py DATA
"""
import sys
import urllib.request
from pathlib import Path

URL = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
WRAPS = "20250108000000-w025_2025010863", "20250108000001-w026_2025010854", "20250108000002-w027_2025010845"

for wrap in WRAPS:
    for name in ("meta.json", "x.tif", "y.tif", "z.tif"):
        key = f"PHerc0139/segments/{wrap}/mesh/{wrap[:14]}-on-20250728140407-9.362um.tifxyz/{name}"
        path = Path(sys.argv[1]) / key
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(URL + key, path)
        print(path)
