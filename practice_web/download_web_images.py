"""
download_web_images.py  (PRACTICE ONLY - NOT the self-collected OEL dataset)
-----------------------------------------------------------------------------
Downloads openly licensed fruit photos (Flickr, via Openverse) so the app
can be tried before real fruit is available. Every file's source page and
licence is written to practice_web/sources.csv.

Run it with:   python practice_web/download_web_images.py
"""

import csv
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, TimeoutError, as_completed

FOLDER = os.path.dirname(os.path.abspath(__file__))
CANDIDATE_FOLDER = os.path.join(FOLDER, "candidates")
SOURCES_CSV = os.path.join(FOLDER, "sources.csv")
USER_AGENT = "FruitRipenessLabPractice/1.0 (educational script)"
MAX_PER_SEARCH = 40
TOTAL_WAIT_SECONDS = 300

# The label is only a GUESS from the search words. Every picture is
# checked by eye afterwards and moved to the correct class folder.
SEARCHES = [
    ("Unripe", "green bananas"),
    ("Unripe", "unripe bananas"),
    ("Semi-ripe", "ripening bananas"),
    ("Semi-ripe", "bananas green yellow"),
    ("Ripe", "ripe bananas"),
    ("Ripe", "yellow bananas bunch"),
]
FILE_PREFIX = "W"

# Second round:  python practice_web/download_web_images.py extra
# More Semi-ripe and over-ripe (brown/black) photos, saved as X###.jpg.
if len(sys.argv) > 1 and sys.argv[1] == "extra":
    SEARCHES = [
        ("Semi-ripe", "green tip bananas"),
        ("Semi-ripe", "half ripe bananas"),
        ("Semi-ripe", "bananas turning yellow"),
        ("Semi-ripe", "greenish bananas"),
        ("Ripe", "overripe bananas"),
        ("Ripe", "black bananas"),
        ("Ripe", "brown spotted bananas"),
    ]
    FILE_PREFIX = "X"
    SOURCES_CSV = os.path.join(FOLDER, "sources_extra.csv")

# Third round:  python practice_web/download_web_images.py more
# Mostly Semi-ripe (the weakest class), saved as Y###.jpg.
if len(sys.argv) > 1 and sys.argv[1] == "more":
    SEARCHES = [
        ("Semi-ripe", "green and yellow bananas"),
        ("Semi-ripe", "bananas ripening"),
        ("Semi-ripe", "unripe yellow bananas"),
        ("Semi-ripe", "banana bunch market"),
        ("Semi-ripe", "bananas on table"),
        ("Semi-ripe", "cavendish bananas"),
        ("Unripe", "green plantains"),
        ("Ripe", "bunch of bananas"),
    ]
    FILE_PREFIX = "Y"
    SOURCES_CSV = os.path.join(FOLDER, "sources_more.csv")

# Fourth round:  python practice_web/download_web_images.py fruits
# OTHER fruits whose colour changes as they ripen (red, black/purple, orange),
# saved as F###.jpg. Fruits that stay green when ripe (limes, kiwis, green
# apples, green grapes) are NOT used: colour cannot tell their ripeness.
if len(sys.argv) > 1 and sys.argv[1] == "fruits":
    SEARCHES = [
        ("Unripe", "green tomatoes"),
        ("Unripe", "unripe strawberries"),
        ("Unripe", "unripe blackberries"),
        ("Unripe", "green mangoes"),
        ("Unripe", "unripe cherries"),
        ("Unripe", "green papaya"),
        ("Semi-ripe", "ripening tomatoes"),
        ("Semi-ripe", "ripening strawberries"),
        ("Semi-ripe", "ripening blackberries"),
        ("Semi-ripe", "ripening cherries"),
        ("Semi-ripe", "ripening mango"),
        ("Ripe", "red tomatoes"),
        ("Ripe", "ripe strawberries"),
        ("Ripe", "ripe blackberries"),
        ("Ripe", "ripe mango"),
        ("Ripe", "pomegranate fruit"),
        ("Ripe", "black grapes"),
        ("Ripe", "purple plums"),
        ("Ripe", "blueberries"),
        ("Ripe", "red cherries"),
        ("Ripe", "red apples"),
        ("Ripe", "ripe papaya"),
    ]
    FILE_PREFIX = "F"
    SOURCES_CSV = os.path.join(FOLDER, "sources_fruits.csv")
    MAX_PER_SEARCH = 30
    TOTAL_WAIT_SECONDS = 600


def get_json(url):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=15) as response:
        return json.loads(response.read().decode())


def search_openverse(words):
    """Search Openverse (openly licensed images) for Flickr photos. Two pages of 20."""
    results = []
    for page_number in (1, 2):
        parameters = {"q": words, "source": "flickr", "page_size": 20, "page": page_number}
        url = "https://api.openverse.org/v1/images/?" + urllib.parse.urlencode(parameters)
        results += get_json(url).get("results", [])
        time.sleep(1)
    return results[:MAX_PER_SEARCH]


def download_one(job):
    """Download one picture. Returns the job if it worked, otherwise None."""
    try:
        request = urllib.request.Request(job["url"], headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=15) as response:
            data = response.read()
        with open(job["path"], "wb") as file:
            file.write(data)
        return job
    except Exception:
        return None


def main():
    # 1. Search first and make a list of pictures to download.
    jobs = []
    seen_ids = set()
    for guess, words in SEARCHES:
        os.makedirs(os.path.join(CANDIDATE_FOLDER, guess), exist_ok=True)
        print(f"Searching: '{words}'")
        try:
            results = search_openverse(words)
        except Exception as error:
            print("  search failed:", error)
            continue
        for result in results:
            if result.get("id") in seen_ids or not result.get("url"):
                continue
            seen_ids.add(result.get("id"))
            file_name = f"{FILE_PREFIX}{len(jobs) + 1:03d}.jpg"
            jobs.append({
                "url": result["url"], "file_name": file_name, "search": words,
                "path": os.path.join(CANDIDATE_FOLDER, guess, file_name),
                "source": result.get("foreign_landing_url", ""),
                "license": f"CC {result.get('license', '')} {result.get('license_version', '')}".upper(),
            })
    print(f"\nFound {len(jobs)} pictures. Downloading 8 at a time "
          f"(slow ones are skipped after {TOTAL_WAIT_SECONDS} s in total)...")

    # 2. Download 8 pictures at the same time.
    rows = []
    pool = ThreadPoolExecutor(max_workers=8)
    futures = [pool.submit(download_one, job) for job in jobs]
    try:
        for future in as_completed(futures, timeout=TOTAL_WAIT_SECONDS):
            job = future.result()
            if job is not None:
                rows.append({"File_Name": job["file_name"], "Search": job["search"],
                             "Source_Page": job["source"], "License": job["license"]})
                print(f"  {len(rows):3d}. {job['file_name']}  ({job['search']})")
    except TimeoutError:
        print("Time limit reached - skipping the pictures that are still downloading.")

    with open(SOURCES_CSV, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["File_Name", "Search", "Source_Page", "License"])
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["File_Name"]))
    print(f"\nDownloaded {len(rows)} pictures. Sources: {SOURCES_CSV}")
    os._exit(0)   # do not wait for downloads that are stuck


if __name__ == "__main__":
    main()
