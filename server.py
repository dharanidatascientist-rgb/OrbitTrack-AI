from flask import Flask, jsonify, send_from_directory
from pathlib import Path
import requests
import json
import time

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

CACHE_FILE = BASE_DIR / "satellite_cache.json"

CACHE_DURATION = 7200

URL = (
    "https://celestrak.org/NORAD/elements/"
    "gp.php?GROUP=active&FORMAT=tle"
)


def parse_tle(text):

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    satellites = []

    for i in range(1, len(lines) - 1):

        if (
            lines[i].startswith("1 ")
            and lines[i + 1].startswith("2 ")
            and len(lines[i]) >= 69
            and len(lines[i + 1]) >= 69
            and lines[i][2:7] == lines[i + 1][2:7]
        ):

            satellites.append({

                "name": lines[i - 1].removeprefix("0 "),

                "id": lines[i][2:7].strip(),

                "l1": lines[i],

                "l2": lines[i + 1]

            })

    return satellites


def download_satellites():

    cached = None

    if CACHE_FILE.exists():

        try:

            cached = json.loads(
                CACHE_FILE.read_text(encoding="utf-8")
            )

            age = time.time() - cached["timestamp"]

            if (
                age < CACHE_DURATION
                and cached.get("satellites")
            ):

                return cached["satellites"]

        except Exception:

            cached = None

    try:

        print("Downloading satellite data...")

        response = requests.get(
            URL,
            timeout=60
        )

        response.raise_for_status()

        satellites = parse_tle(response.text)

        if not satellites:

            raise ValueError(
                "No valid TLE records received."
            )

        print(
            "Total satellites loaded:",
            len(satellites)
        )

        CACHE_FILE.write_text(

            json.dumps({

                "timestamp": time.time(),

                "satellites": satellites

            }),

            encoding="utf-8"
        )

        return satellites

    except Exception as e:

        print("Download error:", e)

        if cached and cached.get("satellites"):

            print("Using older cached satellite data.")

            return cached["satellites"]

        raise RuntimeError(str(e))


@app.route("/")
def home():

    return send_from_directory(
        BASE_DIR,
        "index.html"
    )


@app.route("/api/satellites")
def satellite_api():

    try:

        satellites = download_satellites()

        return jsonify(satellites)

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 503


@app.route("/api/status")
def status():

    try:

        satellites = download_satellites()

        return jsonify({

            "status": "Available",

            "source": "CelesTrak or local cache",

            "total_satellites": len(satellites),

            "sample": satellites[:3]

        })

    except Exception as e:

        return jsonify({

            "status": "Disconnected",

            "error": str(e)

        }), 503


if __name__ == "__main__":

    print("=" * 50)

    print("OrbitTrack AI Satellite Server")

    print("http://127.0.0.1:8000/")

    print("=" * 50)

    app.run(
        host="127.0.0.1",
        port=8000,
        debug=False,
        threaded=True
    )