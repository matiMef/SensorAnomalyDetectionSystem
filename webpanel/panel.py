"""Panel W11. MQTT na /, nagranie CSV na /demo."""
import argparse
import csv
import json
import math
import os
import sys
import time
from collections import deque
from datetime import datetime
from getpass import getpass
from pathlib import Path
from threading import Lock, Thread

import pandas as pd
from flask import Flask

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compare_features import EXPERIMENT, SENSOR_GROUPS, load_detector
from detect_anomalies import STEP

app = Flask(__name__)
MODEL = Path(__file__).parent / "results/detector.joblib"
SECONDS = int(STEP.total_seconds())
CLIMATE = SENSOR_GROUPS["AHT20"]
DEVICES = {
    "c3-supermini-climate": [*SENSOR_GROUPS["AHT20"], "BMP280_pressure"],
    "s2-mini-light": SENSOR_GROUPS["BH1750"],
    "esp32-adxl345": SENSOR_GROUPS["ADXL345"],
}
lock = Lock()


class Panel:
    def __init__(self, bundle, demo):
        self.models = bundle["models"]["SVM_TORS"]
        self.center, self.scale = bundle["tor_scaling"]["SVM_TORS"]
        self.limit = bundle["limits"].loc[0.99, "SVM_TORS"]
        self.min_change = bundle["scales"]["panel_change"]
        self.demo = demo
        self.status = "Nagranie CSV · 5×" if demo else "Łączenie z MQTT"
        self.latest = {}
        self.history = deque(maxlen=36)
        self.alarms = deque(maxlen=12)
        self.clock = 0
        self.invalid = 0
        self.begin(int(time.time()))

    def reset(self):
        self.start = None
        self.samples = {}
        self.climate_done = False
        self.previous = {}
        self.baseline = {}
        self.active = {}
        self.evaluated = set()

    def evaluate(self, sensor, current, timestamp):
        keys = SENSOR_GROUPS[sensor]
        previous = self.previous.get(sensor)
        self.previous[sensor] = current
        self.active.pop(sensor, None)
        if previous is None:
            return
        self.evaluated.add(sensor)
        delta = {k: current[k] - previous[k] for k in keys}
        significant = {k for k in keys if round(abs(delta[k]) / self.min_change[k], 9) > 1}
        if sensor == "AHT20":
            for k, base in list(self.baseline.items()):
                old, new = previous[k] - base, current[k] - base
                if abs(new) <= self.min_change[k] or old * new <= 0:
                    del self.baseline[k]
                if abs(new) <= self.min_change[k] or (old * new > 0 and abs(new) < abs(old)):
                    significant.discard(k)
        if not significant:
            return
        change = pd.DataFrame([delta], columns=keys).abs()
        raw = -self.models[sensor].score_samples(change)[0]
        if (raw - self.center[sensor]) / self.scale[sensor] <= self.limit:
            return
        if sensor == "AHT20":
            for k in significant:
                self.baseline.setdefault(k, previous[k])
        self.active[sensor] = [k for k in keys if k in significant]
        self.alarms.appendleft({"time": timestamp, "sensors": [sensor], "changed": self.active[sensor],
                                "values": {k: [previous[k], current[k]] for k in keys}})

    def tick(self, now):
        self.clock = now
        start = now // SECONDS * SECONDS
        if self.start is None:
            self.start = start
            return
        if start == self.start:
            return
        if start - self.start != SECONDS:
            self.begin(now)
            return
        means = {k: math.fsum(v) / len(v) for k, v in self.samples.items()}
        self.history.append(means)
        for sensor, keys in SENSOR_GROUPS.items():
            if not all(k in means for k in keys):
                self.previous.pop(sensor, None)
                self.evaluated.discard(sensor)
                self.active.pop(sensor, None)
                if sensor == "AHT20":
                    self.baseline.clear()
            elif sensor != "AHT20":
                self.evaluate(sensor, means, self.start)
        self.samples = {}
        self.climate_done = False
        self.start = start

    def receive(self, topic, data, now):
        self.tick(now)
        prefix, device, suffix = topic.split("/")
        key = data["sensor"]
        if (prefix != "projekt" or suffix != "telemetry" or key not in DEVICES[device]
                or isinstance(data["value"], bool)):
            raise ValueError("Nieznany pomiar")
        value = float(data["value"])
        if not math.isfinite(value) or abs(value) > 1e9:
            raise ValueError("Niepoprawna wartość")
        self.latest[key] = (value, now)
        if now >= self.collect_from:
            self.samples.setdefault(key, []).append(value)
            # AHT20 publikuje jedną parę na okno. Nie czekamy na koniec okna.
            if key in CLIMATE and all(k in self.samples for k in CLIMATE) and not self.climate_done:
                self.evaluate("AHT20", {k: self.samples[k][-1] for k in CLIMATE}, now)
                self.climate_done = True

    def begin(self, now):
        self.reset()
        self.collect_from = (now // SECONDS + 1) * SECONDS
        self.tick(now)


def replay(panel):
    with EXPERIMENT.open(encoding="utf8") as file:
        rows = list(csv.DictReader(file))
    while True:
        first = int(datetime.fromisoformat(rows[0]["received_at"]).timestamp())
        with lock:
            panel.begin(first)
            panel.latest.clear()
            panel.history.clear()
            panel.alarms.clear()
        started = time.monotonic()
        for row in rows:
            now = int(datetime.fromisoformat(row["received_at"]).timestamp())
            time.sleep(max(0, started + (now - first) / 5 - time.monotonic()))
            with lock:
                panel.receive(row["topic"], row, now)
        time.sleep(1)


def mqtt_start(panel):
    import paho.mqtt.client as mqtt

    def connected(client, userdata, flags, reason, properties):
        if reason.is_failure:
            with lock:
                panel.status = "Odmowa połączenia MQTT"
        else:
            client.subscribe("projekt/+/telemetry")

    def subscribed(client, userdata, mid, reasons, properties):
        with lock:
            panel.status = "Odmowa subskrypcji" if any(r.is_failure for r in reasons) else "MQTT online"
            panel.begin(int(time.time()))

    def failed(client, userdata):
        with lock:
            panel.status = "Broker MQTT niedostępny"

    def disconnected(client, userdata, flags, reason, properties):
        with lock:
            if panel.status != "Odmowa połączenia MQTT":
                panel.status = "MQTT offline"
            panel.reset()

    def message(client, userdata, msg):
        if msg.retain:
            return
        with lock:
            try:
                panel.receive(msg.topic, json.loads(msg.payload), int(time.time()))
            except (ValueError, KeyError, TypeError, OverflowError):
                panel.invalid += 1

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    if os.getenv("MQTT_USER"):
        password = os.getenv("MQTT_PASSWORD")
        if password is None:
            password = getpass("Hasło MQTT: ")
        client.username_pw_set(os.environ["MQTT_USER"], password)
    client.on_connect_fail = failed
    client.on_connect, client.on_subscribe = connected, subscribed
    client.on_disconnect, client.on_message = disconnected, message
    client.connect_async(os.getenv("MQTT_HOST", "localhost"), int(os.getenv("MQTT_PORT", "1883")))
    client.loop_start()
    return client


def timer(panel):
    while True:
        with lock:
            panel.tick(int(time.time()))
        time.sleep(0.2)


@app.get("/demo", strict_slashes=False)
@app.get("/")
def home():
    return app.send_static_file("panel.html")


@app.get("/api/status", defaults={"demo": False})
@app.get("/api/demo/status", defaults={"demo": True})
def status(demo):
    panel = recording if demo else live
    with lock:
        return app.json.response(status=panel.status, demo=panel.demo, time=panel.clock,
                                 latest=panel.latest, history=list(panel.history), active=list(panel.active),
                                 changed=[k for keys in panel.active.values() for k in keys],
                                 ready=bool(panel.evaluated), waiting=sorted(set(SENSOR_GROUPS) - panel.evaluated),
                                 alarms=list(panel.alarms), invalid=panel.invalid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Wyłącz połączenie z MQTT")
    parser.add_argument("--port", type=int, default=5055)
    parser.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error("Brak modelu. Uruchom python compare_features.py --output-dir webpanel/results")
    bundle = load_detector(args.model)
    if "SVM_TORS" not in bundle["models"]:
        parser.error("Brak W11. Uruchom python compare_features.py --output-dir webpanel/results bez --basic")
    if "panel_change" not in bundle["scales"]:
        parser.error("Stary zapis bez progów panelu. Uruchom python compare_features.py --output-dir webpanel/results")
    live = Panel(bundle, False)
    recording = Panel(bundle, True)
    del bundle
    if args.demo:
        live.status = "MQTT wyłączone"
    else:
        try:
            client = mqtt_start(live)
        except ModuleNotFoundError:
            parser.error('Zainstaluj klienta MQTT: python -m pip install "paho-mqtt>=2,<3"')
        Thread(target=timer, args=(live,), daemon=True).start()
    Thread(target=replay, args=(recording,), daemon=True).start()
    app.run(host="127.0.0.1", port=args.port)
