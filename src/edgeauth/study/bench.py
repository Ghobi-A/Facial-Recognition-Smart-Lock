"""Edge trade-off benchmark: latency, peak memory, model size and (on a Pi 5) power.

Each model runs in a fresh process so peak-RSS numbers are not polluted by other models.
Timings cover one full verification probe: decode, detect, align and embed.
"""

import multiprocessing as mp
import platform
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from ..models import RECOGNIZERS, YUNET
from . import embedders


def device() -> dict:
    info = {
        "machine": platform.machine(),
        "system": platform.system(),
        "python": platform.python_version(),
    }
    model_file = Path("/proc/device-tree/model")
    if model_file.exists():
        info["board"] = model_file.read_text(errors="ignore").strip("\x00\n ")
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        match = re.search(r"model name\s*:\s*(.+)", cpuinfo.read_text())
        if match:
            info["cpu"] = match.group(1).strip()
    try:
        import cv2

        info["opencv"] = cv2.__version__
    except ImportError:
        pass
    return info


THREAD_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def measurement_sources() -> dict[str, str]:
    """Where each hardware measurement comes from on this machine, or that it is unavailable."""
    has_vcgencmd = shutil.which("vcgencmd") is not None
    zone = Path("/sys/class/thermal/thermal_zone0/temp").exists()
    return {
        "temperature": "thermal_zone" if zone else ("vcgencmd" if has_vcgencmd else "unavailable"),
        "power": "pmic_rails_sum" if pi5_power_watts() is not None else "unavailable",
        "throttle": "vcgencmd" if has_vcgencmd else "unavailable",
        "memory": "getrusage" if find_spec("resource") else "unavailable",
    }


def pi5_power_watts() -> float | None:
    """Sum of V*I over the Pi 5 PMIC rails; None elsewhere.

    This approximates SoC and memory power. It is not wall power: it excludes USB peripherals
    and supply losses, so it is reported as ``pmic_rails_sum``, not as board power.
    """
    if not shutil.which("vcgencmd"):
        return None
    try:
        text = subprocess.run(
            ["vcgencmd", "pmic_read_adc"], capture_output=True, text=True, timeout=2
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    currents = dict(re.findall(r"(\w+)_A current\(\d+\)=([\d.]+)A", text))
    volts = dict(re.findall(r"(\w+)_V volt\(\d+\)=([\d.]+)V", text))
    rails = set(currents) & set(volts)
    return sum(float(currents[r]) * float(volts[r]) for r in rails) if rails else None


class PowerSampler(threading.Thread):
    def __init__(self, interval: float = 0.2):
        super().__init__(daemon=True)
        self.interval, self.samples, self.stopped = interval, [], threading.Event()

    def run(self) -> None:
        while not self.stopped.is_set():
            watts = pi5_power_watts()
            if watts is not None:
                self.samples.append(watts)
            time.sleep(self.interval)

    def mean(self) -> float | None:
        return float(np.mean(self.samples)) if self.samples else None


def soc_temperature() -> float | None:
    """SoC temperature in degrees C (Linux thermal zone; vcgencmd as a fallback)."""
    zone = Path("/sys/class/thermal/thermal_zone0/temp")
    try:
        return int(zone.read_text().strip()) / 1000
    except (OSError, ValueError):
        pass
    if shutil.which("vcgencmd"):
        out = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True, text=True).stdout
        match = re.search(r"([\d.]+)", out)
        return float(match.group(1)) if match else None
    return None


def throttle_flags() -> int | None:
    """Raspberry Pi throttle bitmask (0 = never throttled / under-volted); None elsewhere."""
    if not shutil.which("vcgencmd"):
        return None
    out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True).stdout
    match = re.search(r"0x([0-9a-fA-F]+)", out)
    return int(match.group(1), 16) if match else None


def sustained(run, paths: list[str], duration: float) -> dict:
    """Probe continuously for ``duration`` s; per-second throughput, temperature, power."""
    t, fps, temps, watts = [], [], [], []
    started = bucket = time.perf_counter()
    count = index = 0
    while time.perf_counter() - started < duration:
        run(Path(paths[index % len(paths)]))
        index += 1
        count += 1
        now = time.perf_counter()
        if now - bucket >= 1:
            t.append(round(now - started, 3))
            # A bucket ends with a whole probe, so divide by the time it really took: a slow
            # board needs more than a second per probe.
            fps.append(count / (now - bucket))
            temps.append(soc_temperature())
            watts.append(pi5_power_watts())
            bucket, count = time.perf_counter(), 0  # leaves out the sensor reads
    window = max(1, min(60, len(fps) // 5))
    first, last = float(np.mean(fps[:window])), float(np.mean(fps[-window:]))
    return {
        "t": t,
        "fps": fps,
        "temp_c": temps,
        "power_w": watts,
        "fps_first_window": first,
        "fps_last_window": last,
        "fps_drift": (last - first) / first if first else None,
        "window_s": window,
        "temp_c_max": max((v for v in temps if v is not None), default=None),
        "throttle_flags": throttle_flags(),
    }


def _rss_mb() -> float | None:
    """Peak memory of this process; None on Windows, which has no ``resource`` module."""
    try:
        import resource
    except ImportError:
        return None

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024) if platform.system() == "Darwin" else peak / 1024


def _measure(model: str, paths: list[str], models_dir: str, warmup: int, duration: float) -> dict:
    import cv2

    cv2.setNumThreads(1)
    if model == "dlib-legacy":
        run = embedders.DlibEmbedder()
    else:
        sface = embedders.SFaceEmbedder(Path(models_dir))
        recognizer = sface.recognizers[model]

        def run(path):
            image = cv2.imread(str(path))
            face = sface.detect(image)
            if face is not None:
                recognizer.feature(recognizer.alignCrop(image, face))

    for path in paths[:warmup]:
        run(Path(path))
    idle, start_temperature = pi5_power_watts(), soc_temperature()
    sampler = PowerSampler()
    sampler.start()
    timings = []
    for path in paths[warmup:]:
        started = time.perf_counter()
        run(Path(path))
        timings.append((time.perf_counter() - started) * 1000)
    sampler.stopped.set()
    sampler.join()
    long_run = sustained(run, paths[warmup:], duration) if duration > 0 else None
    return {
        "sustained": long_run,
        "temp_c_start": start_temperature,
        "probes": len(timings),
        "latency_ms_p50": float(np.percentile(timings, 50)),
        "latency_ms_p95": float(np.percentile(timings, 95)),
        "throughput_fps": float(1000 / np.mean(timings)),
        "peak_rss_mb": _rss_mb(),
        "power_w_idle": idle,
        "power_w_load": sampler.mean(),
    }


def model_bytes(model: str, models_dir: Path) -> int:
    if model == "dlib-legacy":
        import face_recognition_models as frm

        files = [
            frm.face_recognition_model_location(),
            frm.pose_predictor_five_point_model_location(),
        ]
        return sum(Path(f).stat().st_size for f in files)
    return (models_dir / RECOGNIZERS[model].filename).stat().st_size + (
        models_dir / YUNET.filename
    ).stat().st_size


def _fresh_process(function, *args):
    """Call ``function`` in a new process. Its error, or its death, is raised here."""
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as pool:
        return pool.submit(function, *args).result()


def _run_once(model, images, models_dir, warmup, duration) -> dict:
    paths = [str(p) for p in images]
    return _fresh_process(_measure, model, paths, str(models_dir), warmup, duration)


def benchmark(
    images: list[Path],
    models_dir: Path,
    models: list[str],
    warmup: int = 10,
    duration: float = 0,
    repeats: int = 3,
) -> dict:
    """Latency/memory per model: ``repeats`` fresh-process runs, then one sustained run.

    Latency is reported as the median over repeats of each run's p50/p95, with the spread,
    so a noisy neighbour on shared hardware shows up instead of silently skewing one number.
    """
    import os

    previous = {key: os.environ.get(key) for key in THREAD_ENV}
    os.environ.update(THREAD_ENV)  # inherited by the spawned children before dlib loads
    device_info = device()
    on_pi = "raspberry pi" in device_info.get("board", "").lower()
    results = {
        "device": device_info,
        "measured_on_target_hardware": on_pi,
        "measurement_sources": measurement_sources(),
        "threads": {"opencv": 1, **THREAD_ENV},
        "boundary": "per probe: JPEG decode + detect + align + embed; model load excluded",
        "warmup": warmup,
        "repeats": repeats,
        "sustained_s": duration,
        "models": {},
    }
    try:
        for model in models:
            runs = [_run_once(model, images, models_dir, warmup, 0) for _ in range(repeats)]
            summary = {}
            for key in ("latency_ms_p50", "latency_ms_p95", "throughput_fps", "peak_rss_mb"):
                values = [run[key] for run in runs]
                summary[key] = None if None in values else float(np.median(values))
                summary[f"{key}_repeats"] = values
            summary["probes"] = runs[0]["probes"]
            summary["power_w_idle"] = runs[0]["power_w_idle"]
            summary["power_w_load"] = runs[0]["power_w_load"]
            summary["temp_c_start"] = runs[0]["temp_c_start"]
            if duration > 0:
                long_run = _run_once(model, images, models_dir, warmup, duration)
                summary["sustained"] = long_run["sustained"]
            else:
                summary["sustained"] = None
            summary["model_bytes"] = model_bytes(model, models_dir)
            results["models"][model] = summary
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return results
