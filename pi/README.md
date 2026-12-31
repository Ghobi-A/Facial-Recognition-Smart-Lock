# Raspberry Pi: benchmark and live demo

The study's edge comparisons come from an x86 cloud vCPU. The only Pi result so far is a
[Pi 3 pilot](../reports/results/benchmark_pi3-pilot.json) that ran under-volted and throttled
(`0x50005`), so the report treats it as indicative only. These steps produce a clean one.

**Target:** Raspberry Pi 5 (power and thermal sensors available), or a Pi 4 (power must be
measured externally). 64-bit Raspberry Pi OS (Bookworm or later), 4 GB+ RAM, about 2 GB of free
disk.

## Run the benchmark

1. **Prepare the device.**
   * Use the official power supply.
   * Note whether a heatsink, fan or case is fitted; it changes the thermal result.
   * Close other programs, then check the Pi isn't already throttled:
     ```bash
     vcgencmd get_throttled   # expect throttled=0x0
     ```
2. **Install system packages.**
   ```bash
   sudo apt update && sudo apt install -y python3-venv python3-dev cmake build-essential libopenblas-dev git
   ```
3. **Clone the repository and install the study.**
   ```bash
   git clone https://github.com/Ghobi-A/Facial-Recognition-Smart-Lock
   cd Facial-Recognition-Smart-Lock
   python3 -m venv .venv && . .venv/bin/activate
   pip install -e '.[study]'
   ```
4. **Optional: install the 2022 dlib baseline.** This compiles dlib, which takes 30–60 minutes
   on a Pi. Skip it and the benchmark measures the two SFace models only.
   ```bash
   pip install -e '.[legacy]'
   ```
5. **Run the benchmark** (label `pi5`, a 300-second sustained run per model):
   ```bash
   bash pi/run_benchmark.sh pi5 300
   ```
   On the first run it downloads LFW (about 180 MB) and the model weights (about 61 MB), all
   checksum-verified. The whole run takes about 25 minutes with dlib, 15 without.
6. **Check the run.** The script prints `throttled after:`.
   * `0x0` means the run was never throttled or under-volted.
   * Anything else means it was. Keep the result, and say so in the write-up.
7. **Pi 4 only:** read power from a USB-C meter at idle and under load, then add
   `"power_w_idle"`, `"power_w_load"` and `"power_meter": "<model>"` to each model in the
   JSON by hand. A Pi 5 records these itself.
8. **Commit these three files, and nothing else:**
   ```bash
   git add reports/results/benchmark_pi5.json reports/figures/tradeoff_pi5.png reports/figures/thermal_pi5.png
   git commit -m "Add Raspberry Pi 5 benchmark"
   ```
   Then let me know. Section 4.5 of the report, the README and the model card are updated from
   that file.

## What the benchmark measures

| Field | Meaning |
|---|---|
| `latency_ms_p50` / `p95` | median over 3 fresh-process repeats of each run's per-probe p50/p95 (JPEG decode → detect → align → embed; model load excluded) |
| `throughput_fps`, `peak_rss_mb`, `model_bytes` | probes per second, peak process memory, weights on disk |
| `sustained` | per-second throughput, SoC temperature and PMIC power over the sustained run, first- vs last-minute drift, peak temperature, throttle bitmask |
| `measurement_sources` | where each hardware reading came from (`thermal_zone`, `vcgencmd`, `pmic_rails_sum`, `getrusage`) or `unavailable` |
| `measured_on_target_hardware` | `true` only when `/proc/device-tree/model` reports a Raspberry Pi |

* OpenCV and the BLAS/OpenMP pools are pinned to **one thread**, so models are compared
  per core.
* **Power on a Pi 5** is the sum of V×I over the PMIC rails (`vcgencmd pmic_read_adc`). That
  approximates SoC and memory power, not wall power, and is labelled `pmic_rails_sum`.
* **Accuracy doesn't need re-running on the Pi.** The embeddings are deterministic, so accuracy
  comes from the full analysis on any machine.

## Live demo (optional)

```bash
edgeauth init
edgeauth enrol alice a1.jpg a2.jpg a3.jpg          # three consented captures
python pi/door_demo.py alice --policy policy.json  # policy from `edgeauth evaluate --policy-out`
```

* Wire the relay or lock driver to GPIO 23 (BCM) through a transistor or relay board. Never
  drive a lock coil from a GPIO pin directly.
* Without `RPi.GPIO` installed, the relay is simulated.
* The demo needs three consecutive accepted frames before opening, and always releases the
  relay on exit.

It demonstrates the pipeline. It is **not a secure lock**: see the security notes in the main
README.
