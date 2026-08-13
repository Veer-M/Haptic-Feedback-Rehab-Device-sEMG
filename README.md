# sleeve-haptic

Raspberry Pi implementation of an sEMG-driven haptic feedback sleeve for post-stroke proprioceptive substitution. Reads raw sEMG from biceps and triceps, cleans it up, decides when a real contraction is happening (not just noise), and routes that activation across three vibration motors positioned over the forearm's main nerve pathways so the feedback lands spatially where it makes sense rather than just buzzing generically.

Pi port/extension of an earlier Arduino-based version of the device (see the paper this is based on: "Restoring Limb Awareness Using sEMG-Driven Haptic Feedback for Post-Stroke Proprioceptive Loss"). The original used one motor per muscle. This version splits that into three motor sites and routes both muscles' signals across them, described below.

## the nerve routing idea

Three motor sites on the forearm, loosely following where the radial, median, and ulnar nerves run close enough to skin to be felt as distinct locations:

- **radial** — dorsal/lateral forearm, driven by **triceps** activation
- **ulnar** — medial volar forearm near the wrist crease, driven by **biceps** activation
- **median** — central volar forearm, the shared site, driven by **whichever muscle (or both) is active**

Biceps activating on its own drives two motors (ulnar + median). Triceps on its own also drives two (radial + median). Both together drive all three, with the median site combining both contributions rather than just picking the louder one. The intensity at each motor tracks that specific muscle's relative activation level, so if triceps is firing harder than biceps, the radial side genuinely buzzes stronger than the ulnar side, not just "some vibration happens somewhere."

The median motor uses a soft-OR style combine (`1 - (1-a)(1-b)`) by default instead of a plain sum, since a plain sum clips awkwardly right where you'd want the smoothest transition (both muscles moderately active). `--fusion max` or `--fusion sum_clamped` are available as command line overrides if soft-or ends up feeling wrong on someone — see `nerve_routing.py`.

Every motor has a minimum drive floor (`MOTOR_MIN_DRIVE_INTENSITY` in `config.py`, defaults to 0.05) below which it just stays off rather than buzzing at some barely-perceptible noise-driven trickle. There's always some residual signal even at rest, especially before the electrodes have fully settled, and a floor keeps that from turning into a constant faint hum.

## hardware

- Raspberry Pi 4 (needs SPI + at least one hardware PWM channel + a few spare GPIO for LEDs/button)
- 2x Myoware 2.0 muscle sensors (biceps, triceps)
- MCP3008 (SPI ADC, the Pi has no analog input) — channel 0 biceps, channel 1 triceps, channel 2 battery sense
- 3x LRA vibration motors (radial, median, ulnar sites on the sleeve)
- 3x NPN transistor (2N2222A) driving each LRA from PWM, flyback diode across each motor
- single-cell 18650 li-ion with a 2:1 resistor divider into ADC channel 2 for battery monitoring
- 2x status LEDs (green = running, red = fault/warning)
- momentary push button, currently wired but not read by the runtime yet — reserved for a manual mode toggle
- disposable Ag/AgCl electrodes

## wiring

| Signal | Pi pin | Notes |
|---|---|---|
| MCP3008 CLK | SCLK (GPIO 11) | |
| MCP3008 DOUT | MISO (GPIO 9) | |
| MCP3008 DIN | MOSI (GPIO 10) | |
| MCP3008 CS | CE0 (GPIO 8) | |
| Radial motor PWM | GPIO 18 | hardware PWM0 |
| Median motor PWM | GPIO 13 | hardware PWM1 |
| Ulnar motor PWM | GPIO 21 | software PWM (pigpio DMA-timed, see note below) |
| Status LED | GPIO 24 | |
| Warning LED | GPIO 25 | |
| Mode button | GPIO 27 | |

The Pi only has two real hardware PWM channels, so the ulnar motor runs on pigpio's software PWM instead. It's DMA-timed rather than bit-banged in the calling process, so it's still noticeably steadier than something like RPi.GPIO's software PWM, just at a lower carrier frequency (4kHz vs 20kHz) and coarser duty resolution. In practice the difference wasn't perceptible on skin, but if you ever hear or feel a difference between motors, this is why.

See `config.py` if you wire it differently, or if you're building the right-arm version (swap `DEVICE_ID`).

## software setup

```
sudo apt install pigpio python3-pigpio
sudo systemctl enable pigpiod
sudo systemctl start pigpiod

pip install -r requirements.txt
```

## calibration

Run this once per session before using the device:

```
python3 calibration.py
```

Before recording anything it runs a quick signal quality check (flags flatlined or rail-pinned channels, usually means bad electrode contact) and aborts early rather than wasting a session on garbage data. Then it walks through a rest baseline, three max-effort contractions per muscle (auto-rejecting an outlier trial if one clearly doesn't match the other two), computes MVC and activation thresholds, and trains a small classifier over seven EMG features (RMS, MAV, IEMG, waveform length, Willison amplitude, zero crossings, slope sign changes) to help tell real contractions apart from noise. Reports train/validation accuracy at the end so you know if the session was clean.

If a previous `calibration_profile.json` exists, the new MVC values are blended with the prior session (60% new / 40% prior by default) instead of overwriting cold. All sessions get appended to `calibration_history.jsonl` for tracking drift over time.

## running

```
python3 main.py --mode continuous
```

Pulsed feedback (short bursts instead of a steady buzz, stays noticeable longer during a sustained hold before habituating):

```
python3 main.py --mode pulsed
```

Override the median motor's fusion behavior:

```
python3 main.py --fusion max
```

Add `--log` to write a CSV per session to `logs/` (rotates automatically past 5MB, logs both muscle-level and motor-level intensities), and `--skip-self-test` to skip the startup buzz sequence.

To run automatically on boot, copy `sleeve-haptic.service` into `/etc/systemd/system/` (update the paths inside it first) and run:

```
sudo systemctl enable sleeve-haptic.service
sudo systemctl start sleeve-haptic.service
```

On startup the device buzzes each motor a distinct number of times (radial once, median twice, ulnar three times) so wiring can be checked by ear/feel alone without a multimeter.

## how the signal chain works

1. raw ADC read per channel at 200 Hz, 4x oversampled per read
2. despike filter rejects single-sample ADC glitches
3. cascaded 2-stage digital high-pass (~20 Hz) to knock down drift/motion artifact on top of what the Myoware analog stage already filters
4. digital notch at 60 Hz for anything picked up after the sensor, mostly switching noise from the Pi's own regulator
5. rectify, then track the envelope with a 1D Kalman filter rather than a flat moving average — tightens up during clean holds, loosens during noisy bursts
6. an adaptive baseline tracker nudges the noise floor estimate toward rest-level readings over time, so thresholds don't go stale as electrode impedance drifts over a wear session
7. every ~50 ms: extract the feature vector, run the trained classifier, smooth the resulting probability
8. combine the smoothed probability with the raw threshold check inside a per-muscle state machine (idle → rising → active → falling → refractory) so the output doesn't chatter on marginal contractions
9. **route each muscle's activation intensity across the three forearm motors** per the nerve mapping above
10. map each motor's routed intensity to a proportional PWM duty cycle, ramped rather than instant, capped lower if the battery's low, and throttled temporarily if it's been pinned at high duty long enough to worry about heat (median has a shorter sustained-duty allowance than the side motors since it gets driven more often)

A separate watchdog thread polls shared acquisition state a few times a second and kills all three motors plus lights the warning LED if a channel flatlines or samples stop coming in, independent of the main loop's timing.

## files

- `main.py` — the runtime loop, watchdog thread, battery/thermal-aware motor drive
- `nerve_routing.py` — maps biceps/triceps activation onto the three forearm motor sites
- `calibration.py` — guided calibration, signal quality check, outlier rejection, classifier training
- `activation_state.py` — per-channel idle/rising/active/falling/refractory state machine
- `semg_reader.py` — MCP3008 SPI reads, oversampling, DC offset calibration, battery voltage, signal quality check
- `filters.py` — cascaded biquad high-pass/notch, Kalman envelope tracker, adaptive baseline, despiker
- `features.py` — RMS/MAV/IEMG/waveform length/Willison amplitude/zero crossings/slope sign changes
- `classifier.py` — logistic regression with train/val split, metadata, probability smoother
- `haptic_driver.py` — 3-motor PWM control (hardware + software channels), thermal guard, pulse modulator, status LEDs, self-test buzz
- `config.py` — pins, sample rate, filter/threshold constants, nerve routing constants, battery/thermal limits
- `sleeve-haptic.service` — systemd unit for autostart

See `notes.txt` for known limitations and what's still unfinished.
