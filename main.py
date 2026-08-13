import time
import json
import signal
import sys
import os
import argparse
import threading
from collections import deque

import numpy as np

import config
from semg_reader import SEMGReader
from filters import ChannelFilterChain
from features import extract_feature_vector
from classifier import ActivationClassifier, ProbabilitySmoother
from activation_state import ChannelStateMachine
from nerve_routing import NerveRouter
from haptic_driver import HapticSystem

running = True


def handle_shutdown(sig, frame):
    global running
    running = False


signal.signal(signal.SIGINT, handle_shutdown)
signal.signal(signal.SIGTERM, handle_shutdown)


def load_profile(path):
    with open(path, "r") as f:
        profile = json.load(f)

    clf = ActivationClassifier()
    clf.from_dict(profile["classifier"])

    return profile, clf


def make_filter_chain():
    return ChannelFilterChain(
        fs=config.SAMPLE_RATE_HZ,
        hp_cutoff=config.HP_CUTOFF_HZ,
        hp_q=config.HP_Q,
        notch_freq=config.NOTCH_FREQ_HZ,
        notch_q=config.NOTCH_Q,
        envelope_window=config.ENVELOPE_WINDOW_SAMPLES,
        despike_jump=config.DESPIKE_JUMP_VOLTS,
        hp_stages=config.HP_CASCADE_STAGES,
        kalman_process_var=config.KALMAN_PROCESS_VAR,
        kalman_measure_var=config.KALMAN_MEASURE_VAR,
        baseline_alpha=config.BASELINE_EMA_ALPHA,
    )


class SharedStatus:
    # main loop writes into this every sample, watchdog thread reads it
    # on its own schedule. lock is cheap enough at these rates that it's
    # not worth doing anything fancier
    def __init__(self):
        self.lock = threading.Lock()
        self.last_sample_at = time.monotonic()
        self.recent_biceps = deque(maxlen=40)
        self.recent_triceps = deque(maxlen=40)
        self.fault = False
        self.fault_reason = ""

    def record(self, env_b, env_t):
        with self.lock:
            self.last_sample_at = time.monotonic()
            self.recent_biceps.append(env_b)
            self.recent_triceps.append(env_t)

    def snapshot(self):
        with self.lock:
            return (
                self.last_sample_at,
                list(self.recent_biceps),
                list(self.recent_triceps),
            )

    def set_fault(self, reason):
        with self.lock:
            self.fault = True
            self.fault_reason = reason

    def clear_fault(self):
        with self.lock:
            self.fault = False
            self.fault_reason = ""

    def is_fault(self):
        with self.lock:
            return self.fault, self.fault_reason


def watchdog_loop(status, haptics, stop_event):
    while not stop_event.is_set():
        time.sleep(config.WATCHDOG_POLL_S)
        last_sample_at, recent_b, recent_t = status.snapshot()

        stale = (time.monotonic() - last_sample_at) > config.FLATLINE_TIMEOUT_S
        flat_b = len(recent_b) > 10 and (max(recent_b) - min(recent_b)) < config.FLATLINE_VARIANCE_THRESHOLD
        flat_t = len(recent_t) > 10 and (max(recent_t) - min(recent_t)) < config.FLATLINE_VARIANCE_THRESHOLD

        if stale:
            status.set_fault("acquisition stalled, no fresh samples")
            haptics.all_off()
            haptics.led_warn.on()
        elif flat_b or flat_t:
            which = "biceps" if flat_b else "triceps"
            status.set_fault(f"{which} channel flatlined, check electrode contact")
            haptics.all_off()
            haptics.led_warn.on()
        else:
            if status.is_fault()[0]:
                status.clear_fault()
                haptics.led_warn.off()


def rotate_log_if_needed(log_path):
    if not os.path.exists(log_path):
        return log_path
    if os.path.getsize(log_path) < config.LOG_ROTATE_MAX_BYTES:
        return log_path
    base, ext = os.path.splitext(log_path)
    return f"{base}_{int(time.time())}{ext}"


class ChannelRuntime:
    def __init__(self, name, mvc, threshold):
        self.name = name
        self.mvc = mvc
        self.threshold = threshold
        self.filter_chain = make_filter_chain()
        self.state_machine = ChannelStateMachine(
            name,
            rising_confirm_s=config.RISING_CONFIRM_MS / 1000,
            falling_confirm_s=config.FALLING_CONFIRM_MS / 1000,
            refractory_s=config.REFRACTORY_MS / 1000,
            confidence_margin=config.CLASSIFIER_CONFIDENCE_MARGIN,
        )
        self.prob_smoother = ProbabilitySmoother(config.CLASSIFIER_PROB_SMOOTHING_ALPHA)
        self.window = deque(maxlen=int(config.FEATURE_WINDOW_MS / 1000 * config.SAMPLE_RATE_HZ))
        self.last_envelope = 0.0

    def process_sample(self, raw_volts):
        env = self.filter_chain.process(raw_volts, current_threshold=self.threshold)
        self.window.append(env)
        self.last_envelope = env
        return env

    def evaluate(self, clf, now):
        feat = extract_feature_vector(list(self.window))
        raw_prob = clf.predict_proba(feat)
        smoothed_prob = self.prob_smoother.update(raw_prob)

        threshold_pass = self.last_envelope >= self.threshold
        state = self.state_machine.update(threshold_pass, smoothed_prob, now=now)
        return state, smoothed_prob

    def intensity(self):
        if self.mvc <= self.threshold:
            return 0.0
        frac = (self.last_envelope - self.threshold) / (self.mvc - self.threshold)
        return max(0.0, min(1.0, frac))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default=config.CALIB_PROFILE_PATH)
    parser.add_argument("--log", action="store_true")
    parser.add_argument("--mode", choices=[config.FEEDBACK_MODE_CONTINUOUS, config.FEEDBACK_MODE_PULSED],
                         default=config.FEEDBACK_MODE_DEFAULT)
    parser.add_argument("--fusion", choices=["soft_or", "max", "sum_clamped"],
                         default=config.MEDIAN_FUSION_MODE)
    parser.add_argument("--skip-self-test", action="store_true")
    args = parser.parse_args()

    try:
        profile, clf = load_profile(args.profile)
    except FileNotFoundError:
        print(f"no calibration profile found at {args.profile}, run calibration.py first")
        sys.exit(1)

    print(f"loaded profile calibrated {time.time() - profile['calibrated_at']:.0f}s ago, "
          f"classifier val acc {clf.val_accuracy}")

    reader = SEMGReader()
    print("calibrating dc offset...")
    reader.calibrate_dc_offset()

    biceps = ChannelRuntime("biceps", profile["mvc_biceps"], profile["threshold_biceps"])
    triceps = ChannelRuntime("triceps", profile["mvc_triceps"], profile["threshold_triceps"])

    router = NerveRouter(min_drive=config.MOTOR_MIN_DRIVE_INTENSITY, fusion_mode=args.fusion)

    haptics = HapticSystem(feedback_mode=args.mode)

    if not args.skip_self_test:
        print("running startup self test (radial x1, median x2, ulnar x3 pulses)...")
        haptics.startup_self_test()

    status = SharedStatus()
    stop_event = threading.Event()
    watchdog_thread = threading.Thread(target=watchdog_loop, args=(status, haptics, stop_event), daemon=True)
    watchdog_thread.start()

    log_file = None
    log_path = None
    if args.log:
        os.makedirs(config.LOG_DIR, exist_ok=True)
        log_path = os.path.join(config.LOG_DIR, f"run_{int(time.time())}.csv")
        log_file = open(log_path, "w")
        log_file.write("t,biceps_env,triceps_env,biceps_state,triceps_state,"
                        "biceps_prob,triceps_prob,biceps_intensity,triceps_intensity,"
                        "motor_radial,motor_median,motor_ulnar,battery_frac\n")

    feature_update_samples = int(config.FEATURE_UPDATE_MS / 1000 * config.SAMPLE_RATE_HZ)
    sample_count = 0
    battery_frac = 1.0
    last_battery_check = 0.0
    BATTERY_CHECK_INTERVAL_S = 5.0

    print(f"running in {args.mode} mode, median fusion={args.fusion}, ctrl+c to stop")
    t_start = time.monotonic()
    haptics.led_status.on()

    try:
        while running:
            loop_start = time.monotonic()

            raw_b, raw_t = reader.read_raw()
            env_b = biceps.process_sample(raw_b)
            env_t = triceps.process_sample(raw_t)
            status.record(env_b, env_t)

            sample_count += 1

            motor_out = {"radial": 0.0, "median": 0.0, "ulnar": 0.0}
            biceps_state = biceps.state_machine.state
            triceps_state = triceps.state_machine.state
            biceps_prob = 0.0
            triceps_prob = 0.0
            biceps_intensity = 0.0
            triceps_intensity = 0.0

            fault, fault_reason = status.is_fault()

            if sample_count % feature_update_samples == 0:
                now = time.monotonic()

                if now - last_battery_check > BATTERY_CHECK_INTERVAL_S:
                    try:
                        battery_frac = reader.battery_fraction()
                    except Exception:
                        pass
                    last_battery_check = now

                if not fault:
                    biceps_state, biceps_prob = biceps.evaluate(clf, now)
                    triceps_state, triceps_prob = triceps.evaluate(clf, now)

                    biceps_driving = biceps.state_machine.is_driving
                    triceps_driving = triceps.state_machine.is_driving

                    biceps_intensity = biceps.intensity() if biceps_driving else 0.0
                    triceps_intensity = triceps.intensity() if triceps_driving else 0.0

                    motor_out = router.route(biceps_driving, biceps_intensity,
                                              triceps_driving, triceps_intensity)

                    haptics.drive(motor_out, battery_frac=battery_frac)
                else:
                    haptics.drive({"radial": 0.0, "median": 0.0, "ulnar": 0.0}, battery_frac=battery_frac)

                if log_file:
                    t = time.monotonic() - t_start
                    log_file.write(
                        f"{t:.4f},{env_b:.6f},{env_t:.6f},{biceps_state},{triceps_state},"
                        f"{biceps_prob:.4f},{triceps_prob:.4f},{biceps_intensity:.4f},{triceps_intensity:.4f},"
                        f"{motor_out['radial']:.4f},{motor_out['median']:.4f},{motor_out['ulnar']:.4f},"
                        f"{battery_frac:.3f}\n"
                    )
                    log_file.flush()
                    new_path = rotate_log_if_needed(log_path)
                    if new_path != log_path:
                        log_file.close()
                        log_path = new_path
                        log_file = open(log_path, "w")
                        log_file.write("t,biceps_env,triceps_env,biceps_state,triceps_state,"
                                        "biceps_prob,triceps_prob,biceps_intensity,triceps_intensity,"
                                        "motor_radial,motor_median,motor_ulnar,battery_frac\n")

            elapsed = time.monotonic() - loop_start
            sleep_time = config.LOOP_PERIOD_S - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    finally:
        stop_event.set()
        watchdog_thread.join(timeout=1.0)
        haptics.shutdown()
        reader.close()
        if log_file:
            log_file.close()
        print("shut down cleanly")


if __name__ == "__main__":
    main()
