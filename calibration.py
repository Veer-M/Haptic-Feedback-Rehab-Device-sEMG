import time
import json
import os
import numpy as np

import config
from semg_reader import SEMGReader
from filters import ChannelFilterChain
from features import extract_feature_vector
from classifier import ActivationClassifier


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


def record_window(reader, chain_b, chain_t, seconds, threshold_b=0.0, threshold_t=0.0):
    n_samples = int(seconds * config.SAMPLE_RATE_HZ)
    biceps_env = []
    triceps_env = []
    for _ in range(n_samples):
        raw_b, raw_t = reader.read_raw()
        biceps_env.append(chain_b.process(raw_b, threshold_b))
        triceps_env.append(chain_t.process(raw_t, threshold_t))
        time.sleep(config.LOOP_PERIOD_S)
    return biceps_env, triceps_env


def windows_from_envelope(envelope, window_ms, hop_ms):
    win = int(window_ms / 1000 * config.SAMPLE_RATE_HZ)
    hop = int(hop_ms / 1000 * config.SAMPLE_RATE_HZ)
    out = []
    i = 0
    while i + win <= len(envelope):
        out.append(envelope[i:i + win])
        i += hop
    return out


def reject_outlier_trials(trials):
    # occasionally a trial gets contaminated by a cough, a shift in
    # position, cable getting tugged, whatever. if one of the three MVC
    # readings is wildly out of line with the other two (outside 1.5x the
    # spread of the remaining pair) drop it and use the median of what's
    # left rather than let one bad trial set the whole threshold
    if len(trials) < 3:
        return trials
    arr = sorted(trials)
    spread = arr[-1] - arr[0]
    if spread == 0:
        return trials
    q1, q3 = arr[0], arr[-1]
    iqr_bound = 1.5 * (q3 - q1)
    kept = [v for v in trials if (q1 - iqr_bound) <= v <= (q3 + iqr_bound)]
    return kept if kept else trials


def countdown(label, seconds):
    print(label)
    for s in range(seconds, 0, -1):
        print(f"  {s}...")
        time.sleep(1)


def load_previous_profile():
    if not os.path.exists(config.CALIB_PROFILE_PATH):
        return None
    try:
        with open(config.CALIB_PROFILE_PATH, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def blend_with_history(new_value, old_value, weight_new):
    if old_value is None:
        return new_value
    return weight_new * new_value + (1 - weight_new) * old_value


def append_history(entry):
    with open(config.CALIB_HISTORY_PATH, "a") as f:
        f.write(json.dumps(entry) + "\n")


def run_calibration():
    print(f"[{config.DEVICE_ID}] starting calibration, firmware {config.FIRMWARE_VERSION}")
    reader = SEMGReader()

    print("checking electrode contact and baseline noise...")
    quality = reader.signal_quality_check(duration_s=1.5)
    for name, info in quality.items():
        status = "ok" if info["ok"] else "PROBLEM"
        print(f"  {name}: mean={info['mean_v']:.3f}V spread={info['spread_v']:.4f}V -> {status}")
        if not info["ok"]:
            reason = "flatlined (check electrode contact)" if info["flat"] else "pinned near rail (check wiring/short)"
            print(f"    {name} looks {reason}, aborting calibration")
            reader.close()
            return

    print("calibrating dc offset...")
    reader.calibrate_dc_offset()

    chain_b = make_filter_chain()
    chain_t = make_filter_chain()

    countdown("relax your arm completely, recording rest baseline", 3)
    rest_b, rest_t = record_window(reader, chain_b, chain_t, seconds=config.CALIBRATION_REST_SECONDS)

    mvc_trials = {"biceps": [], "triceps": []}
    contraction_b = []
    contraction_t = []

    for muscle in config.CHANNEL_NAMES:
        for trial in range(config.CALIBRATION_TRIALS_PER_MUSCLE):
            countdown(f"get ready to flex your {muscle} as hard as you can, trial {trial+1}/{config.CALIBRATION_TRIALS_PER_MUSCLE}", 3)
            print("  GO - hold max contraction")
            b_env, t_env = record_window(reader, chain_b, chain_t, seconds=config.CALIBRATION_TRIAL_SECONDS)
            if muscle == "biceps":
                mvc_trials["biceps"].append(max(b_env))
                contraction_b.extend(b_env)
            else:
                mvc_trials["triceps"].append(max(t_env))
                contraction_t.extend(t_env)
            countdown("rest before next trial", 3)

    reader.close()

    clean_biceps_trials = reject_outlier_trials(mvc_trials["biceps"])
    clean_triceps_trials = reject_outlier_trials(mvc_trials["triceps"])

    if len(clean_biceps_trials) < len(mvc_trials["biceps"]):
        print(f"dropped {len(mvc_trials['biceps']) - len(clean_biceps_trials)} outlier biceps trial(s)")
    if len(clean_triceps_trials) < len(mvc_trials["triceps"]):
        print(f"dropped {len(mvc_trials['triceps']) - len(clean_triceps_trials)} outlier triceps trial(s)")

    mvc_biceps_new = float(np.median(clean_biceps_trials))
    mvc_triceps_new = float(np.median(clean_triceps_trials))

    previous = load_previous_profile()
    prev_mvc_biceps = previous.get("mvc_biceps") if previous else None
    prev_mvc_triceps = previous.get("mvc_triceps") if previous else None

    mvc_biceps = blend_with_history(mvc_biceps_new, prev_mvc_biceps, config.CALIBRATION_BLEND_WEIGHT)
    mvc_triceps = blend_with_history(mvc_triceps_new, prev_mvc_triceps, config.CALIBRATION_BLEND_WEIGHT)

    if previous is not None:
        print(f"blending with previous session (weight {config.CALIBRATION_BLEND_WEIGHT} new / "
              f"{1 - config.CALIBRATION_BLEND_WEIGHT:.2f} prior)")

    threshold_biceps = mvc_biceps * config.DEFAULT_MVC_THRESHOLD_PCT
    threshold_triceps = mvc_triceps * config.DEFAULT_MVC_THRESHOLD_PCT

    print(f"biceps MVC: {mvc_biceps:.4f}  threshold: {threshold_biceps:.4f}")
    print(f"triceps MVC: {mvc_triceps:.4f}  threshold: {threshold_triceps:.4f}")

    rest_windows = windows_from_envelope(rest_b, config.FEATURE_WINDOW_MS, config.FEATURE_UPDATE_MS)
    rest_windows += windows_from_envelope(rest_t, config.FEATURE_WINDOW_MS, config.FEATURE_UPDATE_MS)

    active_windows = windows_from_envelope(contraction_b, config.FEATURE_WINDOW_MS, config.FEATURE_UPDATE_MS)
    active_windows += windows_from_envelope(contraction_t, config.FEATURE_WINDOW_MS, config.FEATURE_UPDATE_MS)

    X, y = [], []
    for w in rest_windows:
        X.append(extract_feature_vector(w))
        y.append(0)
    for w in active_windows:
        X.append(extract_feature_vector(w))
        y.append(1)

    X = np.array(X)
    y = np.array(y)

    clf = ActivationClassifier()
    clf.train(X, y)

    print(f"classifier trained on {clf.n_train_samples} samples, "
          f"train acc {clf.train_accuracy:.3f}, val acc {clf.val_accuracy:.3f}")

    if clf.val_accuracy is not None and clf.val_accuracy < config.CALIBRATION_MIN_TRAIN_ACCURACY:
        print(f"WARNING: validation accuracy below {config.CALIBRATION_MIN_TRAIN_ACCURACY}, "
              f"classifier may be unreliable. consider recalibrating with cleaner trials.")

    profile = {
        "device_id": config.DEVICE_ID,
        "firmware_version": config.FIRMWARE_VERSION,
        "mvc_biceps": mvc_biceps,
        "mvc_triceps": mvc_triceps,
        "threshold_biceps": threshold_biceps,
        "threshold_triceps": threshold_triceps,
        "raw_trials_biceps": mvc_trials["biceps"],
        "raw_trials_triceps": mvc_trials["triceps"],
        "classifier": clf.to_dict(),
        "calibrated_at": time.time(),
    }

    with open(config.CALIB_PROFILE_PATH, "w") as f:
        json.dump(profile, f, indent=2)

    append_history({
        "calibrated_at": profile["calibrated_at"],
        "mvc_biceps": mvc_biceps,
        "mvc_triceps": mvc_triceps,
        "train_accuracy": clf.train_accuracy,
        "val_accuracy": clf.val_accuracy,
    })

    print(f"calibration saved to {config.CALIB_PROFILE_PATH}")


if __name__ == "__main__":
    run_calibration()
