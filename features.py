import numpy as np


def rms(window):
    arr = np.asarray(window, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(arr ** 2)))


def mav(window):
    arr = np.asarray(window, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.mean(np.abs(arr)))


def iemg(window):
    # integrated emg, just the raw area under the rectified signal rather
    # than the mean. correlates with mav for fixed window sizes but keeps
    # its own scale which the classifier can weight independently
    arr = np.asarray(window, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.sum(np.abs(arr)))


def waveform_length(window):
    arr = np.asarray(window, dtype=np.float64)
    if arr.size < 2:
        return 0.0
    return float(np.sum(np.abs(np.diff(arr))))


def willison_amplitude(window, threshold=0.015):
    # counts how many consecutive-sample differences exceed a small
    # threshold, a rough proxy for how "jagged" vs smooth the envelope is.
    # tends to run higher during genuine contraction onset than during
    # slow baseline wander of similar magnitude
    arr = np.asarray(window, dtype=np.float64)
    if arr.size < 2:
        return 0.0
    diffs = np.abs(np.diff(arr))
    return float(np.sum(diffs > threshold))


def zero_crossings(window, deadzone=0.01):
    arr = np.asarray(window, dtype=np.float64)
    if arr.size < 2:
        return 0
    signs = np.sign(arr)
    signs[np.abs(arr) < deadzone] = 0
    count = 0
    prev = 0
    for s in signs:
        if s == 0:
            continue
        if prev != 0 and s != prev:
            count += 1
        prev = s
    return count


def slope_sign_changes(window):
    arr = np.asarray(window, dtype=np.float64)
    if arr.size < 3:
        return 0
    d = np.diff(arr)
    count = 0
    for i in range(len(d) - 1):
        if d[i] * d[i + 1] < 0:
            count += 1
    return count


def extract_feature_vector(window):
    return np.array([
        rms(window),
        mav(window),
        iemg(window),
        waveform_length(window),
        willison_amplitude(window),
        zero_crossings(window),
        slope_sign_changes(window),
    ], dtype=np.float64)


FEATURE_NAMES = (
    "rms", "mav", "iemg", "waveform_length",
    "willison_amplitude", "zero_crossings", "slope_sign_changes",
)
