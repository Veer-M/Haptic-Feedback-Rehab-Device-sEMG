import math
from collections import deque


class Biquad:
    def __init__(self, b0, b1, b2, a1, a2):
        self.b0, self.b1, self.b2 = b0, b1, b2
        self.a1, self.a2 = a1, a2
        self.x1 = 0.0
        self.x2 = 0.0
        self.y1 = 0.0
        self.y2 = 0.0

    def process(self, x):
        y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2 - self.a1 * self.y1 - self.a2 * self.y2
        self.x2 = self.x1
        self.x1 = x
        self.y2 = self.y1
        self.y1 = y
        return y

    def reset(self):
        self.x1 = self.x2 = self.y1 = self.y2 = 0.0

    @staticmethod
    def highpass(cutoff_hz, fs, q):
        w0 = 2 * math.pi * cutoff_hz / fs
        cosw0 = math.cos(w0)
        alpha = math.sin(w0) / (2 * q)

        b0 = (1 + cosw0) / 2
        b1 = -(1 + cosw0)
        b2 = (1 + cosw0) / 2
        a0 = 1 + alpha
        a1 = -2 * cosw0
        a2 = 1 - alpha

        return Biquad(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)

    @staticmethod
    def lowpass(cutoff_hz, fs, q):
        w0 = 2 * math.pi * cutoff_hz / fs
        cosw0 = math.cos(w0)
        alpha = math.sin(w0) / (2 * q)

        b0 = (1 - cosw0) / 2
        b1 = 1 - cosw0
        b2 = (1 - cosw0) / 2
        a0 = 1 + alpha
        a1 = -2 * cosw0
        a2 = 1 - alpha

        return Biquad(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)

    @staticmethod
    def notch(center_hz, fs, q):
        w0 = 2 * math.pi * center_hz / fs
        cosw0 = math.cos(w0)
        alpha = math.sin(w0) / (2 * q)

        b0 = 1
        b1 = -2 * cosw0
        b2 = 1
        a0 = 1 + alpha
        a1 = -2 * cosw0
        a2 = 1 - alpha

        return Biquad(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)


class CascadedHighpass:
    # two biquad sections in series gets you closer to a real 4th order
    # rolloff instead of the pretty gentle 2nd order slope a single RBJ
    # section gives you. matters here because motion artifact and cable
    # sway sit right up against the low end of the emg band
    def __init__(self, cutoff_hz, fs, stages=2, q=0.707):
        self.stages = [Biquad.highpass(cutoff_hz, fs, q) for _ in range(stages)]

    def process(self, x):
        for stage in self.stages:
            x = stage.process(x)
        return x

    def reset(self):
        for stage in self.stages:
            stage.reset()


class KalmanEnvelope:
    # tracks the rectified signal with a 1d kalman filter instead of a flat
    # moving average. the moving average lags behind fast contraction onsets
    # by roughly half the window length, the kalman filter adapts its own
    # gain based on how noisy recent samples have looked so it tightens up
    # during clean holds and loosens during noisy bursts without needing a
    # fixed window size tuned by hand
    def __init__(self, process_var, measure_var, initial_estimate=0.0, initial_error=1.0):
        self.q = process_var
        self.r = measure_var
        self.estimate = initial_estimate
        self.error = initial_error

    def update(self, measurement):
        self.error += self.q
        gain = self.error / (self.error + self.r)
        self.estimate += gain * (measurement - self.estimate)
        self.error *= (1 - gain)
        return self.estimate

    def reset(self, initial_estimate=0.0, initial_error=1.0):
        self.estimate = initial_estimate
        self.error = initial_error


class AdaptiveBaseline:
    # slowly tracks the noise floor so the activation threshold isn't a
    # fixed number pulled from one calibration session. sweat changing
    # electrode impedance over the course of a wear session, temperature,
    # slight electrode shift, all of that drifts the resting envelope up
    # or down over minutes. this nudges a running low-percentile estimate
    # toward the current envelope value on every sample using a slow ema,
    # but only when the signal looks like rest (below the last known
    # threshold) so a sustained contraction doesn't drag the floor upward
    def __init__(self, alpha, initial_floor=0.0):
        self.alpha = alpha
        self.floor = initial_floor
        self.samples_seen = 0

    def update(self, envelope_value, current_threshold):
        self.samples_seen += 1
        if envelope_value <= current_threshold:
            self.floor += self.alpha * (envelope_value - self.floor)
        return self.floor

    def reset(self, initial_floor=0.0):
        self.floor = initial_floor
        self.samples_seen = 0


class MovingAverage:
    def __init__(self, size):
        self.size = size
        self.buf = deque(maxlen=size)
        self.total = 0.0

    def update(self, x):
        if len(self.buf) == self.size:
            self.total -= self.buf[0]
        self.buf.append(x)
        self.total += x
        return self.total / len(self.buf)

    def reset(self):
        self.buf.clear()
        self.total = 0.0


class Despiker:
    # rejects single-sample ADC glitches (bit flips from spi noise mostly)
    # by clamping any jump bigger than what's physiologically plausible
    # for one 5ms sample period back to the last good value
    def __init__(self, max_jump):
        self.max_jump = max_jump
        self.last = None
        self.rejected_count = 0

    def filter(self, x):
        if self.last is None:
            self.last = x
            return x
        if abs(x - self.last) > self.max_jump:
            self.rejected_count += 1
            x = self.last
        else:
            self.last = x
        return x

    def reset(self):
        self.last = None
        self.rejected_count = 0


class ChannelFilterChain:
    def __init__(self, fs, hp_cutoff, hp_q, notch_freq, notch_q, envelope_window,
                 despike_jump, hp_stages=2, use_kalman=True,
                 kalman_process_var=1e-5, kalman_measure_var=3e-3,
                 baseline_alpha=0.0015):
        self.despiker = Despiker(despike_jump)
        self.hp = CascadedHighpass(hp_cutoff, fs, stages=hp_stages, q=hp_q)
        self.notch = Biquad.notch(notch_freq, fs, notch_q)
        self.use_kalman = use_kalman
        if use_kalman:
            self.envelope = KalmanEnvelope(kalman_process_var, kalman_measure_var)
        else:
            self.envelope = MovingAverage(envelope_window)
        self.baseline = AdaptiveBaseline(baseline_alpha)
        self.last_raw = 0.0
        self.last_filtered = 0.0

    def process(self, raw_volts, current_threshold=0.0):
        x = self.despiker.filter(raw_volts)
        x = self.hp.process(x)
        x = self.notch.process(x)
        rectified = abs(x)

        if self.use_kalman:
            env = self.envelope.update(rectified)
        else:
            env = self.envelope.update(rectified)

        self.baseline.update(env, current_threshold)
        self.last_raw = raw_volts
        self.last_filtered = env
        return env

    def baseline_corrected(self):
        return max(0.0, self.last_filtered - self.baseline.floor)

    def reset(self):
        self.despiker.reset()
        self.hp.reset()
        self.notch.reset()
        if self.use_kalman:
            self.envelope.reset()
        else:
            self.envelope.reset()
        self.baseline.reset()
