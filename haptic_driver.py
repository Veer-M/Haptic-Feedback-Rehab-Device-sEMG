import time
import pigpio
import config


class ThermalGuard:
    # the LRA datasheet gives a continuous rating but running it pinned at
    # full duty for a long stretch heats the driver transistor more than
    # the motor itself. this is a crude time-at-high-duty tracker rather
    # than an actual temp sensor, if duty stays above the threshold longer
    # than the allowed sustained window it forces a brief cooldown dip
    def __init__(self, max_sustained_s, cooldown_s, high_duty_threshold=0.70):
        self.max_sustained_s = max_sustained_s
        self.cooldown_s = cooldown_s
        self.high_duty_threshold = high_duty_threshold
        self.high_duty_since = None
        self.cooling_until = None

    def evaluate(self, requested_duty, now):
        if self.cooling_until is not None:
            if now < self.cooling_until:
                return min(requested_duty, self.high_duty_threshold * 0.5)
            self.cooling_until = None

        if requested_duty >= self.high_duty_threshold:
            if self.high_duty_since is None:
                self.high_duty_since = now
            elif now - self.high_duty_since >= self.max_sustained_s:
                self.cooling_until = now + self.cooldown_s
                self.high_duty_since = None
                return min(requested_duty, self.high_duty_threshold * 0.5)
        else:
            self.high_duty_since = None

        return requested_duty


class HapticActuator:
    # two of these run on the pi's real hardware PWM channels (PWM0 on
    # gpio18, PWM1 on gpio13), the third has to fall back to pigpio's
    # software PWM since there's no third hardware channel available on
    # stock hardware. pigpio's software PWM is DMA-timed rather than
    # bit-banged in the calling process so it's still a lot steadier than
    # something like RPi.GPIO's software PWM, just capped at a lower
    # carrier frequency and duty resolution than the hardware channels get
    def __init__(self, pi, gpio_pin, name, mode="hardware",
                 carrier_freq=config.PWM_CARRIER_FREQ,
                 sw_freq=config.SOFTWARE_PWM_FREQ,
                 sw_range=config.SOFTWARE_PWM_RANGE,
                 duty_min=config.PWM_DUTY_MIN, duty_max=config.PWM_DUTY_MAX,
                 ramp_step=config.PWM_RAMP_STEP):
        self.pi = pi
        self.gpio = gpio_pin
        self.name = name
        self.mode = mode
        self.freq = carrier_freq
        self.sw_freq = sw_freq
        self.sw_range = sw_range
        self.duty_min = duty_min
        self.duty_max = duty_max
        self.ramp_step = ramp_step
        self.current_duty = 0.0

        max_sustained = config.MOTOR_THERMAL_MAX_SUSTAINED_S.get(name, 4.0)
        self.thermal_guard = ThermalGuard(max_sustained, config.PWM_THERMAL_COOLDOWN_S)

        if self.mode == "hardware":
            self.pi.hardware_PWM(self.gpio, self.freq, 0)
        else:
            self.pi.set_PWM_frequency(self.gpio, self.sw_freq)
            self.pi.set_PWM_range(self.gpio, self.sw_range)
            self.pi.set_PWM_dutycycle(self.gpio, 0)

    def _apply(self, duty):
        duty = max(0.0, min(1.0, duty))
        if self.mode == "hardware":
            self.pi.hardware_PWM(self.gpio, self.freq, int(duty * 1000000))
        else:
            self.pi.set_PWM_dutycycle(self.gpio, int(duty * self.sw_range))
        self.current_duty = duty

    def set_intensity(self, intensity, battery_frac=1.0, now=None):
        if now is None:
            now = time.monotonic()

        duty_cap = self.duty_max
        if battery_frac < 0.25:
            duty_cap = min(self.duty_max, config.PWM_LOW_BATTERY_DUTY_CAP)

        if intensity <= 0.0:
            target = 0.0
        else:
            target = self.duty_min + intensity * (duty_cap - self.duty_min)
            target = min(target, duty_cap)

        target = self.thermal_guard.evaluate(target, now)

        if target > self.current_duty:
            step = min(self.ramp_step, target - self.current_duty)
            self._apply(self.current_duty + step)
        elif target < self.current_duty:
            step = min(self.ramp_step, self.current_duty - target)
            self._apply(self.current_duty - step)

    def off(self):
        self._apply(0.0)

    def self_test_buzz(self, pulses, duty=0.6, on_s=0.15, off_s=0.12):
        for _ in range(pulses):
            self._apply(duty)
            time.sleep(on_s)
            self._apply(0.0)
            time.sleep(off_s)


class StatusLED:
    def __init__(self, pi, gpio_pin):
        self.pi = pi
        self.gpio = gpio_pin
        self.pi.set_mode(self.gpio, pigpio.OUTPUT)
        self.pi.write(self.gpio, 0)

    def on(self):
        self.pi.write(self.gpio, 1)

    def off(self):
        self.pi.write(self.gpio, 0)

    def blink(self, times, on_s=0.1, off_s=0.1):
        for _ in range(times):
            self.on()
            time.sleep(on_s)
            self.off()
            time.sleep(off_s)


class PulseModulator:
    # continuous proportional vibration is nice for fine feedback but
    # habituates fast for people with reduced tactile sensitivity, a
    # pulsed pattern (short bursts rather than one continuous tone) stays
    # noticeable longer during extended holds
    def __init__(self, on_ms, off_ms):
        self.period_s = (on_ms + off_ms) / 1000.0
        self.on_frac = on_ms / (on_ms + off_ms)
        self.phase_start = None

    def gate(self, base_intensity, now):
        if base_intensity <= 0.0:
            self.phase_start = None
            return 0.0
        if self.phase_start is None:
            self.phase_start = now
        phase = (now - self.phase_start) % self.period_s
        return base_intensity if phase < (self.on_frac * self.period_s) else 0.0


class HapticSystem:
    def __init__(self, feedback_mode=config.FEEDBACK_MODE_DEFAULT):
        self.pi = pigpio.pi()
        if not self.pi.connected:
            raise RuntimeError("could not connect to pigpio daemon, is pigpiod running?")

        self.actuators = {
            "radial": HapticActuator(self.pi, config.PWM_GPIO_RADIAL, "radial", mode="hardware"),
            "median": HapticActuator(self.pi, config.PWM_GPIO_MEDIAN, "median", mode="hardware"),
            "ulnar": HapticActuator(self.pi, config.PWM_GPIO_ULNAR, "ulnar", mode="software"),
        }

        self.led_status = StatusLED(self.pi, config.LED_GPIO_STATUS)
        self.led_warn = StatusLED(self.pi, config.LED_GPIO_WARN)

        self.feedback_mode = feedback_mode
        self.pulse_mods = {name: PulseModulator(config.PULSE_ON_MS, config.PULSE_OFF_MS)
                            for name in self.actuators}

    def drive(self, motor_intensities, battery_frac=1.0):
        now = time.monotonic()

        for name, actuator in self.actuators.items():
            intensity = motor_intensities.get(name, 0.0)

            if self.feedback_mode == config.FEEDBACK_MODE_PULSED:
                intensity = self.pulse_mods[name].gate(intensity, now)

            actuator.set_intensity(intensity, battery_frac=battery_frac, now=now)

    def all_off(self):
        for actuator in self.actuators.values():
            actuator.off()

    def startup_self_test(self):
        # buzz each motor a different number of times so whoever's wiring
        # the sleeve can confirm each one is on the right gpio and mounted
        # over the right spot just by counting pulses, without needing a
        # multimeter or a laptop nearby
        self.led_status.on()
        self.actuators["radial"].self_test_buzz(pulses=1)
        time.sleep(0.2)
        self.actuators["median"].self_test_buzz(pulses=2)
        time.sleep(0.2)
        self.actuators["ulnar"].self_test_buzz(pulses=3)

    def shutdown(self):
        self.all_off()
        time.sleep(0.05)
        self.led_status.off()
        self.led_warn.off()
        for actuator in self.actuators.values():
            if actuator.mode == "hardware":
                self.pi.hardware_PWM(actuator.gpio, 0, 0)
            else:
                self.pi.set_PWM_dutycycle(actuator.gpio, 0)
        self.pi.stop()
