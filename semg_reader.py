import time
import spidev
import config


class SPIReadError(Exception):
    pass


class MCP3008:
    def __init__(self, bus=config.SPI_BUS, device=config.SPI_DEVICE, speed=config.SPI_MAX_SPEED_HZ):
        self.spi = spidev.SpiDev()
        self.spi.open(bus, device)
        self.spi.max_speed_hz = speed

    def read_channel_raw(self, channel):
        if channel < 0 or channel > 7:
            raise ValueError("MCP3008 channel must be 0-7")

        last_error = None
        for attempt in range(config.SPI_RETRY_ATTEMPTS):
            try:
                cmd = 0b11 << 6 | channel << 3
                resp = self.spi.xfer2([1, cmd, 0])
                raw = ((resp[1] & 3) << 8) + resp[2]
                if raw < 0 or raw > config.ADC_RESOLUTION:
                    raise SPIReadError(f"adc channel {channel} returned out-of-range value {raw}")
                return raw
            except Exception as e:
                last_error = e
                time.sleep(config.SPI_RETRY_BACKOFF_S * (attempt + 1))
        raise SPIReadError(f"channel {channel} read failed after {config.SPI_RETRY_ATTEMPTS} attempts: {last_error}")

    def read_channel_oversampled(self, channel, n=config.ADC_OVERSAMPLE_N):
        total = 0
        for _ in range(n):
            total += self.read_channel_raw(channel)
        return total / n

    def read_voltage(self, channel, oversample=True):
        raw = self.read_channel_oversampled(channel) if oversample else self.read_channel_raw(channel)
        return (raw / config.ADC_RESOLUTION) * config.ADC_VREF

    def close(self):
        self.spi.close()


class SEMGReader:
    def __init__(self, biceps_ch=config.ADC_CH_BICEPS, triceps_ch=config.ADC_CH_TRICEPS,
                 battery_ch=config.ADC_CH_BATTERY):
        self.adc = MCP3008()
        self.biceps_ch = biceps_ch
        self.triceps_ch = triceps_ch
        self.battery_ch = battery_ch

        self.dc_offset_biceps = 0.0
        self.dc_offset_triceps = 0.0
        self._calibrated = False

    def calibrate_dc_offset(self, samples=64, settle_s=0.002):
        # myoware's own analog stage should center around vref/2 at rest
        # but component tolerances and cable capacitance shift that a bit
        # per unit. average a burst of samples right at boot, before
        # anyone's necessarily even relaxed, and subtract the ac-coupled
        # part later relies on the highpass filter anyway, this offset is
        # mostly just for sanity checking and the flatline/disconnect check
        b_total = 0.0
        t_total = 0.0
        for _ in range(samples):
            b_total += self.adc.read_voltage(self.biceps_ch)
            t_total += self.adc.read_voltage(self.triceps_ch)
            time.sleep(settle_s)
        self.dc_offset_biceps = b_total / samples
        self.dc_offset_triceps = t_total / samples
        self._calibrated = True
        return self.dc_offset_biceps, self.dc_offset_triceps

    def read_raw(self):
        b = self.adc.read_voltage(self.biceps_ch)
        t = self.adc.read_voltage(self.triceps_ch)
        return b, t

    def read_battery_voltage(self):
        v_adc = self.adc.read_voltage(self.battery_ch, oversample=True)
        return v_adc * config.BATTERY_DIVIDER_RATIO

    def battery_fraction(self):
        v = self.read_battery_voltage()
        span = config.BATTERY_FULL_V - config.BATTERY_LOW_V
        frac = (v - config.BATTERY_LOW_V) / span
        return max(0.0, min(1.0, frac))

    def signal_quality_check(self, duration_s=1.5):
        # quick pre-flight check: sample both channels for a short window
        # and flag if either looks flatlined (electrode not making contact,
        # dead battery on the sensor board) or pinned at rail (short/bad
        # ground). doesn't replace real impedance measurement but catches
        # the common failure modes before wasting someone's time on a
        # calibration session that'll just be garbage
        n = int(duration_s * 50)
        b_vals = []
        t_vals = []
        for _ in range(n):
            b, t = self.read_raw()
            b_vals.append(b)
            t_vals.append(t)
            time.sleep(1.0 / 50)

        report = {}
        for name, vals in (("biceps", b_vals), ("triceps", t_vals)):
            spread = max(vals) - min(vals)
            mean_v = sum(vals) / len(vals)
            pinned = mean_v < 0.05 or mean_v > (config.ADC_VREF - 0.05)
            flat = spread < 0.01
            report[name] = {
                "mean_v": mean_v,
                "spread_v": spread,
                "pinned": pinned,
                "flat": flat,
                "ok": not pinned and not flat,
            }
        return report

    def close(self):
        self.adc.close()
