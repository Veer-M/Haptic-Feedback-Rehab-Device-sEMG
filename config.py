import os

DEVICE_ID = "sleeve-v2-left"
FIRMWARE_VERSION = "2.4.0"

SPI_BUS = 0
SPI_DEVICE = 0
SPI_MAX_SPEED_HZ = 1350000
SPI_RETRY_ATTEMPTS = 3
SPI_RETRY_BACKOFF_S = 0.002

ADC_CH_BICEPS = 0
ADC_CH_TRICEPS = 1
ADC_CH_BATTERY = 2
ADC_VREF = 3.3
ADC_RESOLUTION = 1023
ADC_OVERSAMPLE_N = 4

BATTERY_DIVIDER_RATIO = 2.0
BATTERY_FULL_V = 4.15
BATTERY_LOW_V = 3.4
BATTERY_CRITICAL_V = 3.1

# three motor sites on the forearm, roughly over where each nerve runs
# close enough to skin to be felt distinctly. the pi only has two real
# hardware pwm channels (PWM0/PWM1), so the busiest site (median, since
# it fires whenever EITHER muscle is active) and one of the two side
# sites get the hardware channels, the third rides pigpio's dma-timed
# software pwm on a plain gpio. didn't notice a felt difference between
# the two in practice but wanted the steadier timing on whichever motor
# gets driven most often
PWM_GPIO_RADIAL = 18   # hardware PWM0 - triceps side, dorsal/lateral forearm
PWM_GPIO_MEDIAN = 13   # hardware PWM1 - shared site, central volar forearm
PWM_GPIO_ULNAR = 21    # software PWM - biceps side, medial volar forearm near wrist crease

PWM_CARRIER_FREQ = 20000
SOFTWARE_PWM_FREQ = 4000
SOFTWARE_PWM_RANGE = 255

PWM_DUTY_MIN = 0.30
PWM_DUTY_MAX = 1.00
PWM_RAMP_STEP = 0.08
PWM_RAMP_INTERVAL_S = 0.01
PWM_THERMAL_COOLDOWN_S = 1.5
PWM_LOW_BATTERY_DUTY_CAP = 0.75

# median gets driven more often over a session than either side motor
# (fires on biceps alone, triceps alone, or both), so it gets a shorter
# sustained-high-duty allowance before the thermal guard steps in
MOTOR_THERMAL_MAX_SUSTAINED_S = {
    "radial": 4.0,
    "median": 3.0,
    "ulnar": 4.0,
}

MOTOR_MIN_DRIVE_INTENSITY = 0.05
MEDIAN_FUSION_MODE = "soft_or"  # "soft_or", "max", or "sum_clamped"

LED_GPIO_STATUS = 24
LED_GPIO_WARN = 25
BUTTON_GPIO_MODE_TOGGLE = 27
BUTTON_DEBOUNCE_MS = 40

SAMPLE_RATE_HZ = 200
LOOP_PERIOD_S = 1.0 / SAMPLE_RATE_HZ

HP_CUTOFF_HZ = 20.0
HP_Q = 0.707
HP_CASCADE_STAGES = 2

NOTCH_FREQ_HZ = 60.0
NOTCH_Q = 15.0

ENVELOPE_WINDOW_SAMPLES = 10
KALMAN_PROCESS_VAR = 1e-5
KALMAN_MEASURE_VAR = 3e-3

BASELINE_EMA_ALPHA = 0.0015
BASELINE_PERCENTILE = 20

FEATURE_WINDOW_MS = 150
FEATURE_UPDATE_MS = 50

HYSTERESIS_MS = 50
REFRACTORY_MS = 80
RISING_CONFIRM_MS = 30
FALLING_CONFIRM_MS = 120
DESPIKE_JUMP_VOLTS = 1.2

DEFAULT_MVC_THRESHOLD_PCT = 0.15
CLASSIFIER_PROB_SMOOTHING_ALPHA = 0.35
CLASSIFIER_CONFIDENCE_MARGIN = 0.15

CALIBRATION_TRIALS_PER_MUSCLE = 3
CALIBRATION_TRIAL_SECONDS = 3
CALIBRATION_REST_SECONDS = 8
CALIBRATION_BLEND_WEIGHT = 0.6
CALIBRATION_MIN_TRAIN_ACCURACY = 0.75

FEEDBACK_MODE_CONTINUOUS = "continuous"
FEEDBACK_MODE_PULSED = "pulsed"
FEEDBACK_MODE_DEFAULT = FEEDBACK_MODE_CONTINUOUS
PULSE_ON_MS = 120
PULSE_OFF_MS = 90

WATCHDOG_POLL_S = 0.25
FLATLINE_TIMEOUT_S = 2.0
FLATLINE_VARIANCE_THRESHOLD = 1e-5

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CALIB_PROFILE_PATH = os.path.join(BASE_DIR, "calibration_profile.json")
CALIB_HISTORY_PATH = os.path.join(BASE_DIR, "calibration_history.jsonl")
LOG_DIR = os.path.join(BASE_DIR, "logs")
LOG_ROTATE_MAX_BYTES = 5_000_000

CHANNEL_NAMES = ("biceps", "triceps")
MOTOR_NAMES = ("radial", "median", "ulnar")
