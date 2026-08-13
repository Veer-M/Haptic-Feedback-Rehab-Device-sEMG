import time


IDLE = "idle"
RISING = "rising"
ACTIVE = "active"
FALLING = "falling"
REFRACTORY = "refractory"


class ChannelStateMachine:
    # plain threshold + hysteresis was flickering on marginal contractions
    # where the envelope hovers right around the calibrated threshold, so
    # this adds two confirmation windows: RISING has to hold above
    # threshold for rising_confirm_s before the channel actually goes
    # ACTIVE, and FALLING has to hold below threshold for falling_confirm_s
    # before it drops back to IDLE. asymmetric on purpose, falling is
    # longer than rising because cutting feedback off too eagerly mid
    # contraction felt worse than a slightly delayed onset during testing
    def __init__(self, name, rising_confirm_s, falling_confirm_s, refractory_s,
                 confidence_margin=0.15):
        self.name = name
        self.rising_confirm_s = rising_confirm_s
        self.falling_confirm_s = falling_confirm_s
        self.refractory_s = refractory_s
        self.confidence_margin = confidence_margin

        self.state = IDLE
        self.state_entered_at = time.monotonic()
        self.last_active_exit_at = 0.0

    def _transition(self, new_state, now):
        if new_state != self.state:
            self.state = new_state
            self.state_entered_at = now

    def update(self, threshold_pass, classifier_prob, now=None):
        if now is None:
            now = time.monotonic()

        confident_active = classifier_prob > (0.5 + self.confidence_margin)
        confident_rest = classifier_prob < (0.5 - self.confidence_margin)

        signal_says_active = threshold_pass and not confident_rest
        signal_says_rest = (not threshold_pass) or confident_rest

        if self.state == IDLE:
            if signal_says_active:
                self._transition(RISING, now)

        elif self.state == RISING:
            if not signal_says_active:
                self._transition(IDLE, now)
            elif now - self.state_entered_at >= self.rising_confirm_s:
                self._transition(ACTIVE, now)

        elif self.state == ACTIVE:
            if signal_says_rest:
                self._transition(FALLING, now)

        elif self.state == FALLING:
            if signal_says_active:
                self._transition(ACTIVE, now)
            elif now - self.state_entered_at >= self.falling_confirm_s:
                self._transition(REFRACTORY, now)
                self.last_active_exit_at = now

        elif self.state == REFRACTORY:
            if now - self.state_entered_at >= self.refractory_s:
                self._transition(IDLE, now)

        return self.state

    @property
    def is_driving(self):
        return self.state in (ACTIVE, FALLING)

    def force_idle(self, now=None):
        self._transition(IDLE, now or time.monotonic())
