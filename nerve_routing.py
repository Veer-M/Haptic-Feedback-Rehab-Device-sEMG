import config


def soft_or(a, b):
    # probabilistic-OR style combine instead of a plain sum. plain sum
    # clips ugly right at the point where you'd want it to feel smoothest
    # (both muscles moderately active at once), this saturates more
    # gracefully toward 1.0 as either input climbs, and if only one side
    # is contributing it degrades back to roughly that side's own value
    return 1.0 - (1.0 - a) * (1.0 - b)


class NerveRouter:
    # forearm has three motor sites loosely following where the radial,
    # median, and ulnar nerves run close enough to skin to be distinctly
    # felt: radial dorsal/lateral, median central volar, ulnar medial
    # volar near the wrist crease. biceps (flexion) and triceps
    # (extension) each only "belong" to two of the three sites, with
    # median as the one they share, which is what gives the both-active
    # case its all-three-motors feel without needing any explicit special
    # casing for it
    def __init__(self, min_drive=config.MOTOR_MIN_DRIVE_INTENSITY,
                 fusion_mode=config.MEDIAN_FUSION_MODE):
        self.min_drive = min_drive
        self.fusion_mode = fusion_mode

    def _fuse_median(self, b, t):
        if self.fusion_mode == "max":
            return max(b, t)
        if self.fusion_mode == "sum_clamped":
            return min(1.0, b + t)
        return soft_or(b, t)

    def _apply_floor(self, value):
        return value if value >= self.min_drive else 0.0

    def route(self, biceps_driving, biceps_intensity, triceps_driving, triceps_intensity):
        b = biceps_intensity if biceps_driving else 0.0
        t = triceps_intensity if triceps_driving else 0.0

        ulnar = self._apply_floor(b)
        radial = self._apply_floor(t)
        median = self._apply_floor(self._fuse_median(b, t))

        return {
            "radial": radial,
            "median": median,
            "ulnar": ulnar,
        }
