class BaseCalibrator:
    def min_aligned(self):
        return 2

    def min_score(self):
        return 2.0

    def min_confidence(self):
        return 25

    def compute_confidence(self, matched, weighted_sum):
        return int(round(weighted_sum))

    def is_valid(self, matched, score, confidence):
        if matched < self.min_aligned():
            return False
        if score < self.min_score():
            return False
        if confidence < self.min_confidence():
            return False
        return True


class CleanCalibrator(BaseCalibrator):
    def min_score(self):
        return 2.0

    def min_confidence(self):
        return 8

    def compute_confidence(self, matched, weighted_sum):
        return int(round(weighted_sum))


class MicrophoneCalibrator(BaseCalibrator):
    def min_score(self):
        return 1.0

    def min_confidence(self):
        return 10

    def compute_confidence(self, matched, weighted_sum):
        return int(round(weighted_sum + matched * 2))