import numpy as np
import logging
from scipy.signal import stft
from scipy.ndimage import maximum_filter

log = logging.getLogger("core.fingerprint")

DEFAULT_FS = 44100
WINDOW_SIZE = 2048
HOP_SIZE = 1024


class FingerprintBase:
    def fingerprint(self, audio, fs=DEFAULT_FS):
        if isinstance(audio, list):
            audio = audio[0]

        duration = len(audio) / fs

        params = self.get_params(duration)
        base_fraction = self.get_amp_fraction(duration)

        spec = self.compute_spectrogram(audio, fs)
        amp_min = self.adaptive_amp_min(spec, base_fraction)

        peaks = self.get_2D_peaks(
            spec,
            params["PEAK_NEIGHBORHOOD_SIZE"],
            amp_min
        )

        hashes = self.generate_hashes(
            peaks,
            params["FAN_VALUE"],
            params["MAX_DT"]
        )

        log.info(
            "FP: duration=%.2f sec, peaks=%d, hashes=%d, density=%.2f hashes/sec",
            duration, len(peaks), len(hashes),
            len(hashes)/max(duration, 1e-6)
        )

        return hashes

    def get_params(self, duration):
        raise NotImplementedError

    def get_amp_fraction(self, duration):
        raise NotImplementedError

    def compute_spectrogram(self, audio, fs):
        _, _, Zxx = stft(
            audio,
            fs=fs,
            window="hann",
            nperseg=WINDOW_SIZE,
            noverlap=WINDOW_SIZE - HOP_SIZE,
            padded=False,
            boundary=None
        )
        magnitude = np.abs(Zxx)
        return 20 * np.log10(magnitude + 1e-10)

    def adaptive_amp_min(self, spec, base_fraction):
        median_db = np.median(spec)
        return max(1, median_db * base_fraction)

    def get_2D_peaks(self, spec, neighborhood_size, amp_min):
        neighborhood = maximum_filter(spec, size=(neighborhood_size, neighborhood_size))
        peaks_mask = (spec == neighborhood)
        peaks_mask &= (spec >= amp_min)
        coords = np.argwhere(peaks_mask)
        return [(t, f) for f, t in coords]

    def generate_hashes(self, peaks, fan_value, max_dt):
        peaks_sorted = sorted(peaks, key=lambda x: (x[0], -x[1]))
        hashes = []

        for i, (t1, f1) in enumerate(peaks_sorted):
            for j in range(1, fan_value):
                if i + j >= len(peaks_sorted):
                    break
                t2, f2 = peaks_sorted[i + j]
                dt = t2 - t1
                if dt <= 0 or dt > max_dt:
                    continue

                h = (
                    (int(f1) & 0xFFFF)
                    | ((int(f2) & 0xFFFF) << 16)
                    | ((int(dt) & 0xFFFFFFFF) << 32)
                )
                hashes.append((h, int(t1)))

        return hashes


class CleanFingerprintStrategy(FingerprintBase):

    FULL_PARAMS = {
        "PEAK_NEIGHBORHOOD_SIZE": 20,
        "FAN_VALUE": 7,
        "MAX_DT": 120
    }

    CLIP_PARAMS = {
        "PEAK_NEIGHBORHOOD_SIZE": 10,
        "FAN_VALUE": 7,
        "MAX_DT": 8
    }

    CLIP_DURATION_THRESHOLD = 30

    def get_params(self, duration):
        return self.FULL_PARAMS if duration >= self.CLIP_DURATION_THRESHOLD else self.CLIP_PARAMS

    def get_amp_fraction(self, duration):
        return 0.3


class MicrophoneFingerprintStrategy(FingerprintBase):

    MIC_PARAMS = {
        "PEAK_NEIGHBORHOOD_SIZE": 8,
        "FAN_VALUE": 10,
        "MAX_DT": 12
    }

    def get_params(self, duration):
        return self.MIC_PARAMS

    def get_amp_fraction(self, duration):
        return 0.15