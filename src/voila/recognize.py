# encoding: utf-8
import struct
import time
import logging
from collections import defaultdict
import numpy as np

from .calibrator import BaseCalibrator, CleanCalibrator, MicrophoneCalibrator
from .database import Database
from .decoder import read
from .fingerprint import CleanFingerprintStrategy, MicrophoneFingerprintStrategy

log = logging.getLogger(__name__)

DEFAULT_FS = 44100
DEFAULT_WINDOW_SIZE = 4096
DEFAULT_OVERLAP_RATIO = 0.5

MIN_REFINED_ALIGNED = 2
MIN_REFINED_SCORE = 2.0
MIN_CONFIDENCE = 25
MIN_CONFIDENCE_CLEAN = 40
MIN_REFINED_SCORE_MIC = 1.0


class RecognizerBase:
    SONG_ID = "song_id"
    SONG_TRACK = "song_name"
    SONG_ARTIST = "artist"
    SONG_ALBUM = "album"
    SONG_ARTWORK = "artwork_base64"
    CONFIDENCE = "confidence"
    FINGERPRINT_COUNT = "fingerprint_count"
    MATCH_TIME = "match_time"
    OFFSET = "offset"
    OFFSET_SECS = "offset_seconds"
    LAST_OFFSET = "last_offset"
    LAST_OFFSET_SECS = "last_offset_seconds"

    def __init__(self, voila, fingerprint_strategy, calibrator=None, is_microphone=False):
        self.voila = voila
        self.fingerprint_strategy = fingerprint_strategy
        self.calibrator = calibrator or BaseCalibrator()
        self.is_microphone = is_microphone
        log.debug(
            "Recognizer initialized: %s, is_microphone=%s, calibrator=%s",
            type(self).__name__, self.is_microphone, type(self.calibrator).__name__
        )

    def recognize(self, *args, **kwargs):
        raise NotImplementedError

    # Exact verification of a candidate song against query hashes
    def _exact_verify(self, sid, query_hashes, max_hashes=2000, window_width=5):
        if not query_hashes:
            log.debug("No query hashes provided")
            return 0, 0, 0, 0, 0, 0

        total_songs = max(1, int(self.voila.db.get_num_songs() or 1))
        qhashes = query_hashes[:max_hashes]

        diffs, weights = [], []
        matched_hashes = 0
        max_offset = 0

        for h_int, q_off in qhashes:
            hash_val = struct.pack("<Q", int(h_int) & 0xFFFFFFFFFFFFFFFF)
            entries = list(self.voila.db.query(hash_val))
            if not entries:
                continue

            doc_freq = len({e_sid for e_sid, _ in entries})
            idf_weight = np.log1p((1 + total_songs) / (1 + doc_freq))
            weight_per_match = max(0.0001, idf_weight)

            for e_sid, db_off in entries:
                if int(e_sid) == int(sid):
                    diffs.append(int(db_off) - int(q_off))
                    weights.append(weight_per_match)
                    matched_hashes += 1
                    max_offset = max(max_offset, int(db_off))

        if not diffs:
            log.debug("No matching diffs for song_id=%s", sid)
            return 0, 0, 0, 0, 0, 0

        log.debug("Song %s: matched_hashes=%d", sid, matched_hashes)

        arr = np.array(diffs, dtype=np.int64)
        w = np.array(weights, dtype=np.float32)
        min_d, max_d = int(arr.min()), int(arr.max())
        counts = np.bincount(arr - min_d, weights=w, minlength=(max_d - min_d + 1))

        win = max(1, window_width)
        conv = np.convolve(counts, np.ones(win, dtype=np.float32), mode="same")
        best_idx = int(conv.argmax())
        best_weighted_sum = float(conv[best_idx])
        center = best_idx + min_d

        cluster_mask = (arr >= center - win // 2) & (arr < center + win // 2 + 1)
        peak_std = float(np.std(arr[cluster_mask])) if np.any(cluster_mask) else 0.0
        coverage = best_weighted_sum / max(1e-6, float(np.sum(w)))
        refined_score = best_weighted_sum * (1 + coverage) / (1 + peak_std / 200.0)
        matched_count = int(cluster_mask.sum())

        log.debug("Exact verify: song_id=%s, score=%.2f, matched=%d, center=%d, peak_std=%.2f",
                  sid, refined_score, matched_count, center, peak_std)

        return best_weighted_sum, peak_std, refined_score, center, matched_count, max_offset

    # Alignment
    def _align_matches(self, matches, query_hashes=None,
                       min_absolute=3,
                       base_bin_size=8,
                       rescore_top_n=8,
                       max_hashes_per_candidate=2000):

        if not matches:
            log.debug("No matches returned from DB for alignment")
            return None

        log.debug("Aligning %d matches", len(matches))

        # Group matches by song_id and collect offset pairs
        song_pairs = defaultdict(list)
        for sid, q_off, db_off in matches:
            song_pairs[int(sid)].append((int(q_off), int(db_off)))

        log.debug("Candidate songs: %d", len(song_pairs))

        # Course alignment analysis per candidate song
        coarse_info = {}

        for song_id, pairs in song_pairs.items():
            offsets = np.array([db - q for q, db in pairs], dtype=np.int64)

            total_matches = len(offsets)
            std_all = float(np.std(offsets))

            bin_size = int(std_all * 0.3)
            bin_size = max(base_bin_size, min(bin_size, 64))

            bins = defaultdict(int)
            for off in offsets:
                bins[int(off / bin_size)] += 1

            best_bucket, aligned = max(bins.items(), key=lambda x: x[1])
            rep_offset = int(best_bucket * bin_size)

            ratio = aligned / total_matches

            min_ratio = max(0.10, min(0.6, 2.5 / max(1, total_matches)))
            min_abs = min_absolute if total_matches >= 4 else max(1, min_absolute - 1)

            coarse_info[song_id] = {
                "aligned": aligned,
                "total": total_matches,
                "ratio": ratio,
                "min_abs": min_abs,
                "min_ratio": min_ratio,
                "rep_offset": rep_offset
            }

        # Filter candidates based on coarse alignment results
        # filtered = {
        #     sid: info for sid, info in coarse_info.items()
        #     if info["aligned"] >= info["min_abs"] and info["ratio"] >= info["min_ratio"]
        # }

        filtered = {}

        for sid, info in coarse_info.items():
            if (
                info["aligned"] >= info["min_abs"]
                and info["ratio"] >= info["min_ratio"]
            ):
                filtered[sid] = info
                continue

            # Rescue high-volume candidates
            elif info["total"] >= 200:   # tune this (start 150–300)
                filtered[sid] = info

        if not filtered:
            log.debug("Strict filter rejected all; relaxing...")
            filtered = {
                sid: info for sid, info in coarse_info.items()
                if info["aligned"] >= max(1, info["min_abs"] - 1) and info["ratio"] >= 0.08
            }

        if not filtered:
            log.debug("No candidates after filtering")
            return None

        top_candidates = sorted(
            filtered.items(),
            key=lambda x: (
                x[1]["aligned"] * 2 +
                np.log1p(x[1]["total"]) * 3
            ),
            reverse=True
        )[:rescore_top_n]

        # Verify top candidates with exact scoring
        rescored = {}

        for sid, info in top_candidates:
            if isinstance(self.calibrator, MicrophoneCalibrator):
                verify_window = 80
            else:
                verify_window = 5

            wsum, pstd, score, center, matched, last_offset = self._exact_verify(
                sid,
                query_hashes,
                max_hashes=max_hashes_per_candidate,
                window_width=verify_window
            )

            rescored[sid] = {
                "score": score,
                "matched": matched,
                "wsum": wsum,
                "center": center,
                "last_offset": last_offset,
                "coarse": info
            }

            log.debug("Rescored: sid=%s score=%.2f matched=%d", sid, score, matched)

        # Determine the best candidate based on refined score
        def final_score(r):
            return r["score"] + (r["coarse"]["total"] * 0.15)

        best_sid = max(rescored.keys(), key=lambda k: final_score(rescored[k]))
        best = rescored[best_sid]

        cal = self.calibrator
        confidence = cal.compute_confidence(best["matched"], best["wsum"])

        if not cal.is_valid(best["matched"], best["score"], confidence):
            log.debug("Failed calibrator validation")
            return None

        song = self.voila.db.get_song_by_id(best_sid)
        if not song:
            return None

        offset = best["coarse"]["rep_offset"]

        offset_secs = round(
            offset / DEFAULT_FS * DEFAULT_WINDOW_SIZE * DEFAULT_OVERLAP_RATIO,
            5
        )

        last_offset_secs = round(
            best["last_offset"] / DEFAULT_FS * DEFAULT_WINDOW_SIZE * DEFAULT_OVERLAP_RATIO,
            5
        )

        log.debug(
            "WINNER: sid=%s score=%.2f matched=%d coarse_offset=%d",
            best_sid,
            best["score"],
            best["matched"],
            best["coarse"]["rep_offset"]
        )

        return {
            self.SONG_ID: best_sid,
            self.SONG_TRACK: song.get(self.SONG_TRACK, ""),
            self.SONG_ARTIST: song.get(self.SONG_ARTIST, ""),
            self.SONG_ALBUM: song.get(self.SONG_ALBUM, ""),
            self.SONG_ARTWORK: song.get(self.SONG_ARTWORK),
            self.CONFIDENCE: confidence,
            self.OFFSET: int(offset),
            self.OFFSET_SECS: offset_secs,
            self.LAST_OFFSET: int(best["last_offset"]),
            self.LAST_OFFSET_SECS: last_offset_secs,
            Database.FIELD_FILE_SHA1: song.get(Database.FIELD_FILE_SHA1),
        }

    def recognize_from_hashes(self, query_hashes):
        query = [
            (struct.pack("<Q", int(h) & 0xFFFFFFFFFFFFFFFF), int(o))
            for h, o in query_hashes
        ]
        matches = list(self.voila.db.return_matches_for_fingerprints(query))
        return self._align_matches(matches, query_hashes=query_hashes)


class FileRecognizer(RecognizerBase):
    def __init__(self, voila, fingerprint_strategy, calibrator=None, is_microphone=False):
        super().__init__(voila, fingerprint_strategy, calibrator)

    def recognize(self, filename):
        frames, _, _ = read(filename, self.voila.limit)
        t0 = time.time()

        all_hashes = []
        for f in frames:
            all_hashes.extend(self.fingerprint_strategy.fingerprint(f))

        query = [(struct.pack("<Q", int(h)), int(o)) for h, o in all_hashes]
        matches = list(self.voila.db.return_matches_for_fingerprints(query))

        result = self._align_matches(matches, query_hashes=all_hashes)
        if result:
            result["match_time"] = time.time() - t0
        return result

    def recognize_for_song(self, filepath, song_id):
        frames, _, _ = read(filepath, self.voila.limit)

        all_hashes = []
        matches = []

        for f in frames:
            hashes = self.fingerprint_strategy.fingerprint(f)
            all_hashes.extend(hashes)

            query = [(struct.pack("<Q", int(h)), int(o)) for h, o in hashes]
            matches.extend(self.voila.db.return_matches_for_song(song_id, query))

        return self._align_matches(matches, query_hashes=all_hashes)


class MicrophoneRecognizer(RecognizerBase):
    def __init__(self, voila, fingerprint_strategy, calibrator=None):
        super().__init__(voila, fingerprint_strategy, calibrator, is_microphone=True)

    def recognize(self, filename):
        frames, _, _ = read(filename, self.voila.limit)
        t0 = time.time()

        all_hashes = []
        for f in frames:
            all_hashes.extend(self.fingerprint_strategy.fingerprint(f))

        query = [(struct.pack("<Q", int(h)), int(o)) for h, o in all_hashes]
        matches = list(self.voila.db.return_matches_for_fingerprints(query))

        result = self._align_matches(matches, query_hashes=all_hashes)
        if result:
            result["match_time"] = time.time() - t0
        return result

    def recognize_for_song(self, filepath, song_id):
        frames, _, _ = read(filepath, self.voila.limit)

        all_hashes = []
        matches = []

        for f in frames:
            hashes = self.fingerprint_strategy.fingerprint(f)
            all_hashes.extend(hashes)

            query = [(struct.pack("<Q", int(h)), int(o)) for h, o in hashes]
            matches.extend(self.voila.db.return_matches_for_song(song_id, query))

        return self._align_matches(matches, query_hashes=all_hashes)

def get_recognizer(voila, profile: str):
    profile = (profile or "microphone").lower()

    if profile == "clean":
        return FileRecognizer(
            voila,
            fingerprint_strategy=CleanFingerprintStrategy(),
            calibrator=CleanCalibrator()
        )

    elif profile == "microphone":
        return MicrophoneRecognizer(
            voila,
            fingerprint_strategy=MicrophoneFingerprintStrategy(),
            calibrator=MicrophoneCalibrator()
        )

    else:
        raise ValueError(f"Unknown profile: {profile}")