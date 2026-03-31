import lmdb
import logging
import msgpack
import struct
import threading
from itertools import zip_longest
from collections import defaultdict, OrderedDict

import numpy as np

log = logging.getLogger(__name__)

def grouper(iterable, n, fillvalue=None):
    args = [iter(iterable)] * n
    return ([_f for _f in values if _f] for values
            in zip_longest(fillvalue=fillvalue, *args))


class Database():
    type = "lmdb"
    FIELD_FILE_SHA1 = 'file_sha1'
    FIELD_SONG_ID = 'song_id'
    FIELD_SONG_TRACK = 'song_name'
    FIELD_SONG_ARTIST = 'artist'
    FIELD_SONG_ALBUM = 'album'
    FIELD_SONG_ARTWORK = 'artwork_base64'
    FIELD_OFFSET = 'offset'
    FIELD_HASH = 'hash'

    # DBI names
    DB_FINGERPRINTS = b"fingerprints"
    DB_SONGS        = b"songs"
    DB_SONG_HASHES  = b"song_hashes"
    DB_SONG_SHA1    = b"song_sha1"
    DB_STATS        = b"stats"

    # Entry formats
    _ENTRY_NEW_STRUCT = "<II"   # sid:uint32, offset:uint32  (8 bytes)
    _ENTRY_NEW_SIZE = struct.calcsize(_ENTRY_NEW_STRUCT)
    _ENTRY_OLD_STRUCT = "<IH"   # sid:uint32, offset:uint16  (6 bytes) - legacy
    _ENTRY_OLD_SIZE = struct.calcsize(_ENTRY_OLD_STRUCT)

    # Simple LRU cache to speed up hot-key lookups (key_bytes -> value_bytes)
    _CACHE_MAX = 32768

    def __init__(self, path="db", map_size=20 * 1024**3, readonly=False):
        self.env = lmdb.open(
            path,
            map_size=map_size,
            max_dbs=8,
            readonly=readonly,
            lock=not readonly,
            readahead=True,
            meminit=False,
        )

        with self.env.begin(write=not readonly) as txn:
            self.db_fingerprints = self.env.open_db(self.DB_FINGERPRINTS, txn=txn)
            self.db_songs = self.env.open_db(self.DB_SONGS, txn=txn)
            self.db_song_hashes = self.env.open_db(self.DB_SONG_HASHES, txn=txn, create=True)
            self.db_song_sha1 = self.env.open_db(self.DB_SONG_SHA1, txn=txn)
            self.db_stats = self.env.open_db(self.DB_STATS, txn=txn)

        self._lock = threading.Lock()
        self._cache = OrderedDict()

    # Lifecycle

    def setup(self):
        pass

    def empty(self):
        with self.env.begin(write=True) as txn:
            txn.drop(self.db_fingerprints, delete=False)
            txn.drop(self.db_songs, delete=False)
            txn.drop(self.db_song_sha1, delete=False)
            txn.drop(self.db_song_hashes, delete=False)
            txn.drop(self.db_stats, delete=False)
        with self._lock:
            self._cache.clear()

    def delete_unfingerprinted_songs(self):
        pass

    # Counters and stats

    def _get_stat_txn(self, txn, key):
        v = txn.get(key, db=self.db_stats)
        return int(v) if v else 0

    def _set_stat_txn(self, txn, key, value):
        txn.put(key, str(value).encode(), db=self.db_stats)

    def _get_stat(self, key):
        with self.env.begin() as txn:
            return self._get_stat_txn(txn, key)

    def _set_stat(self, key, value):
        with self.env.begin(write=True) as txn:
            self._set_stat_txn(txn, key, value)

    def get_num_songs(self):
        return self._get_stat(b"num_songs")

    def get_num_fingerprints(self):
        return self._get_stat(b"num_fingerprints")

    # Helper logic

    def _iter_entries(self, v):
        """
        Yields tuples (sid:int, offset:int) for byte blob v.
        Detects legacy 6-byte entries (<IH) and new 8-byte entries (<II).
        """
        if not v:
            return
        if len(v) % self._ENTRY_NEW_SIZE == 0:
            stride = self._ENTRY_NEW_SIZE
            fmt = self._ENTRY_NEW_STRUCT
        elif len(v) % self._ENTRY_OLD_SIZE == 0:
            stride = self._ENTRY_OLD_SIZE
            fmt = self._ENTRY_OLD_STRUCT
        else:
            # Unknown, assume new
            stride = self._ENTRY_NEW_SIZE
            fmt = self._ENTRY_NEW_STRUCT

        for i in range(0, len(v), stride):
            sid, offset = struct.unpack_from(fmt, v, i)
            yield int(sid), int(offset)

    def _pack_entries_new(self, entries):
        """
        Pack list of (sid, offset) tuples into new-format bytes (<II).
        """
        out = bytearray()
        for sid, offset in entries:
            out.extend(struct.pack(self._ENTRY_NEW_STRUCT, int(sid), int(offset & 0xFFFFFFFF)))
        return bytes(out)

    # LRU Cache for fingerprints DB entries

    def _cache_get(self, key):
        with self._lock:
            v = self._cache.get(key)
            if v is not None:
                # move to end (most-recently used)
                self._cache.move_to_end(key)
            return v

    def _cache_set(self, key, value):
        with self._lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            if len(self._cache) > self._CACHE_MAX:
                self._cache.popitem(last=False)

    # Songs Logic

    def insert_song(self, track, file_hash, artist=None, album=None, artwork=None):
        file_hash_b = bytes.fromhex(file_hash)

        with self.env.begin(write=True) as txn:
            existing = txn.get(file_hash_b, db=self.db_song_sha1)
            if existing:
                return struct.unpack("<I", existing)[0]

            next_id = self._get_stat_txn(txn, b"next_song_id") + 1
            self._set_stat_txn(txn, b"next_song_id", next_id)

            num_songs = self._get_stat_txn(txn, b"num_songs") + 1
            self._set_stat_txn(txn, b"num_songs", num_songs)

            song_data = {
                "song_id": next_id,
                "song_name": track,
                "artist": artist,
                "album": album,
                "artwork_base64": artwork,
                "file_sha1": file_hash,
                "fingerprinted": 0,
                "fingerprint_count": 0,
            }

            txn.put(
                struct.pack("<I", next_id),
                msgpack.packb(song_data, use_bin_type=True),
                db=self.db_songs
            )

            txn.put(
                file_hash_b,
                struct.pack("<I", next_id),
                db=self.db_song_sha1
            )

            return next_id


    def set_song_fingerprinted(self, sid):
        with self.env.begin(write=True) as txn:
            key = struct.pack("<I", sid)
            data = txn.get(key, db=self.db_songs)
            if not data:
                return
            song = msgpack.unpackb(data, raw=False)
            song["fingerprinted"] = 1
            txn.put(key, msgpack.packb(song, use_bin_type=True), db=self.db_songs)

    def get_song_by_id(self, sid):
        with self.env.begin() as txn:
            data = txn.get(struct.pack("<I", sid), db=self.db_songs)
            return msgpack.unpackb(data, raw=False) if data else None

    def get_song_by_file_sha1(self, file_sha1):
        with self.env.begin() as txn:
            sid = txn.get(bytes.fromhex(file_sha1), db=self.db_song_sha1)
            if not sid:
                return None
            data = txn.get(sid, db=self.db_songs)
            return msgpack.unpackb(data, raw=False)

    def get_songs(self):
        with self.env.begin() as txn:
            cursor = txn.cursor(self.db_songs)
            for _, data in cursor:
                song = msgpack.unpackb(data, raw=False)
                if song.get("fingerprinted"):
                    yield song

    def get_artists_by_letter(self, letter):
        letter = letter.lower()
        artists = set()

        with self.env.begin() as txn:
            cursor = txn.cursor(self.db_songs)
            for _, data in cursor:
                song = msgpack.unpackb(data, raw=False)
                artist = (song.get("artist") or "").strip()

                if artist.lower().startswith(letter):
                    artists.add(artist)

        return sorted(artists)


    def get_albums_by_artist(self, artist_name):
        albums = set()

        with self.env.begin() as txn:
            cursor = txn.cursor(self.db_songs)
            for _, data in cursor:
                song = msgpack.unpackb(data, raw=False)

                if song.get("artist") == artist_name:
                    albums.add(song.get("album", "Unknown Album"))

        return sorted(albums)


    def get_tracks_by_artist_album(self, artist, album):
        results = []

        with self.env.begin() as txn:
            cursor = txn.cursor(self.db_songs)
            for _, data in cursor:
                song = msgpack.unpackb(data, raw=False)

                if song.get("artist") == artist and song.get("album") == album:
                    results.append(song)

        return sorted(results, key=lambda x: x.get("song_name", ""))

    def search_songs_by_name(self, partial_name):
        """
        Case-insensitive partial match on song_name.
        Returns list of song metadata dicts.
        """
        partial = partial_name.lower()
        results = []

        with self.env.begin() as txn:
            cursor = txn.cursor(self.db_songs)
            for _, data in cursor:
                song = msgpack.unpackb(data, raw=False)
                name = song.get("song_name", "").lower()
                if partial in name:
                    results.append(song)

        return results

    def get_song_hash_diagnostics(self, song_id, bins=50, window_size=500):
        """
        Deep fingerprint diagnostics for a song.

        window_size = frame window for density analysis
        bins = histogram resolution
        """

        hashes = list(self.get_hashes_for_song(song_id))
        if not hashes:
            return None

        offsets = np.array(sorted(set(o for _, o in hashes)), dtype=np.int64)
        offsets.sort()

        total_hashes = len(offsets)
        min_offset = int(offsets.min())
        max_offset = int(offsets.max())
        duration_frames = max_offset - min_offset

        # Gap analysis between hashes
        diffs = np.diff(offsets)
        avg_gap = float(np.mean(diffs)) if len(diffs) else 0
        max_gap = int(np.max(diffs)) if len(diffs) else 0
        std_gap = float(np.std(diffs)) if len(diffs) else 0

        large_gap_threshold = avg_gap * 5 if avg_gap > 0 else 0
        large_gaps = diffs[diffs > large_gap_threshold] if len(diffs) else []
        num_large_gaps = int(len(large_gaps))

        # Offset histogram for visualizing distribution of hashes across the song
        histogram, bin_edges = np.histogram(offsets, bins=bins)

        # Normalize histogram for energy approximation
        hist_density = histogram / max(1, histogram.max())

        # Window density analysis (proxy for energy distribution)
        if duration_frames > 0:
            window_bins = max(1, duration_frames // window_size)
            density_hist, density_edges = np.histogram(offsets, bins=window_bins)
        else:
            density_hist = []
            density_edges = []

        weak_sections = []
        if len(density_hist):
            density_avg = np.mean(density_hist)
            for i, count in enumerate(density_hist):
                if count < density_avg * 0.25:  # 75% below average = weak
                    weak_sections.append({
                        "start_frame": int(density_edges[i]),
                        "end_frame": int(density_edges[i + 1]),
                        "hash_count": int(count)
                    })

        # Dropout severity score combines gap analysis and density:
        dropout_score = (
            (num_large_gaps * 2) +
            (max_gap / max(1, avg_gap)) if avg_gap else 0
        )

        return {
            "song_id": song_id,
            "total_hashes": total_hashes,
            "duration_frames": duration_frames,
            "min_offset": min_offset,
            "max_offset": max_offset,

            # Gap metrics
            "avg_gap_between_hashes": avg_gap,
            "max_gap_between_hashes": max_gap,
            "std_gap": std_gap,
            "num_large_gaps": num_large_gaps,
            "large_gap_threshold": large_gap_threshold,

            # Histogram
            "offset_histogram": histogram.tolist(),
            "offset_bin_edges": bin_edges.tolist(),
            "normalized_histogram_density": hist_density.tolist(),

            # Window density (energy proxy)
            "window_density": density_hist.tolist() if len(density_hist) else [],
            "window_edges": density_edges.tolist() if len(density_edges) else [],
            "weak_fingerprint_sections": weak_sections,

            # Derived indicators
            "hash_density_per_frame": total_hashes / max(1, duration_frames),
            "dropout_severity_score": float(dropout_score),

            # Small raw sample
            "offset_sample": offsets[:50].tolist()
        }

    # Fingerprints

    def insert(self, hash, sid, offset):
        self.insert_hashes(sid, [(hash, offset)])

    def insert_hashes(self, sid, hashes):
        """
        hashes: iterable of (hash_int, offset)
        Writes to fingerprints DB and also song_hashes DB for diagnostics/UI
        """
        hashes_list = list(hashes)
        if not hashes_list:
            log.warning("DB: insert_hashes called with empty hash list for sid=%s", sid)
            return

        added = 0

        with self.env.begin(write=True) as txn:
            # Insert into fingerprints DB (existing code)
            num_fp = self._get_stat_txn(txn, b"num_fingerprints")
            song_key = struct.pack("<I", sid)
            song_data = txn.get(song_key, db=self.db_songs)
            song_entry = msgpack.unpackb(song_data, raw=False) if song_data else {}

            for h_int, offset in hashes_list:
                key = struct.pack("<Q", int(h_int) & 0xFFFFFFFFFFFFFFFF)
                offset_int = int(offset)
                if offset_int < 0:
                    offset_int += (1 << 32)

                entry_new = struct.pack(self._ENTRY_NEW_STRUCT, int(sid), offset_int & 0xFFFFFFFF)

                existing = txn.get(key, db=self.db_fingerprints)
                if existing:
                    new_blob = existing + entry_new
                    txn.put(key, new_blob, db=self.db_fingerprints)
                    self._cache_set(key, new_blob)
                else:
                    txn.put(key, entry_new, db=self.db_fingerprints)
                    self._cache_set(key, entry_new)

                num_fp += 1
                added += 1

            # Update per-song count
            song_entry["fingerprint_count"] = song_entry.get("fingerprint_count", 0) + added
            txn.put(song_key, msgpack.packb(song_entry, use_bin_type=True), db=self.db_songs)
            self._set_stat_txn(txn, b"num_fingerprints", num_fp)

            # Insert/update hashes for diagnostics
            existing_hashes_data = txn.get(song_key, db=self.db_song_hashes)

            if existing_hashes_data:
                existing_hashes = msgpack.unpackb(existing_hashes_data, raw=False)
            else:
                existing_hashes = []

            assert isinstance(existing_hashes, list), f"Expected list, got {type(existing_hashes)}"

            existing_hashes.extend(h for h, _ in hashes_list)

            txn.put(song_key, msgpack.packb(existing_hashes, use_bin_type=True), db=self.db_song_hashes)

        log.info("DB: inserted %d hashes for sid=%d", added, sid)

    def _populate_song_hashes(self):
        """
        Populate db_song_hashes from existing db_fingerprints.
        Only needed once when adding this DB to an existing LMDB.
        """
        log.info("Populating song_hashes DB from existing fingerprints...")
        with self.env.begin(write=True) as txn:
            cursor = txn.cursor(self.db_fingerprints)
            song_map = defaultdict(list)

            for key, blob in cursor:
                for sid, offset in self._iter_entries(blob):
                    song_map[sid].append(struct.unpack("<Q", key)[0])

            # Write each song_id -> list of hashes as msgpack
            for sid, hashes in song_map.items():
                txn.put(
                    struct.pack("<I", sid),
                    msgpack.packb(hashes, use_bin_type=True),
                    db=self.db_song_hashes
                )
        log.info(f"Populated song_hashes for {len(song_map)} songs.")

    def _normalize_key(self, h):
        """
        Normalize input hash representation into 8-byte key used in LMDB:
         - accept 8-byte bytes (return as-is)
         - accept hex string (convert)
         - accept integer (pack into <Q)
        """
        if isinstance(h, bytes) and len(h) == 8:
            return h
        if isinstance(h, str):
            # hex string (no 0x)
            return bytes.fromhex(h)
        # assume integer-like
        return struct.pack("<Q", int(int(h) & 0xFFFFFFFFFFFFFFFF))

    def query(self, hash):
        if hash is None:
            with self.env.begin() as txn:
                cur = txn.cursor(self.db_fingerprints)
                for k, v in cur:
                    for sid, offset in self._iter_entries(v):
                        yield sid, offset
        else:
            with self.env.begin() as txn:
                if isinstance(hash, str):
                    key = bytes.fromhex(hash)
                elif isinstance(hash, bytes) and len(hash) == 8:
                    key = hash
                else:
                    key = struct.pack("<Q", int(int(hash) & 0xFFFFFFFFFFFFFFFF))

                # Check cache first
                v = self._cache_get(key)
                if v is None:
                    v = txn.get(key, db=self.db_fingerprints)
                    if v is not None:
                        self._cache_set(key, v)

                if not v:
                    return
                for sid, offset in self._iter_entries(v):
                    yield sid, offset

    def get_iterable_kv_pairs(self):
        return self.query(None)

    # Matching logic

    def return_matches(self, hashes):
        """
        hashes: iterable of (hash, offset) where hash may be hex string, 8-byte bytes or int
        Yields (sid, offset_diff, count) aggregated per (sid, offset_diff)
        """
        log.info("DB: matching %d query hashes", len(list(hashes)))

        mapper = {}
        for h, o in hashes:
            mapper[self._normalize_key(h)] = int(o)

        results = defaultdict(list)

        with self.env.begin() as txn:
            for h, q_offset in mapper.items():
                v = txn.get(h, db=self.db_fingerprints)
                if not v:
                    continue
                for sid, db_offset in self._iter_entries(v):
                    offset_diff = db_offset - q_offset
                    results[(sid, offset_diff)].append(1)

        for (sid, offset_diff), matches in results.items():
            log.debug("DB: match sid=%d offset_diff=%d count=%d", sid, offset_diff, len(matches))
            yield sid, offset_diff, len(matches)

    def return_matches_for_song(self, song_id, hashes):
        """
        Targeted matches for a specific song.

        song_id: int
        hashes: iterable of (hash, offset) where hash may be hex string, 8-byte bytes or int

        Yields (sid, q_offset, db_offset) for matches that belong to the target song.
        """
        target = int(song_id)
        mapper = {}
        for h, o in hashes:
            mapper[self._normalize_key(h)] = int(o)

        with self.env.begin() as txn:
            for h, q_offset in mapper.items():
                v = txn.get(h, db=self.db_fingerprints)
                if not v:
                    continue
                for sid, db_offset in self._iter_entries(v):
                    if int(sid) == target:
                        yield int(sid), int(q_offset), int(db_offset)

    def return_matches_for_fingerprints(self, fingerprints):
        """
        fingerprints: iterable of (key_bytes, query_offset)
        Yields (sid, q_offset, db_offset)
        """
        # deduplicate hashes (keep first offset)
        qmap = {}
        for k, o in fingerprints:
            # ensure bytes key
            if isinstance(k, bytes) and len(k) == 8:
                key = k
            else:
                key = struct.pack("<Q", int(int(k) & 0xFFFFFFFFFFFFFFFF))
            qmap.setdefault(key, int(o))

        keys = sorted(qmap.keys())

        with self.env.begin() as txn:
            cursor = txn.cursor(self.db_fingerprints)

            for key in keys:
                # try cache first
                v = self._cache_get(key)
                if v is None:
                    if not cursor.set_key(key):
                        continue
                    v = cursor.value()
                    if v:
                        self._cache_set(key, v)
                q_offset = qmap[key]

                for sid, db_offset in self._iter_entries(v):
                    yield sid, q_offset, db_offset

    def get_hashes_for_song(self, song_id):
        """
        Returns (hash_int, 0) for all hashes belonging to the given song_id
        Offset is returned as 0 since this DB only stores hashes for diagnostics/UI
        """
        key = struct.pack("<I", song_id)
        with self.env.begin() as txn:
            data = txn.get(key, db=self.db_song_hashes)
            if not data:
                return
            hashes = msgpack.unpackb(data, raw=False)

            assert isinstance(hashes, list), f"Expected list, got {type(hashes)}"

            for h in hashes:
                yield int(h), 0

    def get_hash_count_for_song(self, song_id):
        """
        Returns the number of hashes stored for diagnostics/UI.
        Stored as a list in db_song_hashes.
        """
        key = struct.pack("<I", song_id)
        with self.env.begin() as txn:
            data = txn.get(key, db=self.db_song_hashes)
            if not data:
                return 0

            hashes = msgpack.unpackb(data, raw=False)

            assert isinstance(hashes, list), f"Expected list, got {type(hashes)}"

            return len(hashes)

    def get_total_entries_size(self):
        total_pages = 0

        with self.env.begin() as txn:
            for db in [self.db_fingerprints, self.db_songs,
                       self.db_song_sha1, self.db_stats]:
                stat = txn.stat(db=db)
                total_pages += stat["leaf_pages"] + stat["branch_pages"] + stat["overflow_pages"]

        page_size = self.env.stat()["psize"]
        return total_pages * page_size
