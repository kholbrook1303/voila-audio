import base64
import io
import numpy as np
import logging
import os

from PIL import Image
from mutagen import File as AudioFile
from mutagen.id3 import ID3
from mutagen.flac import Picture

from .decoder import path_to_songname, read, unique_hash
from .fingerprint import CleanFingerprintStrategy
from .recognize import get_recognizer
from .database import Database

log = logging.getLogger(__name__)

MIN_MATCHES = 10

class Voila(object):
    def __init__(self, config):
        super(Voila, self).__init__()

        self.config = config

        self.db = Database()
        self.db.setup()

        self.limit = self.config.get("fingerprint_limit", None)
        if self.limit == -1:
            self.limit = None

        self.get_fingerprinted_songs()

        log.info("Voila initialized. fingerprint_limit=%s", self.limit)

    # Song indexing

    def get_fingerprinted_songs(self):
        self.songs = list(self.db.get_songs())
        self.songhashes_set = set()

        for song in self.songs:
            file_sha1 = song.get("file_sha1")
            if file_sha1:
                self.songhashes_set.add(file_sha1)

        log.info("Loaded %d fingerprinted songs", len(self.songhashes_set))

    # Metadata Extraction
    def extract_metadata(self, audio_path):
        """Extract track, artist, album, artwork (base64)"""
        easy = AudioFile(audio_path, easy=True)
        raw = AudioFile(audio_path)

        # Text metadata
        track = easy.get("title", [os.path.basename(audio_path)])[0] if easy else os.path.basename(audio_path)
        artist = easy.get("albumartist", ["Unknown Artist"])[0] if easy else "Unknown Artist"
        album = easy.get("album", ["Unknown Album"])[0] if easy else "Unknown Album"

        # Artwork
        artwork_b64 = None
        if raw:
            # MP3 (ID3)
            if isinstance(raw.tags, ID3):
                pics = raw.tags.getall("APIC")
                if pics:
                    artwork_b64 = self.image_bytes_to_base64(pics[0].data)
            # FLAC/other
            elif hasattr(raw, "pictures") and raw.pictures:
                artwork_b64 = self.image_bytes_to_base64(raw.pictures[0].data)
            elif "metadata_block_picture" in getattr(raw, "tags", {}):
                b64_data = raw.tags["metadata_block_picture"][0]
                try:
                    artwork_b64 = self.image_bytes_to_base64(Picture(base64.b64decode(b64_data)).data)
                except Exception:
                    pass
            elif "covr" in getattr(raw, "tags", {}):
                artwork_b64 = self.image_bytes_to_base64(raw.tags["covr"][0])

        return track, artist, album, artwork_b64

    def image_bytes_to_base64(self, image_bytes, max_size=(600, 600)):
        """Normalize artwork and return base64 PNG"""
        with Image.open(io.BytesIO(image_bytes)) as img:
            img = img.convert("RGB")
            img.thumbnail(max_size)
            buf = io.BytesIO()
            img.save(buf, format="PNG", optimize=True)
            return base64.b64encode(buf.getvalue()).decode("utf-8")


    # Fingerprinting
    
    # def fingerprint_directory(self, path, extensions, nprocesses=None):
    #     try:
    #         nprocesses = nprocesses or multiprocessing.cpu_count()
    #     except NotImplementedError:
    #         nprocesses = 1
    #     else:
    #         nprocesses = 1 if nprocesses <= 0 else nprocesses

    #     pool = multiprocessing.Pool(nprocesses)

    #     filenames_to_fingerprint = []

    #     for filename, _ in find_files(path, extensions):
    #         if unique_hash(filename) in self.songhashes_set:
    #             log.debug("%s already fingerprinted, skipping", filename)
    #             continue

    #         filenames_to_fingerprint.append(filename)

    #     worker_input = list(
    #         zip(filenames_to_fingerprint,
    #             [self.limit] * len(filenames_to_fingerprint))
    #     )

    #     iterator = pool.imap_unordered(_fingerprint_worker, worker_input)

    #     while True:
    #         try:
    #             song_name, hashes, file_hash = next(iterator)
    #         except multiprocessing.TimeoutError:
    #             continue
    #         except StopIteration:
    #             break
    #         except Exception:
    #             log.exception("Failed fingerprinting worker task")
    #         else:
    #             sid = self.db.insert_song(song_name, file_hash)

    #             log.info(
    #                 "Directory indexing: %s sid=%d hashes=%d",
    #                 song_name,
    #                 sid,
    #                 len(hashes),
    #             )

    #             # NEW FORMAT: (hash_int, offset)
    #             for h, offset in list(hashes)[:10]:
    #                 log.debug(
    #                     "DB preview: hash=%016x offset=%d sid=%d",
    #                     int(h),
    #                     int(offset),
    #                     sid,
    #                 )

    #             self.db.insert_hashes(sid, hashes)
    #             self.db.set_song_fingerprinted(sid)
    #             self.get_fingerprinted_songs()

    #     pool.close()
    #     pool.join()

    def fingerprint_file(self, filepath: str):
        file_hash = unique_hash(filepath)

        # Dedupe check
        if file_hash in self.songhashes_set:
            log.debug("File already fingerprinted, skipping: %s", filepath)
            song = self.db.get_song_by_file_sha1(file_hash)
            
            return song.get("song_id")

        # Extract metadata
        track, artist, album, artwork_b64 = self.extract_metadata(filepath)
        song_name = track or path_to_songname(filepath)

        log.debug(f"Metadata extracted for {filepath}: track='{track}', artist='{artist}', album='{album}'")

        # Insert song
        song_id = self.db.insert_song(
            track=song_name,
            file_hash=file_hash,
            artist=artist,
            album=album,
            artwork=artwork_b64
        )

        log.info("Inserted song: %s (sid=%d)", song_name, song_id)

        # Read audio
        channels, fs, _ = read(filepath, self.limit)

        if len(channels) > 1:
            channels = [np.mean(np.stack(channels), axis=0)]
            log.debug("Converted stereo to mono")

        # Fingerprint
        hashes = CleanFingerprintStrategy().fingerprint(channels, fs=fs)

        log.info(
            "Fingerprinting: sid=%d hashes=%d duration_limit=%s",
            song_id,
            len(hashes),
            self.limit,
        )

        # Insert hashes and mark complete
        self.db.insert_hashes(song_id, hashes)
        self.db.set_song_fingerprinted(song_id)

        # 8. Refresh cache
        self.get_fingerprinted_songs()

        log.info("Fingerprint complete for sid=%d", song_id)

        return song_id

    # Recognition

    def recognize(self, filepath, profile="clean", mode="normal", **kwargs):
        log.info(f"Starting recognition request (profile={profile})")

        recognizer = get_recognizer(self, profile)

        if mode == "test":
            return recognizer.recognize_for_song(filepath, **kwargs)

        return recognizer.recognize(filepath)

    def recognize_from_hashes(self, query_fingerprints, profile="clean"):
        log.info(f"Recognition from hashes (profile={profile})")

        recognizer = get_recognizer(self, profile)

        return recognizer.recognize_from_hashes(query_fingerprints)
