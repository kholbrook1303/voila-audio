import os
import fnmatch
import numpy as np
from pydub import AudioSegment
from pydub.utils import audioop
from . import wavio
from hashlib import sha1
import logging

log = logging.getLogger(__name__)

def unique_hash(filepath, blocksize=2**20):
    """ Small function to generate a hash to uniquely generate
    a file. Inspired by MD5 version here:
    http://stackoverflow.com/a/1131255/712997

    Works with large files. 
    """
    s = sha1()
    with open(filepath , "rb") as f:
        while True:
            buf = f.read(blocksize)
            if not buf:
                break
            s.update(buf)
    return s.hexdigest().upper()


def find_files(path, extensions):
    # Allow both with ".mp3" and without "mp3" to be used for extensions
    extensions = [e.replace(".", "") for e in extensions]

    for dirpath, dirnames, files in os.walk(path):
        for extension in extensions:
            for f in fnmatch.filter(files, "*.%s" % extension):
                p = os.path.join(dirpath, f)
                yield (p, extension)

def read(filename, limit=None):
    """
    Reads audio files, ensuring 24-bit files are converted to 16-bit PCM.
    """
    try:
        audiofile = AudioSegment.from_file(filename)
        
        # Explicitly convert to 16-bit (sample_width=2) if it's not already
        if audiofile.sample_width != 2:
            log.info(f"Converting {filename} from {audiofile.sample_width*8}-bit to 16-bit")
            audiofile = audiofile.set_sample_width(2)

        if limit:
            audiofile = audiofile[:limit * 1000]

        data = np.frombuffer(audiofile._data, dtype=np.int16)
        fs = audiofile.frame_rate
        
        channels = []
        for chn in range(audiofile.channels):
            channels.append(data[chn::audiofile.channels])

    except (audioop.error, Exception) as e:
        log.warning(f"PyDub failed, falling back to wavio for {filename}: {e}")
        fs, _, data_raw = wavio.read(filename) 

        if limit:
            limit_samples = int(limit * fs)
            data_raw = data_raw[:limit_samples]

        # Transpose to [channels, samples] and convert to int16
        audiofile_np = data_raw.T
        data = audiofile_np.astype(np.int16)

        channels = [chn for chn in data]
    
    # Logging and normalization to float32
    log.info(f"Decoder: loaded {filename}, dtype={data.dtype}, min={data.min()}, max={data.max()}, shape={data.shape}")
    
    # Flatten for global min/max check or process per channel if needed
    if data.dtype == np.int16:
        data_float = data.astype(np.float32) / 32768.0
        log.info(f"Decoder: converted to float32, min={data_float.min()}, max={data_float.max()}")

    return channels, fs, unique_hash(filename)

def path_to_songname(path):
    """
    Extracts song name from a filepath. Used to identify which songs
    have already been fingerprinted on disk.
    """
    return os.path.splitext(os.path.basename(path))[0]
