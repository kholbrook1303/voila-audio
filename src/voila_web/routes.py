import base64
import json
import zlib
import logging
import os
import threading

from flask import Blueprint, render_template, redirect, url_for, request, jsonify
from voila import Voila
from .utils import json_safe, save_temp_file

log = logging.getLogger(__name__)
web_bp = Blueprint("web", __name__)

config = {
    "database": {"type": "lmdb", "path": "voila_lmdb", "map_size": 20 * 1024**3},
    "fingerprint_limit": None
}

write_lock = threading.Lock()

def register_routes(app):
    """Register all web routes to Flask app"""
    app.register_blueprint(web_bp)

@web_bp.route("/")
def ui_home():
    return redirect(url_for("web.ui_artists", letter="A"))

@web_bp.route("/ui/artists/<letter>")
def ui_artists(letter):
    voila = Voila(config)
    artists = voila.db.get_artists_by_letter(letter)
    return render_template("artists.html", artists=artists, letter=letter.upper())

@web_bp.route("/ui/artist/<artist_name>")
def ui_artist_detail(artist_name):
    voila = Voila(config)
    albums = voila.db.get_albums_by_artist(artist_name)

    structured = []

    for album in albums:
        tracks = voila.db.get_tracks_by_artist_album(artist_name, album)

        enriched_tracks = []
        for t in tracks:
            song_id = t["song_id"]

            enriched_tracks.append({
                "meta": {
                    "song_name": t.get("song_name"),
                    "song_id": song_id,
                    "fingerprint_count": t.get("fingerprint_count")
                }
            })

        structured.append({
            "album": album,
            "tracks": enriched_tracks,
            "artwork": tracks[0].get("artwork_base64") if tracks else None
        })

    return render_template(
        "artist_detail.html",
        artist=artist_name,
        albums=structured
    )

@web_bp.route("/get_song", methods=["GET"])
def get_song():
    voila = Voila(config)
    song_id = request.args.get("song_id", type=int)

    song = voila.db.get_song_by_id(song_id)
    if not song:
        return jsonify({"status": "error", "message": "Song not found"}), 404

    return jsonify(song)

@web_bp.route("/songs", methods=["GET"])
def list_songs():
    voila = Voila(config)
    songs = list(voila.db.get_songs())

    unique_songs = len(songs)
    unique_artists = len({s.get("artist") for s in songs if s.get("artist")})
    unique_albums = len({s.get("album") for s in songs if s.get("album")})
    total_hashes = sum(s.get("fingerprint_count", 0) for s in songs)

    used_bytes = 0
    env = voila.db.env
    with env.begin() as txn:
        cursor = txn.cursor()
        for key, value in cursor:
            used_bytes += len(key) + len(value)

    stats = {
        "unique_songs": unique_songs,
        "unique_artists": unique_artists,
        "unique_albums": unique_albums,
        "total_hashes": total_hashes,
        "db_used_bytes": used_bytes,
    }

    return jsonify({
        "songs": songs,
        "stats": stats
    })

@web_bp.route("/upload_song", methods=["POST"])
def upload_song():
    file = request.files.get("file")
    if not file:
        return jsonify({"status": "error", "message": "No file uploaded"}), 400

    tmp_path = save_temp_file(file)
    
    voila = Voila(config)
    try:
        with write_lock:
            song_id = voila.fingerprint_file(tmp_path)

        return jsonify({"status": "success", "song_id": song_id})

    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass

@web_bp.route("/db_size", methods=["GET"])
def get_db_size():
    voila = Voila(config)
    try:
        used_bytes = voila.db.get_total_entries_size()

        return jsonify({
            "status": "success",
            "db_used_bytes": used_bytes,
            "db_used_mb": round(used_bytes / (1024 * 1024), 2),
            "db_used_gb": round(used_bytes / (1024 * 1024 * 1024), 3),
        })

    except Exception:
        log.exception("Failed to get DB size")
        return jsonify({
            "status": "error",
            "message": "Failed to compute DB size"
        }), 500

@web_bp.route("/recognize", methods=["POST"])
def recognize_audio():
    file = request.files.get("file")
    if not file:
        return jsonify({"status": "error", "message": "No file uploaded"}), 400

    tmp_path = save_temp_file(file)

    profile = request.args.get("profile", "microphone")
    log.info(f"Recognize request: file={file.filename}, profile={profile}")
    
    voila = Voila(config)
    try:
        log.info(f"Starting Voila recognition using {request.args.get("profile")}")
        result = voila.recognize(tmp_path, profile=profile)

        if not result:
            log.warning("Voila returned None (no match)")
            return jsonify({"status": "no_match"})

        safe_result = json_safe(result)

        log.info(
            "Recognition result: "
            f"song_id={safe_result.get('song_id')} "
            f"confidence={safe_result.get('confidence')} "
            f"fingerprints={safe_result.get('fingerprint_count')} "
            f"offset={safe_result.get('offset_seconds')} "
            f"last_offset={safe_result.get('last_offset_seconds')}"
        )

        return jsonify({"status": "match", "song": safe_result})

    except Exception:
        log.exception("Recognition failed with exception")
        return jsonify({"status": "error"})

    finally:
        try:
            os.remove(tmp_path)
            log.debug(f"Temp file removed: {tmp_path}")
        except Exception:
            log.warning(f"Failed to delete temp file: {tmp_path}")

@web_bp.route("/recognize_fingerprints", methods=["POST"])
def recognize_fingerprints():
    """
    Accept fingerprints from client (compressed & base64) and return recognition result.
    Expected JSON:
        {
            "hashes": "<base64 zlib-compressed JSON list of [hash, offset] pairs>"
        }
    """
    data = request.json
    if not data or "hashes" not in data:
        return jsonify({"status": "error", "message": "No fingerprints provided"}), 400

    try:
        compressed = base64.b64decode(data["hashes"])
        raw_list = zlib.decompress(compressed)
        query_fingerprints = json.loads(raw_list)
    except Exception as e:
        log.exception("Failed to decode fingerprints")
        return jsonify({"status": "error", "message": "Invalid fingerprint format"}), 400

    profile = request.args.get("profile", "microphone")
    log.info(f"Recognize request: hashes={len(query_fingerprints)}, profile={profile}")

    try:
        voila = Voila(config)
        result = voila.recognize_from_hashes(query_fingerprints, profile=profile)
        if not result:
            return jsonify({"status": "no_match"})
        safe_result = json_safe(result)
        return jsonify({"status": "match", "song": safe_result})
    except Exception:
        log.exception("Fingerprint recognition failed")
        return jsonify({"status": "error"})

@web_bp.route("/diagnose_song", methods=["GET"])
def diagnose_song():
    voila = Voila(config)
    name = request.args.get("name", "")

    matches = voila.db.search_songs_by_name(name)

    if not matches:
        return jsonify({"status": "not_found"})

    results = []

    for song in matches:
        sid = song["song_id"]
        diag = voila.db.get_song_hash_diagnostics(sid)

        results.append({
            "song_id": sid,
            "song_name": song["song_name"],
            "artist": song.get("artist"),
            "fingerprint_count": song.get("fingerprint_count"),
            "diagnostics": diag
        })

    return jsonify({"status": "ok", "results": results})