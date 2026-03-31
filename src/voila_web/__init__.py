import logging
try:
    from flask import Flask
except ImportError as e:
    raise ImportError(
        "Web UI requires Flask. Install with: pip install voila-audio[web]"
    ) from e
from .routes import register_routes

# Create a module-level logger
log = logging.getLogger("voila.web")
if not log.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    handler.setFormatter(formatter)
    log.addHandler(handler)
    log.setLevel(logging.DEBUG)

def create_app():
    """
    Flask app factory for the Voila web UI.
    """
    app = Flask(__name__, template_folder="templates", static_folder="static")
    register_routes(app)
    return app

def run(host="0.0.0.0", port=8080, debug=True):
    """
    Convenience function to run the Flask server.
    """
    app = create_app()
    log.info(f"Starting Voila web UI on {host}:{port}")
    try:
        app.run(host=host, port=port, debug=debug)
    except KeyboardInterrupt:
        print("Shutting down Flask server...")