"""OpenCV viewer entry point."""
import argparse
from pathlib import Path

from wordsearch.backend import use_backend
from wordsearch.ar.live import run_ar_wordsearch


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m ar_wordsearch",
        description="Solve a word search and display the projected paths.",
        epilog="Keys: q/Esc quit, p pause, r reset, d debug, s snapshot, m mirror view, u correct input, b raw camera in debug, n next path (--free).")
    parser.add_argument("--backend", choices=("opencv", "manual"), default="opencv",
                        help="use OpenCV (default) or the slower NumPy implementations")
    parser.add_argument("--source", default="0", help="camera index, video, image or folder")
    parser.add_argument("--words", default="words.txt", help="English words, one per line")
    parser.add_argument("--free", action="store_true", help="words may turn (B2 bonus)")
    parser.add_argument("--debug", action="store_true", help="show timings and tracking diagnostics")
    parser.add_argument("--correct", action="store_true", help="flip mirrored input before recognition")
    parser.add_argument("--mirror", action="store_true", help="mirror the displayed scene after recognition")
    parser.add_argument("--no-display", action="store_true", help="process without opening a window")
    parser.add_argument("--max-frames", type=int, help="stop after this many frames")
    args = parser.parse_args(argv)
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    source = int(args.source) if args.source.isdecimal() else args.source
    path = Path(args.words)
    if args.words == "words.txt" and not path.exists():
        path = Path("data/words/example.txt")
    try:
        with use_backend(args.backend):
            tracker, logs = run_ar_wordsearch(
                source, path, mirror=args.mirror, correct=args.correct, debug=args.debug,
                display=not args.no_display, max_frames=args.max_frames, free=args.free,
            )
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    if not logs:
        parser.error("No readable frames")
    if args.no_display:
        print(tracker.state.value, tracker.reason)
        for word, result in (tracker.results or {}).items():
            print(word, result["status"])
