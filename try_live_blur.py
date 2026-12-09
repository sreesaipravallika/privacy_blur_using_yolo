"""Try the live blur for a few seconds - no camera needed. Use this to check it works and looks right.

    python try_live_blur.py
    python try_live_blur.py --style blur --alpha 200 --seconds 15

While it runs, move a window or type in another app: the blur should follow in real time.
Text behind it should be completely unreadable. If you can still read it, raise --alpha (more tint).
"""
import argparse
import time

from privacy_guard.config import Config
from privacy_guard.live_overlay import LiveBlurOverlay, OverlayUnavailable


def main():
    p = argparse.ArgumentParser(description="Test the live blur overlay.")
    p.add_argument("--style", choices=["acrylic", "blur"], help="blur style (default from config)")
    p.add_argument("--alpha", type=int, help="tint darkness 1-255 (default from config)")
    p.add_argument("--seconds", type=float, default=10.0, help="how long to show it")
    args = p.parse_args()

    cfg = Config.load()
    if args.style:
        cfg.live_blur_style = args.style
    if args.alpha is not None:
        cfg.live_tint_alpha = args.alpha
    cfg.validate()

    if not LiveBlurOverlay.available():
        raise SystemExit("Live blur needs Windows and PyQt6.  Install with:  pip install PyQt6")

    overlay = LiveBlurOverlay(cfg)
    overlay.open()
    try:
        overlay.show()
    except OverlayUnavailable as e:
        overlay.close()
        raise SystemExit(f"Live blur is not supported on this machine: {e}\nThe app will use the snapshot blur instead.")

    print(f"Live blur ON for {args.seconds:.0f}s  (style={cfg.live_blur_style}, tint alpha={cfg.live_tint_alpha}).")
    print("Try typing or moving windows underneath. Ctrl+C to stop early.")
    end = time.time() + args.seconds
    try:
        while time.time() < end:
            overlay.pump()
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    overlay.close()
    print("Live blur OFF.")


if __name__ == "__main__":
    main()
