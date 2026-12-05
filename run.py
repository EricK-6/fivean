"""HandLab: live deep learning + computer vision demos with your hands.

    python run.py                  # webcam 0, sign language mode
    python run.py --fullscreen     # for presenting
    python run.py --camera 1       # another camera (e.g. iPhone Continuity Camera)
    python run.py --video clip.mov # no camera? replay a recording
    python run.py --mode 3         # start in Air Draw
"""
import argparse
import os
import sys

os.environ.setdefault("GLOG_minloglevel", "2")       # quiet MediaPipe C++ logs
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description="HandLab live demo")
    ap.add_argument("--camera", type=int, default=None,
                    help="camera index (default: the Mac's built-in camera)")
    ap.add_argument("--list-cameras", action="store_true", help="show available cameras and exit")
    ap.add_argument("--video", type=str, default=None, help="use a video file instead of a camera")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--mode", type=int, default=1, choices=[1, 2, 3, 4],
                    help="1 sign language, 2 teach it live, 3 air draw, 4 rock paper scissors")
    args = ap.parse_args()

    from handlab.app import App, list_cameras, pick_camera
    from handlab.config import HAND_MODEL
    if args.list_cameras:
        for i, (name, kind) in enumerate(list_cameras()):
            print(f"  --camera {i}   {name}   ({kind.replace('AVCaptureDeviceType', '')})")
        return
    if not os.path.exists(HAND_MODEL):
        sys.exit(f"Missing {HAND_MODEL}. Run ./setup.sh first.")
    source = args.video
    if source is None:
        if args.camera is None:
            idx, name = pick_camera()
        else:
            cams = list_cameras()
            idx, name = args.camera, cams[args.camera][0] if args.camera < len(cams) else "?"
        print(f"Using camera {idx}: {name}   (see all: ./run.sh --list-cameras)")
        source = idx
    App(source=source, fullscreen=args.fullscreen, start_mode=args.mode - 1).run()


if __name__ == "__main__":
    main()
