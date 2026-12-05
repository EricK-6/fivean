// MediaPipe hand tracking -> Hand objects in *display* (mirrored, selfie) coordinates,
// so the features match the Python app, which mirrors frames before tracking.
import { FilesetResolver, HandLandmarker } from "../vendor/vision_bundle.mjs";
import { fingerStates, normalize, pinch } from "./features.js";

export const CONNECTIONS = HandLandmarker.HAND_CONNECTIONS.map((c) => [c.start, c.end]);

export class Tracker {
  static async create(base = ".") {
    const files = await FilesetResolver.forVisionTasks(`${base}/vendor/wasm`);
    let lastErr;
    for (const delegate of ["GPU", "CPU"]) {
      try {
        const lm = await HandLandmarker.createFromOptions(files, {
          baseOptions: { modelAssetPath: `${base}/models/hand_landmarker.task`, delegate },
          runningMode: "VIDEO", numHands: 2,
          minHandDetectionConfidence: 0.6, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5,
        });
        const t = new Tracker();
        t.lm = lm;
        t.device = delegate;
        return t;
      } catch (e) {
        lastErr = e;
      }
    }
    throw lastErr;
  }

  constructor() {
    this.lastTs = -1;
    this.latencyMs = 0;
  }

  detect(video) {
    const W = video.videoWidth, H = video.videoHeight;
    let ts = performance.now();
    if (ts <= this.lastTs) ts = this.lastTs + 1; // VIDEO mode needs increasing timestamps
    this.lastTs = ts;
    const t0 = performance.now();
    const res = this.lm.detectForVideo(video, ts);
    this.latencyMs = performance.now() - t0;
    const hands = [];
    res.landmarks.forEach((pts, i) => {
      // MediaPipe labels handedness for mirrored input; we pass the raw camera frame, so flip it.
      const raw = res.handedness[i][0].categoryName;
      const handedness = raw === "Left" ? "Right" : "Left";
      const px = pts.map((p) => [(1 - p.x) * W, p.y * H]);
      const lm = pts.map((p) => [(1 - p.x) * (W / H), p.y, p.z * (W / H)]);
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      for (const [x, y] of px) { x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
      hands.push({
        px, lm, handedness,
        feat: normalize(lm, handedness === "Left"),
        extended: fingerStates(lm),
        pinch: pinch(lm),
        bbox: [x0, y0, x1, y1],
        size: Math.max(x1 - x0, y1 - y0),
      });
    });
    hands.sort((a, b) => b.size - a.size); // closest hand first
    return hands;
  }
}
