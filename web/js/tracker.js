// MediaPipe hand tracking -> Hand objects in *display* (mirrored, selfie) coordinates,
// so the features match the Python app, which mirrors frames before tracking.
import { FilesetResolver, HandLandmarker } from "../vendor/vision_bundle.mjs";
import { buildHand } from "./features.js";

export { buildHand };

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
    const hands = res.landmarks.map((pts, i) => buildHand(pts, res.handedness[i][0].categoryName, W, H));
    hands.sort((a, b) => b.size - a.size); // closest hand first
    return hands;
  }
}
