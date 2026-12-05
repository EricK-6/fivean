// A real open-palm pose (MediaPipe landmarks from a public dataset photo),
// fitted to a 100-unit box. Drawn as the HandLab illustration.
export const OPEN_HAND = [
  [39.4, 98.07], [58.62, 88.54], [76.06, 71.35], [89.51, 57.58], [100.0, 46.65],
  [57.16, 47.98], [61.49, 27.65], [63.12, 14.65], [64.2, 3.4],
  [43.85, 46.44], [41.83, 24.43], [40.98, 10.99], [39.93, 0.0],
  [31.7, 50.55], [27.87, 30.63], [26.35, 18.1], [24.61, 7.25],
  [21.33, 58.76], [11.68, 46.61], [5.15, 37.65], [0.0, 29.06],
];

// Drawing order: palm first, then each finger from the knuckle out, like a pen would.
const STROKES = [
  [0, 1], [0, 5], [5, 9], [9, 13], [13, 17], [0, 17],
  [1, 2], [2, 3], [3, 4],
  [5, 6], [6, 7], [7, 8],
  [9, 10], [10, 11], [11, 12],
  [13, 14], [14, 15], [15, 16],
  [17, 18], [18, 19], [19, 20],
];

/** SVG markup for the hand. With animate, each bone draws in turn (CSS does the timing). */
export function handSVG({ animate = false, step = 0.09, joints = true } = {}) {
  const P = OPEN_HAND;
  const bones = STROKES.map(([a, b], i) =>
    `<path d="M${P[a][0]} ${P[a][1]}L${P[b][0]} ${P[b][1]}" pathLength="1"${animate ? ` style="--d:${(i * step).toFixed(2)}s"` : ""}/>`).join("");
  const last = {};
  STROKES.forEach(([, b], i) => { last[b] = i; });
  const dots = joints ? P.map(([x, y], j) =>
    `<circle cx="${x}" cy="${y}" r="${[4, 8, 12, 16, 20].includes(j) ? 2.2 : 1.5}"${animate ? ` style="--d:${(((last[j] ?? 0) + 1) * step + 0.15).toFixed(2)}s"` : ""}/>`).join("") : "";
  return `<g class="bones">${bones}</g><g class="joints">${dots}</g>`;
}

export const HAND_DRAW_SECONDS = STROKES.length * 0.09 + 0.5;
