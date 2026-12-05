// An open palm, drawn by hand as 21 points in MediaPipe's landmark order,
// in a 100-unit box. The fivean illustration, and the base hand for NZSL vowels.
export const OPEN_HAND = [
  [42, 98], [58, 90], [73, 77], [85, 64], [95, 53],
  [58, 49], [63, 30], [65, 17], [66, 6],
  [45, 46], [44, 25], [43.5, 12], [43, 1],
  [32, 49.5], [28.5, 30], [26.5, 18], [25, 8],
  [21.5, 57], [13, 45], [8, 36.5], [4, 28],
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
