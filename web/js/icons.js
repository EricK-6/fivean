// Minimal stroke icons (24×24), drawn for HandLab.
const svg = (body, extra = "") =>
  `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"${extra}>${body}</svg>`;

export const icons = {
  voiceOn: svg(`<path d="M4 10v4h4l5 4V6L8 10H4z"/><path d="M16.5 9a4 4 0 0 1 0 6"/><path d="M19 6.5a7.5 7.5 0 0 1 0 11"/>`),
  voiceOff: svg(`<path d="M4 10v4h4l5 4V6L8 10H4z"/><path d="M17 10l4 4M21 10l-4 4"/>`),
  layers: svg(`<path d="M12 3l9 5-9 5-9-5 9-5z"/><path d="M3 13l9 5 9-5"/>`),
  help: svg(`<circle cx="12" cy="12" r="9"/><path d="M9.6 9.3a2.5 2.5 0 0 1 4.8.9c0 1.7-2.4 2.2-2.4 3.8"/><path d="M12 17.2h.01"/>`),
  expand: svg(`<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/>`),
  record: svg(`<circle cx="12" cy="12" r="7.5"/><circle cx="12" cy="12" r="3" fill="currentColor" stroke="none"/>`),
  close: svg(`<path d="M6.5 6.5l11 11M17.5 6.5l-11 11"/>`),
  speaking: svg(`<path d="M5 9.5v5"/><path d="M9.5 6v12"/><path d="M14 8.5v7"/><path d="M18.5 10.5v3"/>`),
};

// The HandLab mark: one looping stroke ending in a fingertip, like a line drawn in the air.
export const MARK = `<svg viewBox="0 0 26 26" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" aria-hidden="true">
  <path d="M3.5 21.5c3.6-.6 5.6-4.4 7.4-8.3 1.6-3.3 4.4-6 6.9-4.6 2.6 1.5.2 6.3-3 5.6-2.9-.6-1.3-6.2 3.2-8.4"/>
  <circle cx="20.6" cy="5" r="2.4" fill="currentColor" stroke="none"/></svg>`;
