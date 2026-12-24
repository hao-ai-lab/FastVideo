/** The dot effect shared by the hero, the covers and the tiles: a palette and a 4×4 Bayer grid. */
export const palette = ["#8a2b00", "#ff5c0a", "#ff8412", "#ffae1c", "#ffe03d", "#fffbe3"].map((hex) =>
  [1, 3, 5].map((at) => parseInt(hex.slice(at, at + 2), 16)),
);

const bayer = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5].map((value) => (value + 0.5) / 16);

/** How bright a cell must be, from 0 to 1, for its dot to show. */
export const threshold = (x: number, y: number) => bayer[(y % 4) * 4 + (x % 4)];

/** The palette entry for a cell, with `light` from 0 to 1. */
export const shade = (light: number, x: number, y: number) =>
  Math.max(0, Math.min(palette.length - 1, Math.floor(light * (palette.length - 1) + threshold(x, y))));
