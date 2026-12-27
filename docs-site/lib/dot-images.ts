/** Dot pictures drawn at build time, as PNG data URIs. */
import { crc32, deflateSync } from "node:zlib";
import { palette, shade, threshold } from "./dots";

type Color = readonly number[];

/** A PNG with one byte per pixel. `colors` are RGB or RGBA. */
function png(width: number, height: number, colors: readonly Color[], at: (x: number, y: number) => number) {
  const chunk = (type: string, data: Buffer) => {
    const body = Buffer.concat([Buffer.from(type), data]);
    const out = Buffer.alloc(body.length + 8);
    out.writeUInt32BE(data.length);
    body.copy(out, 4);
    out.writeUInt32BE(crc32(body), body.length + 4);
    return out;
  };
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width);
  header.writeUInt32BE(height, 4);
  header.set([8, 3], 8);
  const rows = Buffer.alloc((width + 1) * height);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) rows[y * (width + 1) + x + 1] = at(x, y);
  const file = Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk("IHDR", header),
    chunk("PLTE", Buffer.from(colors.flatMap((color) => color.slice(0, 3)))),
    chunk("tRNS", Buffer.from(colors.map((color) => color[3] ?? 255))),
    chunk("IDAT", deflateSync(rows, { level: 9 })),
    chunk("IEND", Buffer.alloc(0)),
  ]);
  return `data:image/png;base64,${file.toString("base64")}`;
}

/** Dots that thin out upwards. A mask, repeated sideways: 4 cells wide, `cells` tall, 6 pixels per cell. */
export const fade = (cells = 32) =>
  png(
    24,
    cells * 6,
    [
      [0, 0, 0, 0],
      [0, 0, 0],
    ],
    (px, py) => {
      const [x, y] = [Math.floor(px / 6), Math.floor(py / 6)];
      return ((y + 1) / cells) ** 1.6 > threshold(x, y) ? 1 : 0;
    },
  );

/** A cover for a post without one: light crossing the logo's slanted strokes. The same slug gives the same picture. */
export function cover(slug: string, width = 240, height = 135) {
  let seed = crc32(slug);
  const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 2 ** 32;
  };
  const start = random() * 0.6 - 0.1;
  const spread = 0.35 + random() * 0.9;
  const lamp = [0.1 + random() * 0.8, random() * 0.6];
  const colors = [[20, 8, 2], ...palette.slice(0, 5)];
  const waves = [2 + random() * 3, random() * 6, 3 + random() * 4, random() * 6];
  return png(width, height, colors, (x, y) => {
    const across = x / width - (0.32 * (height - y)) / width;
    // Strokes widen to the right, as in the logo, until they meet.
    const place = (across - start) / spread;
    const stroke = place < 0 ? 0 : (place * 9) ** 0.8 % 1 < 0.12 + place * 1.1 ? 1 : 0;
    const distance = Math.hypot((x / width - lamp[0]) * 1.4, y / height - lamp[1]);
    const ripple =
      Math.sin(across * waves[0] * 6 + waves[1] + Math.sin((y / height) * waves[2] + waves[3]) * 1.3) * 0.12;
    const light = Math.max(0, 1 - distance) ** 1.3 * 0.95 + ripple;
    return shade(stroke ? 0.12 + light : light * 0.35 - 0.06, x, y);
  });
}

/** A square of dots for an author without a picture. The same name gives the same square. */
export function avatar(name: string, size = 14) {
  const seed = crc32(name);
  const [x0, y0, reach] = [(seed & 15) / 15, ((seed >> 4) & 15) / 15, 0.7 + ((seed >> 8) & 7) / 12];
  return png(size, size, palette, (x, y) => shade(1.1 - Math.hypot(x / size - x0, y / size - y0) / reach, x, y));
}
