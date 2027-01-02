/** Round numbers that cover the values, about five of them. */
export function ticks(numbers: number[]) {
  const [low, high] = [Math.min(...numbers), Math.max(...numbers)];
  const rough = (high - low || Math.abs(high) || 1) / 4;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].find((size) => size * power >= rough)! * power;
  const flat = low === high ? 1 : 0;
  const first = Math.floor(low / step) - flat;
  return Array.from({ length: Math.ceil(high / step) + flat - first + 1 }, (_, index) =>
    Number(((first + index) * step).toPrecision(6)),
  );
}
