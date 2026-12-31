export function dot(a: number[], b: number[]): number {
  if (a.length !== b.length) {
    throw new Error(`Dimension mismatch: ${a.length} vs ${b.length}`);
  }
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

export const norm = (a: number[]): number => Math.sqrt(dot(a, a));

export const cosine = (a: number[], b: number[]): number =>
  dot(a, b) / (norm(a) * norm(b));
