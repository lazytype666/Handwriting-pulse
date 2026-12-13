type XY = { x: number; y: number };
export type Viewport = XY & { scale: number };

export function toPaper(view: Viewport, point: XY) {
  'worklet';
  return { x: (point.x - view.x) / view.scale, y: (point.y - view.y) / view.scale };
}

export function pinchAnchor(view: Viewport, a: XY, b: XY) {
  'worklet';
  const center = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
  return {
    ...toPaper(view, center),
    span: Math.max(1, Math.hypot(a.x - b.x, a.y - b.y)) / view.scale,
  };
}

export function moveViewport(anchor: ReturnType<typeof pinchAnchor>, a: XY, b: XY): Viewport {
  'worklet';
  const scale = Math.max(0.5, Math.min(4, Math.hypot(a.x - b.x, a.y - b.y) / anchor.span));
  return { scale, x: (a.x + b.x) / 2 - anchor.x * scale, y: (a.y + b.y) / 2 - anchor.y * scale };
}
