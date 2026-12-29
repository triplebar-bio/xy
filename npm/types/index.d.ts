export interface XySpec {
  protocol?: number;
  width?: number | string;
  height?: number | string;
  title?: string | null;
  traces?: Record<string, unknown>[];
  columns?: Record<string, unknown>[];
  axes?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface XyChartView {
  canvas?: HTMLCanvasElement;
  root?: HTMLElement;
  destroy(): void;
  resize?(): void;
  resetView?(): void;
  [key: string]: unknown;
}

export interface ChartView {
  new (el: HTMLElement, spec: XySpec, buffer: unknown, comm: unknown): XyChartView;
  [key: string]: unknown;
}

export interface MarkCapabilities {
  pointPick?: boolean;
  retainCpu?: boolean;
  build?: (...args: unknown[]) => unknown;
  draw?: (...args: unknown[]) => unknown;
  refreshColor?: (...args: unknown[]) => unknown;
}

export const MARK_KINDS: Record<string, MarkCapabilities>;

export function markOf(kind: string): MarkCapabilities;

export function decodeFrame(body: ArrayBufferView | ArrayBuffer, limits?: unknown): unknown;

export function render(args: { model: unknown; el: HTMLElement }): () => void;

export function renderStandalone(
  el: HTMLElement,
  spec: XySpec,
  arrayBuffer: ArrayBuffer | ArrayBufferView
): XyChartView;

declare const _default: {
  render: typeof render;
  decodeFrame: typeof decodeFrame;
};

export default _default;
