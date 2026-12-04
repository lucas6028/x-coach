import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ArrowsOut, Minus, Plus } from "@phosphor-icons/react";
import type { TFunc } from "../lib/i18n";
import {
  centerOn,
  createSimulation,
  drawNetwork,
  fitView,
  hitTest,
  isSettled,
  settle,
  tick,
  toWorld,
  topHubs,
  zoomAt,
  type NetInputEdge,
  type NetInputNode,
  type Simulation,
  type View,
} from "../lib/kgNetwork";

// The /graph page's network view: the whole (filtered) knowledge graph as one force-directed
// network on a <canvas> — 2k+ nodes is far past what per-node SVG elements handle smoothly.
// Scroll zooms around the cursor, dragging the background pans, dragging a node moves it,
// hovering highlights a node's neighbourhood, clicking selects it (the page shows details).
// All layout/draw/hit-test logic is pure and lives in lib/kgNetwork.ts.

const MAX_TICKS_PER_FRAME = 4;
const FRAME_BUDGET_MS = 10;
const HUB_LABELS = 15;
const CLICK_SLOP_PX = 4;

interface Props {
  nodes: NetInputNode[];
  edges: NetInputEdge[];
  colorFor: (label: string) => string;
  selectedId: string | null;
  onSelect: (id: string | null) => void;
  /** Search matches to ring + keep bright; null when there is no search. */
  matches: Set<string> | null;
  t: TFunc;
}

interface Drag {
  pointerId: number;
  startX: number;
  startY: number;
  lastX: number;
  lastY: number;
  moved: boolean;
  nodeIndex: number | null;
}

interface Hover {
  id: string;
  name: string;
  label: string;
  degree: number;
  x: number;
  y: number;
}

function prefersReducedMotion(): boolean {
  return typeof window.matchMedia === "function"
    ? window.matchMedia("(prefers-reduced-motion: reduce)").matches
    : false;
}

export default function KnowledgeNetwork({
  nodes,
  edges,
  colorFor,
  selectedId,
  onSelect,
  matches,
  t,
}: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const simRef = useRef<Simulation | null>(null);
  const viewRef = useRef<View>({ k: 1, x: 0, y: 0 });
  const sizeRef = useRef({ w: 0, h: 0 });
  const autoFitRef = useRef(true);
  const rafRef = useRef<number | null>(null);
  const hoverIdRef = useRef<string | null>(null);
  const dragRef = useRef<Drag | null>(null);
  const selectedFromCanvasRef = useRef(false);
  const hubsRef = useRef<Set<string>>(new Set());
  // Latest props for the imperative draw loop, without re-creating it on every render.
  const propsRef = useRef({ colorFor, selectedId, matches });
  propsRef.current = { colorFor, selectedId, matches };

  const [hover, setHover] = useState<Hover | null>(null);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    const sim = simRef.current;
    if (!canvas || !container || !sim) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const { w, h } = sizeRef.current;
    if (autoFitRef.current) viewRef.current = fitView(sim.nodes, w, h);
    const containerStyle = getComputedStyle(container);
    const { colorFor: cf, selectedId: sel, matches: m } = propsRef.current;
    drawNetwork(ctx, {
      sim,
      view: viewRef.current,
      width: w,
      height: h,
      dpr: window.devicePixelRatio || 1,
      colorFor: cf,
      theme: {
        text: containerStyle.color || "#0f172a",
        halo: containerStyle.backgroundColor || "#ffffff",
        edge: "#94a3b8",
        accent: getComputedStyle(canvas).color || "#f97316",
      },
      hoveredId: hoverIdRef.current,
      selectedId: sel,
      matches: m,
      hubs: hubsRef.current,
    });
  }, []);

  const frame = useCallback(() => {
    rafRef.current = null;
    const sim = simRef.current;
    if (!sim) return;
    // Up to MAX_TICKS_PER_FRAME steps, but stop early once the frame budget is spent so a slow
    // device stays responsive (always at least one step, so the layout keeps converging).
    const start = performance.now();
    for (let i = 0; i < MAX_TICKS_PER_FRAME && !isSettled(sim); i++) {
      tick(sim);
      if (performance.now() - start > FRAME_BUDGET_MS) break;
    }
    draw();
    if (!isSettled(sim)) rafRef.current = requestAnimationFrame(frame);
  }, [draw]);

  const run = useCallback(() => {
    if (rafRef.current === null) rafRef.current = requestAnimationFrame(frame);
  }, [frame]);

  // Canvas backing-store size follows the container (and the device pixel ratio).
  const resize = useCallback(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;
    const w = container.clientWidth || 800;
    const h = container.clientHeight || 600;
    const dpr = window.devicePixelRatio || 1;
    sizeRef.current = { w, h };
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;
    draw();
  }, [draw]);

  useEffect(() => {
    resize();
    const container = containerRef.current;
    if (!container || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => resize());
    ro.observe(container);
    return () => ro.disconnect();
  }, [resize]);

  // (Re)build the simulation whenever the filtered graph changes; positions of surviving nodes
  // carry over. Reduced motion settles synchronously and draws once — no animation.
  useEffect(() => {
    const sim = createSimulation(nodes, edges, simRef.current);
    simRef.current = sim;
    hubsRef.current = topHubs(sim.nodes, HUB_LABELS);
    autoFitRef.current = true;
    if (prefersReducedMotion()) settle(sim);
    draw();
    if (!isSettled(sim)) run();
  }, [nodes, edges, draw, run]);

  useEffect(
    () => () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    },
    []
  );

  // Selection made outside the canvas (table row, details panel): bring that node into view.
  useEffect(() => {
    const sim = simRef.current;
    if (selectedId && sim && !selectedFromCanvasRef.current) {
      const i = sim.index.get(selectedId);
      if (i !== undefined) {
        const n = sim.nodes[i];
        const { w, h } = sizeRef.current;
        autoFitRef.current = false;
        viewRef.current = centerOn(viewRef.current, n.x, n.y, w, h);
      }
    }
    selectedFromCanvasRef.current = false;
    draw();
  }, [selectedId, draw]);

  useEffect(() => draw(), [matches, colorFor, draw]);

  const localPoint = (clientX: number, clientY: number) => {
    const rect = canvasRef.current!.getBoundingClientRect();
    return { x: clientX - rect.left, y: clientY - rect.top };
  };

  const nodeAt = (sx: number, sy: number) => {
    const sim = simRef.current;
    if (!sim) return null;
    const view = viewRef.current;
    const w = toWorld(view, sx, sy);
    return hitTest(sim.nodes, w.x, w.y, 3 / view.k);
  };

  // Wheel must be a non-passive native listener to be able to stop the page from scrolling.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const p = localPoint(e.clientX, e.clientY);
      autoFitRef.current = false;
      viewRef.current = zoomAt(viewRef.current, p.x, p.y, Math.exp(-e.deltaY * 0.0015));
      draw();
    };
    canvas.addEventListener("wheel", onWheel, { passive: false });
    return () => canvas.removeEventListener("wheel", onWheel);
  }, [draw]);

  const onPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const p = localPoint(e.clientX, e.clientY);
    const hit = nodeAt(p.x, p.y);
    const sim = simRef.current;
    dragRef.current = {
      pointerId: e.pointerId,
      startX: p.x,
      startY: p.y,
      lastX: p.x,
      lastY: p.y,
      moved: false,
      nodeIndex: hit && sim ? sim.index.get(hit.id) ?? null : null,
    };
    e.currentTarget.setPointerCapture?.(e.pointerId);
  };

  const onPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const p = localPoint(e.clientX, e.clientY);
    const drag = dragRef.current;
    const sim = simRef.current;
    if (drag && drag.pointerId === e.pointerId && sim) {
      if (Math.hypot(p.x - drag.startX, p.y - drag.startY) > CLICK_SLOP_PX) drag.moved = true;
      if (drag.moved) {
        autoFitRef.current = false;
        if (drag.nodeIndex !== null) {
          const n = sim.nodes[drag.nodeIndex];
          const w = toWorld(viewRef.current, p.x, p.y);
          n.fx = w.x;
          n.fy = w.y;
          sim.alpha = Math.max(sim.alpha, 0.2);
          run();
        } else {
          const v = viewRef.current;
          viewRef.current = { k: v.k, x: v.x + p.x - drag.lastX, y: v.y + p.y - drag.lastY };
          draw();
        }
      }
      drag.lastX = p.x;
      drag.lastY = p.y;
      return;
    }
    const hit = nodeAt(p.x, p.y);
    const id = hit ? hit.id : null;
    if (id !== hoverIdRef.current) {
      hoverIdRef.current = id;
      draw();
    }
    setHover(
      hit ? { id: hit.id, name: hit.name, label: hit.label, degree: hit.degree, x: p.x, y: p.y } : null
    );
  };

  const endDrag = (e: React.PointerEvent<HTMLCanvasElement>, click: boolean) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    dragRef.current = null;
    const sim = simRef.current;
    if (drag.nodeIndex !== null && sim) {
      const n = sim.nodes[drag.nodeIndex];
      n.fx = null;
      n.fy = null;
    }
    if (click && !drag.moved) {
      const id = drag.nodeIndex !== null && sim ? sim.nodes[drag.nodeIndex].id : null;
      // Only flag a real change: the flag is cleared by the selectedId effect, which does not
      // run when the selection stays the same.
      if (id !== propsRef.current.selectedId) selectedFromCanvasRef.current = true;
      onSelect(id);
    }
  };

  const onPointerLeave = () => {
    if (hoverIdRef.current !== null) {
      hoverIdRef.current = null;
      draw();
    }
    setHover(null);
  };

  const zoomBy = (factor: number) => {
    const { w, h } = sizeRef.current;
    autoFitRef.current = false;
    viewRef.current = zoomAt(viewRef.current, w / 2, h / 2, factor);
    draw();
  };

  const fit = () => {
    autoFitRef.current = true;
    draw();
  };

  const controlClass =
    "flex h-8 w-8 items-center justify-center rounded-full border border-border-dark bg-surface text-content shadow-sm transition-colors hover:border-primary/40";

  const ariaSummary = useMemo(
    () => t("kg.networkAria", { nodes: nodes.length, edges: edges.length }),
    [t, nodes.length, edges.length]
  );

  return (
    <div
      ref={containerRef}
      className="relative h-full w-full overflow-hidden rounded-2xl border border-border-dark bg-surface text-content"
    >
      <canvas
        ref={canvasRef}
        role="img"
        aria-label={ariaSummary}
        className={`block touch-none text-primary ${hover ? "cursor-pointer" : "cursor-grab active:cursor-grabbing"}`}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={(e) => endDrag(e, true)}
        onPointerCancel={(e) => endDrag(e, false)}
        onPointerLeave={onPointerLeave}
      />
      {hover && (
        <div
          className="pointer-events-none absolute z-10 max-w-[240px] rounded-lg border border-border-dark bg-surface px-2.5 py-1.5 text-[12px] shadow-md"
          style={{ left: hover.x + 14, top: hover.y + 14 }}
        >
          <div className="font-semibold text-content">{hover.name}</div>
          <div className="text-muted">
            {hover.label} · {t("kg.connections", { count: hover.degree })}
          </div>
        </div>
      )}
      <div className="absolute right-3 top-3 flex flex-col gap-1.5">
        <button type="button" aria-label={t("kg.zoomIn")} onClick={() => zoomBy(1.4)} className={controlClass}>
          <Plus size={14} />
        </button>
        <button type="button" aria-label={t("kg.zoomOut")} onClick={() => zoomBy(1 / 1.4)} className={controlClass}>
          <Minus size={14} />
        </button>
        <button type="button" aria-label={t("kg.fitView")} onClick={fit} className={controlClass}>
          <ArrowsOut size={14} />
        </button>
      </div>
      <p className="pointer-events-none absolute bottom-2.5 left-3 text-[11px] text-faint">
        {t("kg.networkHint")}
      </p>
    </div>
  );
}
