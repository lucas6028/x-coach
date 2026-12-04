import { describe, it, expect, vi } from "vitest";
import {
  ALPHA_MIN,
  centerOn,
  clampZoom,
  createSimulation,
  drawNetwork,
  fitView,
  focusSet,
  hitTest,
  isSettled,
  LABEL_ZOOM,
  MAX_ZOOM,
  MIN_ZOOM,
  nodeRadius,
  placeLabels,
  settle,
  shouldShowLabel,
  tick,
  toWorld,
  topHubs,
  zoomAt,
  type DrawState,
} from "../lib/kgNetwork";

const node = (id: string, label = "Fault", movement = "Squat") => ({
  node_id: id,
  name: `name of ${id}`,
  label,
  movement,
});

// A hub "a" with three spokes, plus an edge pair c–d, an isolated node "e", a self-loop and an
// edge to a node that isn't in the list (both must be ignored).
const NODES = ["a", "b", "c", "d", "e"].map((id) => node(id));
const EDGES = [
  { source: "a", target: "b", relation: "CAUSED_BY" },
  { source: "a", target: "c", relation: "CORRECTED_BY" },
  { source: "a", target: "d", relation: "CAUSED_BY" },
  { source: "c", target: "d", relation: "HAS_RISK" },
  { source: "a", target: "a", relation: "SELF" },
  { source: "a", target: "missing", relation: "CAUSED_BY" },
];

describe("createSimulation", () => {
  it("indexes nodes, counts degree and builds undirected adjacency, skipping bad edges", () => {
    const sim = createSimulation(NODES, EDGES);
    expect(sim.nodes.map((n) => n.id)).toEqual(["a", "b", "c", "d", "e"]);
    expect(sim.links).toHaveLength(4);
    expect(sim.nodes.map((n) => n.degree)).toEqual([3, 1, 2, 2, 0]);
    expect([...sim.neighbors.get("a")!].sort()).toEqual(["b", "c", "d"]);
    expect([...sim.neighbors.get("d")!].sort()).toEqual(["a", "c"]);
    expect(sim.neighbors.get("e")!.size).toBe(0);
    expect(sim.nodes[0].radius).toBe(nodeRadius(3));
    expect(sim.alpha).toBe(1);
  });

  it("does not mutate its inputs", () => {
    const edges = EDGES.map((e) => ({ ...e }));
    const before = JSON.stringify([NODES, edges]);
    const sim = createSimulation(NODES, edges);
    settle(sim);
    expect(JSON.stringify([NODES, edges])).toBe(before);
  });

  it("seeds positions deterministically", () => {
    const a = createSimulation(NODES, EDGES);
    const b = createSimulation(NODES, EDGES);
    expect(a.nodes.map((n) => [n.x, n.y])).toEqual(b.nodes.map((n) => [n.x, n.y]));
  });

  it("carries positions over from a previous simulation and reheats gently", () => {
    const first = createSimulation(NODES, EDGES);
    settle(first);
    const next = createSimulation(NODES.slice(0, 4), EDGES, first);
    expect(next.nodes[2].x).toBe(first.nodes[2].x);
    expect(next.nodes[2].y).toBe(first.nodes[2].y);
    expect(next.alpha).toBeLessThan(1);
    // Mostly-new nodes: start hot again.
    const fresh = createSimulation([node("x"), node("y"), node("z"), node("a")], [], first);
    expect(fresh.alpha).toBe(1);
  });

  it("handles an empty graph", () => {
    const sim = createSimulation([], []);
    expect(sim.nodes).toHaveLength(0);
    expect(tick(sim)).toBeLessThan(1);
    expect(fitView(sim.nodes, 400, 300)).toEqual({ k: 1, x: 200, y: 150 });
  });
});

describe("tick / settle", () => {
  it("cools to a finite, settled layout where linked nodes sit closer than unlinked ones", () => {
    const sim = createSimulation(NODES, EDGES);
    const ticks = settle(sim);
    expect(ticks).toBeGreaterThan(10);
    expect(isSettled(sim)).toBe(true);
    expect(sim.alpha).toBeLessThan(ALPHA_MIN);
    for (const n of sim.nodes) {
      expect(Number.isFinite(n.x)).toBe(true);
      expect(Number.isFinite(n.y)).toBe(true);
    }
    const dist = (i: number, j: number) =>
      Math.hypot(sim.nodes[i].x - sim.nodes[j].x, sim.nodes[i].y - sim.nodes[j].y);
    expect(dist(0, 1)).toBeLessThan(dist(1, 4)); // a–b linked, b–e not
    expect(settle(sim)).toBe(0); // already settled
  });

  it("separates exactly-coincident nodes", () => {
    const sim = createSimulation([node("p"), node("q")], []);
    sim.nodes[1].x = sim.nodes[0].x;
    sim.nodes[1].y = sim.nodes[0].y;
    tick(sim);
    expect(sim.nodes[0].x === sim.nodes[1].x && sim.nodes[0].y === sim.nodes[1].y).toBe(false);
  });

  it("keeps a pinned node where it is pinned", () => {
    const sim = createSimulation(NODES, EDGES);
    sim.nodes[0].fx = 123;
    sim.nodes[0].fy = -45;
    tick(sim);
    tick(sim);
    expect(sim.nodes[0]).toMatchObject({ x: 123, y: -45, vx: 0, vy: 0 });
  });

  it("stays finite on a larger graph (quadtree path, many coincident seeds)", () => {
    const many = Array.from({ length: 400 }, (_, i) => node(`n${i}`));
    const edges = many.slice(1).map((n, i) => ({ source: many[i % 20].node_id, target: n.node_id, relation: "R" }));
    const sim = createSimulation(many, edges);
    for (let i = 0; i < 30; i++) sim.nodes[i].x = sim.nodes[i].y = 0;
    settle(sim, 60);
    expect(sim.nodes.every((n) => Number.isFinite(n.x) && Number.isFinite(n.y))).toBe(true);
  });
});

describe("view transform", () => {
  it("clamps zoom", () => {
    expect(clampZoom(100)).toBe(MAX_ZOOM);
    expect(clampZoom(0)).toBe(MIN_ZOOM);
    expect(clampZoom(1.5)).toBe(1.5);
  });

  it("zoomAt keeps the screen point under the cursor fixed", () => {
    const v = { k: 1, x: 10, y: 20 };
    const before = toWorld(v, 200, 100);
    const z = zoomAt(v, 200, 100, 2);
    expect(z.k).toBe(2);
    const after = toWorld(z, 200, 100);
    expect(after.x).toBeCloseTo(before.x);
    expect(after.y).toBeCloseTo(before.y);
  });

  it("fitView puts every node inside the viewport", () => {
    const sim = createSimulation(NODES, EDGES);
    settle(sim);
    const v = fitView(sim.nodes, 800, 600);
    for (const n of sim.nodes) {
      const sx = n.x * v.k + v.x;
      const sy = n.y * v.k + v.y;
      expect(sx).toBeGreaterThanOrEqual(0);
      expect(sx).toBeLessThanOrEqual(800);
      expect(sy).toBeGreaterThanOrEqual(0);
      expect(sy).toBeLessThanOrEqual(600);
    }
  });

  it("centerOn puts the world point in the middle at a minimum zoom", () => {
    const v = centerOn({ k: 0.5, x: 0, y: 0 }, 10, 20, 400, 300);
    expect(v.k).toBe(1.6);
    expect(10 * v.k + v.x).toBeCloseTo(200);
    expect(20 * v.k + v.y).toBeCloseTo(150);
    expect(centerOn({ k: 3, x: 0, y: 0 }, 0, 0, 400, 300).k).toBe(3);
  });

  it("hitTest returns the topmost node under the point, honouring slack", () => {
    const sim = createSimulation([node("a"), node("b")], []);
    sim.nodes[0].x = sim.nodes[1].x = 0;
    sim.nodes[0].y = sim.nodes[1].y = 0;
    expect(hitTest(sim.nodes, 1, 1)?.id).toBe("b");
    const r = sim.nodes[0].radius;
    expect(hitTest(sim.nodes, r + 2, 0)).toBeNull();
    expect(hitTest(sim.nodes, r + 2, 0, 3)?.id).toBe("b");
  });
});

describe("highlight and label rules", () => {
  it("topHubs picks the highest-degree nodes, skipping isolated ones", () => {
    const sim = createSimulation(NODES, EDGES);
    expect([...topHubs(sim.nodes, 1)]).toEqual(["a"]);
    expect([...topHubs(sim.nodes, 3)]).toEqual(["a", "c", "d"]);
    expect(topHubs(sim.nodes, 10).has("e")).toBe(false);
  });

  it("focusSet is the node plus its neighbours, or null", () => {
    const sim = createSimulation(NODES, EDGES);
    expect([...focusSet(sim, "b")!].sort()).toEqual(["a", "b"]);
    expect(focusSet(sim, null)).toBeNull();
    expect(focusSet(sim, "nope")).toBeNull();
  });

  it("shouldShowLabel: focus wins, then matches, then zoom, then hubs", () => {
    const sim = createSimulation(NODES, EDGES);
    const [a, b] = sim.nodes;
    const none = { focus: null, hubs: new Set<string>(), matches: null };
    expect(shouldShowLabel(b, 0.2, none)).toBe(false);
    expect(shouldShowLabel(b, LABEL_ZOOM, none)).toBe(true);
    expect(shouldShowLabel(b, 0.2, { ...none, hubs: new Set(["b"]) })).toBe(true);
    expect(shouldShowLabel(b, 0.2, { ...none, matches: new Set(["b"]) })).toBe(true);
    expect(shouldShowLabel(b, 5, { ...none, focus: new Set(["a"]) })).toBe(false);
    expect(shouldShowLabel(a, 0.2, { ...none, focus: new Set(["a"]) })).toBe(true);
    // Mid zoom: a big enough node gets a label.
    const big = { ...b, radius: 12 };
    expect(shouldShowLabel(big, 0.8, none)).toBe(true);
  });
});

function fakeCtx() {
  return {
    setTransform: vi.fn(),
    clearRect: vi.fn(),
    beginPath: vi.fn(),
    moveTo: vi.fn(),
    lineTo: vi.fn(),
    closePath: vi.fn(),
    stroke: vi.fn(),
    fill: vi.fn(),
    arc: vi.fn(),
    fillText: vi.fn(),
    strokeText: vi.fn(),
    globalAlpha: 1,
    strokeStyle: "",
    fillStyle: "",
    lineWidth: 1,
    font: "",
    textAlign: "",
    textBaseline: "",
    lineJoin: "",
  };
}

function drawState(overrides: Partial<DrawState> = {}): DrawState {
  const sim = createSimulation(NODES, EDGES);
  settle(sim);
  return {
    sim,
    view: { k: 2, x: 2000, y: 1500 },
    width: 4000,
    height: 3000,
    dpr: 2,
    colorFor: () => "#123456",
    theme: { text: "#000", halo: "#fff", edge: "#999", accent: "#f80" },
    hoveredId: null,
    selectedId: null,
    matches: null,
    hubs: new Set(),
    ...overrides,
  };
}

describe("drawNetwork", () => {
  it("draws every node, batches the edges and labels at label zoom", () => {
    const ctx = fakeCtx();
    drawNetwork(ctx as unknown as CanvasRenderingContext2D, drawState());
    expect(ctx.clearRect).toHaveBeenCalledWith(0, 0, 8000, 6000);
    expect(ctx.setTransform).toHaveBeenLastCalledWith(4, 0, 0, 4, 4000, 3000);
    expect(ctx.arc).toHaveBeenCalledTimes(5);
    expect(ctx.moveTo).toHaveBeenCalledTimes(4); // one per edge, no arrowheads
    expect(ctx.fillText).toHaveBeenCalledTimes(5);
  });

  it("highlights the hovered node's edges with arrowheads and labels only its neighbourhood", () => {
    const ctx = fakeCtx();
    drawNetwork(ctx as unknown as CanvasRenderingContext2D, drawState({ hoveredId: "b" }));
    expect(ctx.closePath).toHaveBeenCalledTimes(1); // one arrowhead: the a→b edge
    expect(ctx.fillText).toHaveBeenCalledTimes(2); // a and b
  });

  it("rings the selected node and search matches; truncates long names", () => {
    const ctx = fakeCtx();
    const st = drawState({ selectedId: "c", matches: new Set(["d"]), view: { k: 0.2, x: 2000, y: 1500 } });
    st.sim.nodes[3].name = "a very long node name that keeps going and going";
    // Spread the nodes out so no label placement clash hides one of them at this zoom.
    st.sim.nodes.forEach((n, i) => {
      n.x = (i - 2) * 1500;
      n.y = (i % 2) * 1500;
    });
    drawNetwork(ctx as unknown as CanvasRenderingContext2D, st);
    // 5 fills + 2 rings (selected c, match d)
    expect(ctx.arc).toHaveBeenCalledTimes(7);
    // focus = selected c's neighbourhood (a, c, d) gets labels
    const texts = ctx.fillText.mock.calls.map((c) => c[0] as string);
    expect(texts).toHaveLength(3);
    expect(texts.some((t) => t.endsWith("…") && t.length === 28)).toBe(true);
  });

  it("with only a search, labels the matches", () => {
    const ctx = fakeCtx();
    drawNetwork(
      ctx as unknown as CanvasRenderingContext2D,
      drawState({ matches: new Set(["e"]), view: { k: 0.2, x: 2000, y: 1500 } })
    );
    expect(ctx.fillText.mock.calls.map((c) => c[0])).toEqual(["name of e"]);
  });
});

describe("placeLabels", () => {
  const opts = { focus: null, hubs: new Set<string>(), matches: null };
  const view = { k: 2, x: 500, y: 500 };

  function twoNodes(dx: number) {
    const sim = createSimulation([node("lo"), node("hi")], [{ source: "lo", target: "hi", relation: "R" }]);
    sim.nodes[0].x = 0;
    sim.nodes[0].y = 0;
    sim.nodes[1].x = dx;
    sim.nodes[1].y = 0;
    return sim;
  }

  it("drops a label that would overlap one already placed, keeping the higher-degree node", () => {
    const sim = twoNodes(5);
    sim.nodes[1].degree = 9;
    const placed = placeLabels(sim.nodes, view, 1000, 1000, null, opts);
    expect(placed.map((p) => p.id)).toEqual(["hi"]);
    expect(placed[0]).toMatchObject({ text: "name of hi", x: 5 });
  });

  it("the focused node wins a clash regardless of degree", () => {
    const sim = twoNodes(5);
    sim.nodes[1].degree = 9;
    const placed = placeLabels(sim.nodes, view, 1000, 1000, "lo", opts);
    expect(placed[0].id).toBe("lo");
  });

  it("keeps both labels when they are far apart, and skips labels off screen", () => {
    const sim = twoNodes(200);
    expect(placeLabels(sim.nodes, view, 1000, 1000, null, opts)).toHaveLength(2);
    // Viewport only covers the left node.
    expect(placeLabels(sim.nodes, view, 600, 1000, null, opts).map((p) => p.id)).toEqual(["lo"]);
    expect(placeLabels(sim.nodes, { k: 2, x: -5000, y: -5000 }, 600, 600, null, opts)).toEqual([]);
  });
});
