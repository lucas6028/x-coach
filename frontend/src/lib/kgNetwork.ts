// Pure helpers behind the /graph network view (components/KnowledgeNetwork.tsx): a small
// force simulation that scales to the whole KG (~2.1k nodes / 3.3k edges), plus the view
// transform, hit testing, label rule and canvas drawing. No React, no DOM beyond the 2-D
// context handed to drawNetwork, so every rule here is unit-testable under jsdom.
//
// The simulation follows d3-force's formulas (many-body charge via a Barnes–Hut quadtree,
// link springs, weak pull to the origin, velocity decay, exponential alpha cooling) without
// the dependency. Seeds are scattered pseudo-randomly but deterministically: each node's start
// point is a hash of its id, so the same graph always lays out the same way.

export interface NetInputNode {
  node_id: string;
  name: string;
  label: string;
  movement: string;
}

export interface NetInputEdge {
  source: string;
  target: string;
  relation: string;
}

export interface SimNode {
  id: string;
  name: string;
  label: string;
  movement: string;
  degree: number;
  radius: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
  /** Pinned position while the user drags the node; null when free. */
  fx: number | null;
  fy: number | null;
}

export interface SimLink {
  s: number;
  t: number;
  relation: string;
  strength: number;
  bias: number;
}

export interface Simulation {
  nodes: SimNode[];
  links: SimLink[];
  index: Map<string, number>;
  /** Undirected adjacency by node id. */
  neighbors: Map<string, Set<string>>;
  alpha: number;
}

export const ALPHA_MIN = 0.002;
const ALPHA_DECAY = 1 - Math.pow(0.001, 1 / 220);
const VELOCITY_DECAY = 0.4;
// Short-range repulsion + almost no pull to the centre: clusters spread out organically
// instead of being packed into one round disc (what a strong centre pull + long-range charge
// produced on the full KG).
const CHARGE = -40;
const CHARGE_DIST_MAX_SQ = 260 * 260;
const THETA_SQ = 1.44; // theta 1.2: coarser than d3's 0.9, ~2x fewer visits on 2k nodes
const LINK_DISTANCE = 30;
const GRAVITY = 0.006;
const SEED_SPREAD = 26;

/** Deterministic pseudo-random start point for a node, from its id (FNV-1a + mulberry32). */
export function seedPoint(id: string, count: number): { x: number; y: number } {
  let h = 2166136261;
  for (let i = 0; i < id.length; i++) {
    h ^= id.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  const rand = () => {
    h = (h + 0x6d2b79f5) | 0;
    let t = Math.imul(h ^ (h >>> 15), 1 | h);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const side = SEED_SPREAD * Math.sqrt(Math.max(count, 1));
  return { x: (rand() - 0.5) * side, y: (rand() - 0.5) * side };
}

export function nodeRadius(degree: number): number {
  return 3 + Math.sqrt(degree) * 1.7;
}

/**
 * Build a simulation from the filtered node/edge lists. Edges whose endpoints are missing (or
 * self-loops) are skipped. Inputs are never mutated. `previous` carries over positions of nodes
 * that survive a filter change, so toggling a filter doesn't re-scatter the whole picture.
 */
export function createSimulation(
  nodes: NetInputNode[],
  edges: NetInputEdge[],
  previous?: Simulation | null
): Simulation {
  const index = new Map<string, number>();
  nodes.forEach((n, i) => index.set(n.node_id, i));

  const degree = new Array<number>(nodes.length).fill(0);
  const neighbors = new Map<string, Set<string>>();
  for (const n of nodes) neighbors.set(n.node_id, new Set());
  const pairs: Array<[number, number, string]> = [];
  for (const e of edges) {
    const s = index.get(e.source);
    const t = index.get(e.target);
    if (s === undefined || t === undefined || s === t) continue;
    pairs.push([s, t, e.relation]);
    degree[s]++;
    degree[t]++;
    neighbors.get(e.source)!.add(e.target);
    neighbors.get(e.target)!.add(e.source);
  }

  let carried = 0;
  const simNodes: SimNode[] = nodes.map((n, i) => {
    const prev = previous ? previous.nodes[previous.index.get(n.node_id) ?? -1] : undefined;
    let x: number;
    let y: number;
    if (prev) {
      x = prev.x;
      y = prev.y;
      carried++;
    } else {
      ({ x, y } = seedPoint(n.node_id, nodes.length));
    }
    return {
      id: n.node_id,
      name: n.name,
      label: n.label,
      movement: n.movement,
      degree: degree[i],
      radius: nodeRadius(degree[i]),
      x,
      y,
      vx: 0,
      vy: 0,
      fx: null,
      fy: null,
    };
  });

  const links: SimLink[] = pairs.map(([s, t, relation]) => ({
    s,
    t,
    relation,
    strength: 1 / Math.min(degree[s], degree[t]),
    bias: degree[s] / (degree[s] + degree[t]),
  }));

  // Mostly-known layout: a gentle reheat is enough; a fresh layout starts hot.
  const alpha = nodes.length > 0 && carried / nodes.length > 0.6 ? 0.3 : 1;
  return { nodes: simNodes, links, index, neighbors, alpha };
}

// Barnes–Hut quadtree in flat typed arrays (an object-per-quad tree measured ~10x slower on the
// full KG). Quad q: bounds (qx0, qy0, qsize), centre of mass (qcx, qcy), mass, four child slots
// (-1 = empty), and for leaves the head of a linked list of bodies (next[]); bodies share a leaf
// only at MAX_DEPTH (coincident nodes).
const MAX_DEPTH = 24;

class FlatQuadtree {
  cap = 0;
  count = 0;
  qx0 = new Float64Array(0);
  qy0 = new Float64Array(0);
  qsize = new Float64Array(0);
  qcx = new Float64Array(0);
  qcy = new Float64Array(0);
  qmass = new Float64Array(0);
  qchild = new Int32Array(0);
  qbody = new Int32Array(0);
  qleaf = new Uint8Array(0);
  next = new Int32Array(0);
  stack = new Int32Array(0);

  private grow(min: number) {
    const cap = Math.max(min, this.cap * 2, 64);
    const f = (a: Float64Array) => {
      const b = new Float64Array(cap);
      b.set(a);
      return b;
    };
    this.qx0 = f(this.qx0);
    this.qy0 = f(this.qy0);
    this.qsize = f(this.qsize);
    this.qcx = f(this.qcx);
    this.qcy = f(this.qcy);
    this.qmass = f(this.qmass);
    const c = new Int32Array(cap * 4);
    c.set(this.qchild);
    this.qchild = c;
    const b = new Int32Array(cap);
    b.set(this.qbody);
    this.qbody = b;
    const l = new Uint8Array(cap);
    l.set(this.qleaf);
    this.qleaf = l;
    this.stack = new Int32Array(cap);
    this.cap = cap;
  }

  private make(x0: number, y0: number, size: number): number {
    if (this.count >= this.cap) this.grow(this.count + 1);
    const q = this.count++;
    this.qx0[q] = x0;
    this.qy0[q] = y0;
    this.qsize[q] = size;
    this.qcx[q] = 0;
    this.qcy[q] = 0;
    this.qmass[q] = 0;
    this.qchild.fill(-1, q * 4, q * 4 + 4);
    this.qbody[q] = -1;
    this.qleaf[q] = 1;
    return q;
  }

  build(px: Float64Array, py: Float64Array, n: number): void {
    this.count = 0;
    if (this.next.length < n) this.next = new Int32Array(n);
    let x0 = Infinity;
    let y0 = Infinity;
    let x1 = -Infinity;
    let y1 = -Infinity;
    for (let i = 0; i < n; i++) {
      if (px[i] < x0) x0 = px[i];
      if (py[i] < y0) y0 = py[i];
      if (px[i] > x1) x1 = px[i];
      if (py[i] > y1) y1 = py[i];
    }
    this.make(x0, y0, Math.max(x1 - x0, y1 - y0, 1) * 1.0001);
    for (let i = 0; i < n; i++) this.insert(0, i, px, py, 0);
  }

  private insert(q: number, i: number, px: Float64Array, py: Float64Array, depth: number): void {
    const m = this.qmass[q];
    this.qcx[q] = (this.qcx[q] * m + px[i]) / (m + 1);
    this.qcy[q] = (this.qcy[q] * m + py[i]) / (m + 1);
    this.qmass[q] = m + 1;
    if (this.qleaf[q]) {
      if (this.qbody[q] === -1) {
        this.qbody[q] = i;
        this.next[i] = -1;
        return;
      }
      if (depth >= MAX_DEPTH) {
        this.next[i] = this.qbody[q];
        this.qbody[q] = i;
        return;
      }
      // Split: a leaf above MAX_DEPTH holds exactly one body; push it down a level.
      const existing = this.qbody[q];
      this.qbody[q] = -1;
      this.qleaf[q] = 0;
      this.insertChild(q, existing, px, py, depth);
    }
    this.insertChild(q, i, px, py, depth);
  }

  private insertChild(q: number, i: number, px: Float64Array, py: Float64Array, depth: number) {
    const half = this.qsize[q] / 2;
    const right = px[i] >= this.qx0[q] + half ? 1 : 0;
    const bottom = py[i] >= this.qy0[q] + half ? 1 : 0;
    const slot = q * 4 + bottom * 2 + right;
    let c = this.qchild[slot];
    if (c === -1) {
      c = this.make(this.qx0[q] + right * half, this.qy0[q] + bottom * half, half);
      this.qchild[slot] = c;
    }
    this.insert(c, i, px, py, depth + 1);
  }

  /** Many-body repulsion on node i (d3-force formulas), accumulated into vx/vy. */
  charge(i: number, px: Float64Array, py: Float64Array, vx: Float64Array, vy: Float64Array, alpha: number) {
    const stack = this.stack;
    let top = 0;
    stack[top++] = 0;
    const xi = px[i];
    const yi = py[i];
    let ax = 0;
    let ay = 0;
    while (top > 0) {
      const q = stack[--top];
      const dx = this.qcx[q] - xi;
      const dy = this.qcy[q] - yi;
      let l = dx * dx + dy * dy;
      if (!this.qleaf[q]) {
        const s = this.qsize[q];
        if ((s * s) / THETA_SQ < l) {
          // Far enough away: the whole quad acts as one body at its centre of mass.
          if (l < CHARGE_DIST_MAX_SQ) {
            if (l < 1) l = Math.sqrt(l) || 1;
            const w = (CHARGE * alpha * this.qmass[q]) / l;
            ax += dx * w;
            ay += dy * w;
          }
          continue;
        }
        for (let k = 0; k < 4; k++) {
          const c = this.qchild[q * 4 + k];
          if (c !== -1) stack[top++] = c;
        }
        continue;
      }
      for (let b = this.qbody[q]; b !== -1; b = this.next[b]) {
        if (b === i) continue;
        let ddx = px[b] - xi;
        let ddy = py[b] - yi;
        let ll = ddx * ddx + ddy * ddy;
        if (ll >= CHARGE_DIST_MAX_SQ) continue;
        if (ll === 0) {
          // Deterministic jiggle for exactly-coincident nodes, never random.
          ddx = (i - b) * 1e-3 || 1e-3;
          ddy = 1e-3;
          ll = ddx * ddx + ddy * ddy;
        }
        if (ll < 1) ll = Math.sqrt(ll);
        const w = (CHARGE * alpha) / ll;
        ax += ddx * w;
        ay += ddy * w;
      }
    }
    vx[i] += ax;
    vy[i] += ay;
  }
}

const tree = new FlatQuadtree();
let bufX = new Float64Array(0);
let bufY = new Float64Array(0);
let bufVX = new Float64Array(0);
let bufVY = new Float64Array(0);

function applyCharges(nodes: SimNode[], alpha: number): void {
  const n = nodes.length;
  if (n === 0) return;
  if (bufX.length < n) {
    bufX = new Float64Array(n);
    bufY = new Float64Array(n);
    bufVX = new Float64Array(n);
    bufVY = new Float64Array(n);
  }
  for (let i = 0; i < n; i++) {
    bufX[i] = nodes[i].x;
    bufY[i] = nodes[i].y;
    bufVX[i] = 0;
    bufVY[i] = 0;
  }
  tree.build(bufX, bufY, n);
  for (let i = 0; i < n; i++) tree.charge(i, bufX, bufY, bufVX, bufVY, alpha);
  for (let i = 0; i < n; i++) {
    nodes[i].vx += bufVX[i];
    nodes[i].vy += bufVY[i];
  }
}

/** Advance the simulation one step; returns the new alpha. */
export function tick(sim: Simulation): number {
  const { nodes, links } = sim;
  sim.alpha += (0 - sim.alpha) * ALPHA_DECAY;
  const alpha = sim.alpha;

  for (const l of links) {
    const s = nodes[l.s];
    const t = nodes[l.t];
    let x = t.x + t.vx - s.x - s.vx || 1e-3;
    let y = t.y + t.vy - s.y - s.vy || 1e-3;
    let d = Math.sqrt(x * x + y * y);
    d = ((d - LINK_DISTANCE) / d) * alpha * l.strength;
    x *= d;
    y *= d;
    t.vx -= x * l.bias;
    t.vy -= y * l.bias;
    s.vx += x * (1 - l.bias);
    s.vy += y * (1 - l.bias);
  }

  applyCharges(nodes, alpha);

  for (const n of nodes) {
    n.vx -= n.x * GRAVITY * alpha;
    n.vy -= n.y * GRAVITY * alpha;
    if (n.fx !== null && n.fy !== null) {
      n.x = n.fx;
      n.y = n.fy;
      n.vx = 0;
      n.vy = 0;
    } else {
      n.vx *= 1 - VELOCITY_DECAY;
      n.vy *= 1 - VELOCITY_DECAY;
      n.x += n.vx;
      n.y += n.vy;
    }
  }
  return alpha;
}

export function isSettled(sim: Simulation): boolean {
  return sim.alpha < ALPHA_MIN;
}

/** Run to completion synchronously (reduced-motion path); bounded by maxTicks. */
export function settle(sim: Simulation, maxTicks = 400): number {
  let ticks = 0;
  while (!isSettled(sim) && ticks < maxTicks) {
    tick(sim);
    ticks++;
  }
  return ticks;
}

// ---------------------------------------------------------------------------------------------
// View transform: screen = world * k + (x, y)

export interface View {
  k: number;
  x: number;
  y: number;
}

export const MIN_ZOOM = 0.05;
export const MAX_ZOOM = 8;

export function clampZoom(k: number): number {
  return Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, k));
}

export function toWorld(view: View, sx: number, sy: number): { x: number; y: number } {
  return { x: (sx - view.x) / view.k, y: (sy - view.y) / view.k };
}

/** Zoom by `factor` keeping the screen point (sx, sy) fixed. */
export function zoomAt(view: View, sx: number, sy: number, factor: number): View {
  const k = clampZoom(view.k * factor);
  const w = toWorld(view, sx, sy);
  return { k, x: sx - w.x * k, y: sy - w.y * k };
}

/** A view that fits every node into width × height with `padding` screen pixels around. */
export function fitView(nodes: SimNode[], width: number, height: number, padding = 32): View {
  if (nodes.length === 0) return { k: 1, x: width / 2, y: height / 2 };
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  for (const n of nodes) {
    x0 = Math.min(x0, n.x - n.radius);
    y0 = Math.min(y0, n.y - n.radius);
    x1 = Math.max(x1, n.x + n.radius);
    y1 = Math.max(y1, n.y + n.radius);
  }
  const bw = Math.max(x1 - x0, 1);
  const bh = Math.max(y1 - y0, 1);
  const k = clampZoom(
    Math.min((width - padding * 2) / bw, (height - padding * 2) / bh, 2.5)
  );
  return { k, x: width / 2 - ((x0 + x1) / 2) * k, y: height / 2 - ((y0 + y1) / 2) * k };
}

/** A view centred on (wx, wy) at zoom at least `minK`. */
export function centerOn(view: View, wx: number, wy: number, width: number, height: number, minK = 1.6): View {
  const k = Math.max(view.k, minK);
  return { k, x: width / 2 - wx * k, y: height / 2 - wy * k };
}

/** Topmost node under world point (wx, wy), with `slack` world units of tolerance. */
export function hitTest(nodes: SimNode[], wx: number, wy: number, slack = 0): SimNode | null {
  for (let i = nodes.length - 1; i >= 0; i--) {
    const n = nodes[i];
    const dx = n.x - wx;
    const dy = n.y - wy;
    const r = n.radius + slack;
    if (dx * dx + dy * dy <= r * r) return n;
  }
  return null;
}

// ---------------------------------------------------------------------------------------------
// Highlight + label rules

/** Ids of the `k` highest-degree nodes (ties broken by id, so the choice is stable). */
export function topHubs(nodes: SimNode[], k: number): Set<string> {
  const sorted = [...nodes].sort((a, b) => b.degree - a.degree || a.id.localeCompare(b.id));
  return new Set(sorted.slice(0, k).filter((n) => n.degree > 0).map((n) => n.id));
}

/** The node plus its direct neighbours, or null when nothing is focused. */
export function focusSet(sim: Simulation, focusId: string | null): Set<string> | null {
  if (!focusId || !sim.neighbors.has(focusId)) return null;
  return new Set([focusId, ...sim.neighbors.get(focusId)!]);
}

export const LABEL_ZOOM = 1.3;

export function shouldShowLabel(
  node: SimNode,
  k: number,
  opts: { focus: Set<string> | null; hubs: Set<string>; matches: Set<string> | null }
): boolean {
  if (opts.focus) return opts.focus.has(node.id);
  if (opts.matches && opts.matches.has(node.id)) return true;
  if (k >= LABEL_ZOOM) return true;
  // Mid zoom: big nodes have room for a label.
  if (k >= 0.7 && node.radius * k >= 7) return true;
  return opts.hubs.has(node.id);
}

// ---------------------------------------------------------------------------------------------
// Canvas drawing

export interface DrawTheme {
  text: string;
  halo: string;
  edge: string;
  accent: string;
}

export interface DrawState {
  sim: Simulation;
  view: View;
  width: number;
  height: number;
  dpr: number;
  colorFor: (label: string) => string;
  theme: DrawTheme;
  hoveredId: string | null;
  selectedId: string | null;
  matches: Set<string> | null;
  hubs: Set<string>;
}

function truncate(s: string, max = 28): string {
  return s.length > max ? `${s.slice(0, max - 1)}…` : s;
}

export function drawNetwork(ctx: CanvasRenderingContext2D, st: DrawState): void {
  const { sim, view, dpr, theme } = st;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, st.width * dpr, st.height * dpr);
  ctx.setTransform(view.k * dpr, 0, 0, view.k * dpr, view.x * dpr, view.y * dpr);

  const focusId = st.hoveredId ?? st.selectedId;
  const focus = focusSet(sim, focusId);
  const px = 1 / view.k; // one screen pixel in world units

  // Edges: one batched path for the background, then the focused node's edges on top.
  ctx.globalAlpha = focus ? 0.06 : st.matches ? 0.12 : 0.28;
  ctx.strokeStyle = theme.edge;
  ctx.lineWidth = px;
  ctx.beginPath();
  const focused: SimLink[] = [];
  for (const l of sim.links) {
    const s = sim.nodes[l.s];
    const t = sim.nodes[l.t];
    if (focusId && (s.id === focusId || t.id === focusId)) {
      focused.push(l);
      continue;
    }
    ctx.moveTo(s.x, s.y);
    ctx.lineTo(t.x, t.y);
  }
  ctx.stroke();

  if (focused.length > 0) {
    ctx.globalAlpha = 0.85;
    ctx.strokeStyle = theme.accent;
    ctx.fillStyle = theme.accent;
    ctx.lineWidth = 1.6 * px;
    for (const l of focused) {
      const s = sim.nodes[l.s];
      const t = sim.nodes[l.t];
      ctx.beginPath();
      ctx.moveTo(s.x, s.y);
      ctx.lineTo(t.x, t.y);
      ctx.stroke();
      // Arrowhead at the target's rim, so direction (source → target) reads.
      const dx = t.x - s.x;
      const dy = t.y - s.y;
      const d = Math.sqrt(dx * dx + dy * dy) || 1;
      const ux = dx / d;
      const uy = dy / d;
      const tipX = t.x - ux * (t.radius + px);
      const tipY = t.y - uy * (t.radius + px);
      const a = 6 * px;
      ctx.beginPath();
      ctx.moveTo(tipX, tipY);
      ctx.lineTo(tipX - ux * a - uy * a * 0.5, tipY - uy * a + ux * a * 0.5);
      ctx.lineTo(tipX - ux * a + uy * a * 0.5, tipY - uy * a - ux * a * 0.5);
      ctx.closePath();
      ctx.fill();
    }
  }

  // Nodes.
  for (const n of sim.nodes) {
    const dim = (focus && !focus.has(n.id)) || (!focus && st.matches && !st.matches.has(n.id));
    ctx.globalAlpha = dim ? 0.14 : 1;
    ctx.fillStyle = st.colorFor(n.label);
    ctx.beginPath();
    ctx.arc(n.x, n.y, n.radius, 0, Math.PI * 2);
    ctx.fill();
    if (n.id === st.selectedId || (st.matches && st.matches.has(n.id))) {
      ctx.globalAlpha = 1;
      ctx.strokeStyle = n.id === st.selectedId ? theme.text : theme.accent;
      ctx.lineWidth = 2 * px;
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.radius + 2.5 * px, 0, Math.PI * 2);
      ctx.stroke();
    }
  }

  // Labels, in screen-constant size, with a halo so they read over edges.
  ctx.globalAlpha = 1;
  ctx.font = `500 ${11 * px}px system-ui, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.lineJoin = "round";
  ctx.lineWidth = 3 * px;
  ctx.strokeStyle = theme.halo;
  ctx.fillStyle = theme.text;
  const opts = { focus, hubs: st.hubs, matches: st.matches };
  for (const l of placeLabels(sim.nodes, view, st.width, st.height, focusId, opts)) {
    ctx.strokeText(l.text, l.x, l.y);
    ctx.fillText(l.text, l.x, l.y);
  }
}

export interface PlacedLabel {
  id: string;
  text: string;
  x: number;
  y: number;
}

const LABEL_CHAR_PX = 6.2;
const LABEL_HEIGHT_PX = 13;
const LABEL_GRID_PX = 120;

/**
 * Which labels to draw, and where (world coords, text centred under the node). Labels that pass
 * shouldShowLabel are placed greedily — focused node first, then by degree — and one that would
 * overlap an already-placed label, or sits off screen, is skipped. Widths are estimated from the
 * character count so placement is pure (no measureText).
 */
export function placeLabels(
  nodes: SimNode[],
  view: View,
  width: number,
  height: number,
  focusId: string | null,
  opts: { focus: Set<string> | null; hubs: Set<string>; matches: Set<string> | null }
): PlacedLabel[] {
  const candidates = nodes.filter((n) => shouldShowLabel(n, view.k, opts));
  candidates.sort(
    (a, b) =>
      Number(b.id === focusId) - Number(a.id === focusId) ||
      b.degree - a.degree ||
      a.id.localeCompare(b.id)
  );
  const grid = new Map<string, Array<[number, number, number, number]>>();
  const placed: PlacedLabel[] = [];
  for (const n of candidates) {
    const text = truncate(n.name);
    const w = text.length * LABEL_CHAR_PX;
    // Screen-space box of the label.
    const cx = n.x * view.k + view.x;
    const top = (n.y + n.radius) * view.k + view.y + 2;
    const box: [number, number, number, number] = [cx - w / 2, top, cx + w / 2, top + LABEL_HEIGHT_PX];
    if (box[2] < 0 || box[0] > width || box[3] < 0 || box[1] > height) continue;
    const gx0 = Math.floor(box[0] / LABEL_GRID_PX);
    const gx1 = Math.floor(box[2] / LABEL_GRID_PX);
    const gy0 = Math.floor(box[1] / LABEL_GRID_PX);
    const gy1 = Math.floor(box[3] / LABEL_GRID_PX);
    let clash = false;
    for (let gx = gx0; gx <= gx1 && !clash; gx++) {
      for (let gy = gy0; gy <= gy1 && !clash; gy++) {
        for (const o of grid.get(`${gx},${gy}`) ?? []) {
          if (box[0] < o[2] && box[2] > o[0] && box[1] < o[3] && box[3] > o[1]) {
            clash = true;
            break;
          }
        }
      }
    }
    if (clash) continue;
    for (let gx = gx0; gx <= gx1; gx++) {
      for (let gy = gy0; gy <= gy1; gy++) {
        const key = `${gx},${gy}`;
        const cell = grid.get(key);
        if (cell) cell.push(box);
        else grid.set(key, [box]);
      }
    }
    placed.push({ id: n.id, text, x: n.x, y: n.y + n.radius + 2 / view.k });
  }
  return placed;
}
