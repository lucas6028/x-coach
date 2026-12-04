import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { renderWithProviders } from "./renderWithProviders";
import { api, type FullGraphResponse } from "../api";

import KnowledgeGraph from "../pages/KnowledgeGraph";
import { createSimulation, fitView } from "../lib/kgNetwork";

// A small, hand-built fixture: 6 nodes across 3 movements (Squat, Overhead Press, shared) and 4
// labels (Fault, Cause, Cue, Action), 5 edges across 4 relations — including one edge whose BOTH
// endpoints are Squat-scoped, so the movement filter has something non-trivial to keep.
const NODES: FullGraphResponse["nodes"] = [
  { node_id: "Squat:Knee Valgus", name: "Knee Valgus", label: "Fault", movement: "Squat" },
  { node_id: "Squat:Shallow Depth", name: "Shallow Depth", label: "Fault", movement: "Squat" },
  { node_id: "Weak Glutes", name: "Weak Glutes", label: "Cause", movement: "shared" },
  { node_id: "Drive Knees Out", name: "Drive Knees Out", label: "Cue", movement: "shared" },
  { node_id: "OverheadPress:Knee Valgus", name: "Knee Valgus", label: "Fault", movement: "Overhead Press" },
  { node_id: "Overhead Press", name: "Overhead Press", label: "Action", movement: "Overhead Press" },
];
const EDGES: FullGraphResponse["edges"] = [
  { source: "Squat:Knee Valgus", target: "Squat:Shallow Depth", relation: "AFFECTS_QUALITY" },
  { source: "Squat:Knee Valgus", target: "Weak Glutes", relation: "CAUSED_BY" },
  { source: "Squat:Knee Valgus", target: "Drive Knees Out", relation: "CORRECTED_BY" },
  { source: "OverheadPress:Knee Valgus", target: "Weak Glutes", relation: "CAUSED_BY" },
  { source: "Overhead Press", target: "OverheadPress:Knee Valgus", relation: "HAS_FAULT" },
];

function makeFixture(nodes = NODES, edges = EDGES): FullGraphResponse {
  const labels: Record<string, number> = {};
  const movements: Record<string, number> = {};
  for (const n of nodes) {
    labels[n.label] = (labels[n.label] ?? 0) + 1;
    movements[n.movement] = (movements[n.movement] ?? 0) + 1;
  }
  const relations: Record<string, number> = {};
  for (const e of edges) relations[e.relation] = (relations[e.relation] ?? 0) + 1;
  return {
    graph_file: "kg.graphml",
    movement: null,
    label: null,
    counts: { nodes: nodes.length, edges: edges.length, labels, relations, movements },
    total: { nodes: nodes.length, edges: edges.length },
    nodes,
    edges,
  };
}

beforeEach(() => {
  vi.spyOn(api, "fullGraph").mockResolvedValue(makeFixture());
});
afterEach(() => vi.clearAllMocks());


// Where a node is drawn before any simulation step: the component seeds the layout
// deterministically and auto-fits it to the canvas (800×600 fallback in jsdom, where the
// container has no size and requestAnimationFrame never fires — see setup.ts).
function screenPos(id: string, nodes = NODES, edges = EDGES) {
  const sim = createSimulation(nodes, edges);
  const v = fitView(sim.nodes, 800, 600);
  const n = sim.nodes[sim.index.get(id)!];
  return { clientX: n.x * v.k + v.x, clientY: n.y * v.k + v.y, pointerId: 1 };
}

async function renderReady() {
  const utils = renderWithProviders(<KnowledgeGraph />);
  await waitFor(() => expect(screen.getByText("6 / 6 nodes")).toBeInTheDocument());
  return utils;
}

const canvas = () => screen.getByRole("img", { name: /Knowledge graph network/ });
const details = () => within(screen.getByRole("complementary", { name: "Node details" }));
const noDetails = () =>
  expect(screen.queryByRole("complementary", { name: "Node details" })).not.toBeInTheDocument();

describe("KnowledgeGraph page", () => {
  it("draws the whole graph as one network with counts and a legend — no tables or chip filters", async () => {
    await renderReady();
    expect(screen.getByText("5 / 5 edges")).toBeInTheDocument();
    expect(canvas()).toHaveAccessibleName("Knowledge graph network with 6 nodes and 5 edges");
    expect(screen.getByText("Legend")).toBeInTheDocument();
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
    expect(screen.queryByRole("tab")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /^Fault \(/ })).not.toBeInTheDocument();
  });

  it("scopes the network by movement (tagged nodes + shared nodes one hop away)", async () => {
    await renderReady();
    await userEvent.selectOptions(screen.getByLabelText(/Movement/), "Squat");
    // The two Squat-tagged nodes PLUS the shared Cause/Cue nodes one hop away from them
    // (same scope rule as the backend's movement filter); the Overhead Press side is excluded
    // even though it also touches "Weak Glutes".
    expect(screen.getByText("4 / 6 nodes")).toBeInTheDocument();
    expect(screen.getByText("3 / 5 edges")).toBeInTheDocument();
    expect(canvas()).toHaveAccessibleName("Knowledge graph network with 4 nodes and 3 edges");

    // "shared" is a plain tag match.
    await userEvent.selectOptions(screen.getByLabelText(/Movement/), "shared");
    expect(screen.getByText("2 / 6 nodes")).toBeInTheDocument();
    expect(screen.getByText("0 / 5 edges")).toBeInTheDocument();
  });

  it("search highlights without filtering, counts matches, and Enter jumps to the first", async () => {
    await renderReady();
    await userEvent.type(screen.getByRole("searchbox"), "valgus");
    expect(screen.getByText("6 / 6 nodes")).toBeInTheDocument();
    expect(screen.getByText(/^2 matches/)).toBeInTheDocument();
    noDetails();

    await userEvent.type(screen.getByRole("searchbox"), "{Enter}");
    expect(details().getByText("Squat:Knee Valgus")).toBeInTheDocument();
  });

  it("Enter with an empty or matchless search does nothing", async () => {
    await renderReady();
    await userEvent.type(screen.getByRole("searchbox"), "{Enter}");
    await userEvent.type(screen.getByRole("searchbox"), "zzz{Enter}");
    expect(screen.getByText(/^0 matches/)).toBeInTheDocument();
    noDetails();
  });

  it("clicking a node on the canvas opens its details; neighbours are navigable; close and empty-space clear", async () => {
    await renderReady();
    const pos = screenPos("Squat:Knee Valgus");
    fireEvent.pointerDown(canvas(), pos);
    fireEvent.pointerUp(canvas(), pos);
    expect(details().getByRole("heading", { name: "Knee Valgus" })).toBeInTheDocument();
    expect(details().getByText("· 3 connections")).toBeInTheDocument();
    expect(details().getByText("CAUSED_BY →")).toBeInTheDocument();

    await userEvent.click(details().getByRole("button", { name: /Weak Glutes/ }));
    expect(details().getByRole("heading", { name: "Weak Glutes" })).toBeInTheDocument();
    // Incoming edges from both movements' Knee Valgus faults.
    expect(details().getAllByText("← CAUSED_BY")).toHaveLength(2);

    await userEvent.click(details().getByRole("button", { name: "Close details" }));
    noDetails();

    // Picking a neighbour re-centred the view; re-fit so `pos` is where the node is drawn again.
    // Then select once more and click empty space to clear.
    await userEvent.click(screen.getByRole("button", { name: "Fit the whole graph" }));
    fireEvent.pointerDown(canvas(), pos);
    fireEvent.pointerUp(canvas(), pos);
    expect(screen.getByRole("complementary", { name: "Node details" })).toBeInTheDocument();
    const empty = { clientX: 2, clientY: 2, pointerId: 1 };
    fireEvent.pointerDown(canvas(), empty);
    fireEvent.pointerUp(canvas(), empty);
    noDetails();
  });

  it("a node with no edges says so; a movement change that drops the selection closes details", async () => {
    vi.spyOn(api, "fullGraph").mockResolvedValue(
      makeFixture([...NODES, { node_id: "Lonely", name: "Lonely", label: "Cue", movement: "shared" }], EDGES)
    );
    renderWithProviders(<KnowledgeGraph />);
    await waitFor(() => expect(screen.getByText("7 / 7 nodes")).toBeInTheDocument());
    await userEvent.type(screen.getByRole("searchbox"), "lonely{Enter}");
    expect(details().getByText("No connections under the current filters.")).toBeInTheDocument();

    await userEvent.selectOptions(screen.getByLabelText(/Movement/), "Squat");
    noDetails();
  });

  it("hovering a node shows a tooltip; leaving the canvas hides it", async () => {
    await renderReady();
    fireEvent.pointerMove(canvas(), screenPos("Drive Knees Out"));
    expect(screen.getByText("Drive Knees Out")).toBeInTheDocument();
    expect(screen.getByText("Cue · 1 connections")).toBeInTheDocument();
    fireEvent.pointerMove(canvas(), screenPos("Drive Knees Out")); // same node: no flicker
    fireEvent.pointerLeave(canvas());
    expect(screen.queryByText("Drive Knees Out")).not.toBeInTheDocument();
  });

  it("dragging pans or moves a node instead of selecting; zoom controls and wheel redraw", async () => {
    await renderReady();
    const ctx = HTMLCanvasElement.prototype.getContext("2d") as unknown as {
      setTransform: ReturnType<typeof vi.fn>;
    };
    const draws = () => ctx.setTransform.mock.calls.length;

    // Drag a node: it moves, no selection.
    const pos = screenPos("Weak Glutes");
    fireEvent.pointerDown(canvas(), pos);
    fireEvent.pointerMove(canvas(), { ...pos, clientX: pos.clientX + 40 });
    fireEvent.pointerUp(canvas(), { ...pos, clientX: pos.clientX + 40 });
    noDetails();

    // Pan the background.
    let before = draws();
    fireEvent.pointerDown(canvas(), { clientX: 2, clientY: 2, pointerId: 2 });
    fireEvent.pointerMove(canvas(), { clientX: 60, clientY: 30, pointerId: 2 });
    fireEvent.pointerMove(canvas(), { clientX: 61, clientY: 30, pointerId: 3 }); // other pointer: hover path
    fireEvent.pointerCancel(canvas(), { clientX: 60, clientY: 30, pointerId: 2 });
    expect(draws()).toBeGreaterThan(before);
    noDetails();

    before = draws();
    await userEvent.click(screen.getByRole("button", { name: "Zoom in" }));
    await userEvent.click(screen.getByRole("button", { name: "Zoom out" }));
    await userEvent.click(screen.getByRole("button", { name: "Fit the whole graph" }));
    fireEvent.wheel(canvas(), { deltaY: -120, clientX: 100, clientY: 100 });
    expect(draws()).toBeGreaterThanOrEqual(before + 4);
  });

  it("shows an error state with a working retry", async () => {
    vi.spyOn(api, "fullGraph").mockRejectedValueOnce(new Error("offline"));
    renderWithProviders(<KnowledgeGraph />);
    expect(await screen.findByText(/Could not load the knowledge graph/)).toBeInTheDocument();

    vi.spyOn(api, "fullGraph").mockResolvedValue(makeFixture());
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    await waitFor(() => expect(screen.getByText("6 / 6 nodes")).toBeInTheDocument());
    expect(api.fullGraph).toHaveBeenCalled();
  });
});
