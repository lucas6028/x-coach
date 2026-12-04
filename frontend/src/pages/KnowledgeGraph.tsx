import { useCallback, useEffect, useMemo, useState } from "react";
import { MagnifyingGlass, WarningCircle, X } from "@phosphor-icons/react";
import AppLayout from "../components/AppLayout";
import KnowledgeNetwork from "../components/KnowledgeNetwork";
import { api, type FullGraphEdge, type FullGraphNode, type FullGraphResponse } from "../api";
import { useI18n, type TFunc } from "../lib/i18n";

// One page to explore the WHOLE knowledge graph (2000+ nodes, 3000+ edges) as a network: every
// node and edge in the current movement scope drawn as one force-directed graph
// (components/KnowledgeNetwork.tsx), with a details panel for the selected node. Everything the
// per-fault 1-hop widgets (KnowledgeGraphWidget) never show, from GET /api/knowledge/full. The
// whole graph is fetched ONCE, unfiltered; the movement filter is applied client-side.
//
// Search HIGHLIGHTS matches in place rather than filtering (a network of only the matches would
// have no edges left to show); Enter jumps to the first match.

type Status = "loading" | "ready" | "error";

// One colour per KG label — covers all 8 schema labels. `cause`/`risk`/`cue`/`evidence` reuse the
// exact hexes KnowledgeGraphWidget uses for the same concepts so the two views read consistently;
// the other four labels (never shown there) get their own.
const LABEL_COLOR: Record<string, string> = {
  Fault: "#f5b945",
  EvidenceSignal: "#94a3b8",
  Cause: "#0f758a",
  Risk: "#ef4444",
  Cue: "#42d159",
  Phase: "#8b5cf6",
  Action: "#f97316",
  QualityDimension: "#3b82f6",
};
const DEFAULT_LABEL_COLOR = "#64748b";
const labelColor = (label: string) => LABEL_COLOR[label] ?? DEFAULT_LABEL_COLOR;

function Legend({ t }: { t: TFunc }) {
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5">
      <span className="text-[11px] font-semibold uppercase tracking-wide text-faint">
        {t("kg.legendTitle")}
      </span>
      {Object.entries(LABEL_COLOR).map(([label, color]) => (
        <span key={label} className="flex items-center gap-1.5 text-[11px] text-muted">
          <span className="h-2 w-2 rounded-full" style={{ backgroundColor: color }} />
          {label}
        </span>
      ))}
    </div>
  );
}

/** Details for the node selected in the network: its attributes and every edge it has in view. */
function NodeDetails({
  node,
  edges,
  nameOf,
  onPick,
  onClose,
  t,
}: {
  node: FullGraphNode;
  edges: FullGraphEdge[];
  nameOf: (id: string) => string;
  onPick: (id: string) => void;
  onClose: () => void;
  t: TFunc;
}) {
  const outgoing = edges.filter((e) => e.source === node.node_id);
  const incoming = edges.filter((e) => e.target === node.node_id);
  const row = (e: FullGraphEdge, otherId: string, dir: "out" | "in") => (
    <li key={`${dir}-${e.source}-${e.relation}-${e.target}`}>
      <button
        type="button"
        onClick={() => onPick(otherId)}
        className="w-full rounded-lg px-2 py-1.5 text-left transition-colors hover:bg-content/[0.05]"
      >
        <span className="block font-mono text-[10px] uppercase tracking-wide text-faint">
          {dir === "out" ? `${e.relation} →` : `← ${e.relation}`}
        </span>
        <span className="block text-[13px] text-content">{nameOf(otherId)}</span>
      </button>
    </li>
  );
  return (
    <aside
      aria-label={t("kg.detailsTitle")}
      className="flex max-h-full min-h-0 flex-col rounded-2xl border border-border-dark bg-surface p-4"
    >
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <h2 className="font-display text-base font-semibold text-content">{node.name}</h2>
          <p className="mt-0.5 break-all font-mono text-[11px] text-faint">{node.node_id}</p>
        </div>
        <button
          type="button"
          aria-label={t("kg.closeDetails")}
          onClick={onClose}
          className="rounded-full p-1 text-muted transition-colors hover:text-content"
        >
          <X size={14} />
        </button>
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-2 text-[12px] text-muted">
        <span
          className="rounded-full px-2 py-0.5 text-[11px] font-medium text-white"
          style={{ backgroundColor: labelColor(node.label) }}
        >
          {node.label}
        </span>
        <span>{node.movement}</span>
        <span>· {t("kg.connections", { count: outgoing.length + incoming.length })}</span>
      </div>
      <div className="mt-3 min-h-0 flex-1 overflow-y-auto">
        {outgoing.length + incoming.length === 0 ? (
          <p className="text-[13px] text-muted">{t("kg.noConnections")}</p>
        ) : (
          <ul className="flex flex-col gap-0.5">
            {outgoing.map((e) => row(e, e.target, "out"))}
            {incoming.map((e) => row(e, e.source, "in"))}
          </ul>
        )}
      </div>
    </aside>
  );
}

export default function KnowledgeGraph() {
  const { t } = useI18n();

  const [data, setData] = useState<FullGraphResponse | null>(null);
  const [status, setStatus] = useState<Status>("loading");

  const [movement, setMovement] = useState("all");
  const [search, setSearch] = useState("");
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const load = useCallback(() => {
    setStatus("loading");
    api
      .fullGraph()
      .then((res) => {
        setData(res);
        setStatus("ready");
      })
      .catch(() => setStatus("error"));
  }, []);

  useEffect(() => load(), [load]);

  // Movement scope mirrors the backend's dump_full_graph(movement=...) semantics: the nodes
  // tagged with that movement PLUS any `shared` node one hop away from them. Plain equality
  // would silently drop most of a movement's cause/cue/risk chains (they live on shared nodes).
  const movementScope = useMemo(() => {
    if (!data || movement === "all") return null;
    const scoped = new Set(data.nodes.filter((n) => n.movement === movement).map((n) => n.node_id));
    if (movement === "shared") return scoped;
    const sharedIds = new Set(
      data.nodes.filter((n) => n.movement === "shared").map((n) => n.node_id)
    );
    for (const e of data.edges) {
      if (scoped.has(e.source) && sharedIds.has(e.target)) scoped.add(e.target);
      else if (scoped.has(e.target) && sharedIds.has(e.source)) scoped.add(e.source);
    }
    return scoped;
  }, [data, movement]);

  const nodes = useMemo(() => {
    if (!data) return [];
    return movementScope ? data.nodes.filter((n) => movementScope.has(n.node_id)) : data.nodes;
  }, [data, movementScope]);

  const edges = useMemo(() => {
    if (!data) return [];
    if (!movementScope) return data.edges;
    return data.edges.filter((e) => movementScope.has(e.source) && movementScope.has(e.target));
  }, [data, movementScope]);

  const query = search.trim().toLowerCase();
  const matchList = useMemo(
    () =>
      query
        ? nodes.filter(
            (n) => n.node_id.toLowerCase().includes(query) || n.name.toLowerCase().includes(query)
          )
        : [],
    [nodes, query]
  );
  const searchMatches = useMemo(
    () => (query ? new Set(matchList.map((n) => n.node_id)) : null),
    [query, matchList]
  );

  const nodeById = useMemo(
    () => new Map((data?.nodes ?? []).map((n) => [n.node_id, n])),
    [data]
  );
  // A movement change can drop the selected node from view; treat it as deselected.
  const selectedNode =
    selectedId && (!movementScope || movementScope.has(selectedId))
      ? nodeById.get(selectedId) ?? null
      : null;
  const nameOf = useCallback((id: string) => nodeById.get(id)?.name ?? id, [nodeById]);

  const movementOptions = useMemo(
    () => (data ? Object.keys(data.counts.movements).sort((a, b) => a.localeCompare(b)) : []),
    [data]
  );

  return (
    <AppLayout>
      <div className="flex flex-1 min-h-0 flex-col overflow-y-auto">
        {/* flex-1 down the chain: the network fills whatever height is left under the filters
            (scrolling only below its min height), never a fixed vh that overflows the shell. */}
        <main className="mx-auto flex w-full max-w-6xl flex-1 flex-col px-4 py-8 lg:px-6 lg:py-12">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
              <h1 className="font-display text-2xl font-bold text-content">{t("kg.pageTitle")}</h1>
              <p className="mt-1.5 max-w-xl text-sm leading-relaxed text-muted">
                {t("kg.pageSubtitle")}
              </p>
            </div>
            {data && (
              <div className="flex flex-wrap gap-4 text-xs font-medium text-muted">
                <span>{t("kg.nodesShown", { shown: nodes.length, total: data.total.nodes })}</span>
                <span>{t("kg.edgesShown", { shown: edges.length, total: data.total.edges })}</span>
              </div>
            )}
          </div>

          {status === "loading" && (
            <div
              role="status"
              className="mt-8 flex flex-col items-center gap-3 rounded-2xl border border-border-dark bg-surface px-6 py-14 text-center"
            >
              <p className="text-sm text-muted">{t("kg.pageLoading")}</p>
            </div>
          )}

          {status === "error" && (
            <div className="mt-8 flex flex-col items-center gap-3 rounded-2xl border border-border-dark bg-surface px-6 py-14 text-center">
              <WarningCircle size={22} className="text-danger" weight="duotone" />
              <p className="text-sm text-muted">{t("kg.pageError")}</p>
              <button
                type="button"
                onClick={load}
                className="mt-1 rounded-full border border-border-dark px-4 py-1.5 text-xs font-medium text-content transition-colors hover:border-primary/40 active:scale-[0.98]"
              >
                {t("kg.pageRetry")}
              </button>
            </div>
          )}

          {status === "ready" && data && (
            <>
              <div className="mt-6 flex flex-wrap items-center gap-3">
                <div className="relative sm:w-[260px]">
                  <MagnifyingGlass
                    size={15}
                    className="pointer-events-none absolute left-4 top-1/2 -translate-y-1/2 text-faint"
                  />
                  <input
                    type="search"
                    aria-label={t("kg.searchPlaceholder")}
                    placeholder={t("kg.searchPlaceholder")}
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                    onKeyDown={(e) => {
                      // Enter jumps to the first match in the network.
                      if (e.key === "Enter" && matchList.length > 0) {
                        setSelectedId(matchList[0].node_id);
                      }
                    }}
                    className="glass-control h-[40px] w-full rounded-full pl-10 pr-4 text-[13px] font-medium text-content outline-none transition-colors placeholder:font-normal placeholder:text-faint hover:border-primary/40 focus:border-primary/40 [&::-webkit-search-cancel-button]:appearance-none"
                  />
                </div>

                <label className="flex items-center gap-2 text-xs font-medium text-muted">
                  {t("kg.filterMovement")}
                  <select
                    value={movement}
                    onChange={(e) => setMovement(e.target.value)}
                    className="glass-control h-[36px] rounded-full px-3 text-[13px] text-content outline-none"
                  >
                    <option value="all">{t("kg.allMovements")}</option>
                    {movementOptions.map((m) => (
                      <option key={m} value={m}>
                        {m}
                      </option>
                    ))}
                  </select>
                </label>

                {query && (
                  <span className="text-xs text-muted">
                    {t("kg.searchMatches", { count: matchList.length })}
                  </span>
                )}
              </div>

              <div className="mt-4 flex min-h-[440px] flex-1 flex-col gap-3">
                <div className="flex min-h-0 flex-1 flex-col gap-3 lg:flex-row">
                  <div className="min-h-0 min-w-0 flex-1">
                    <KnowledgeNetwork
                      nodes={nodes}
                      edges={edges}
                      colorFor={labelColor}
                      selectedId={selectedNode?.node_id ?? null}
                      onSelect={setSelectedId}
                      matches={searchMatches}
                      t={t}
                    />
                  </div>
                  {selectedNode && (
                    <div className="max-h-[40%] min-h-0 lg:max-h-none lg:w-72 lg:shrink-0">
                      <NodeDetails
                        node={selectedNode}
                        edges={edges}
                        nameOf={nameOf}
                        onPick={setSelectedId}
                        onClose={() => setSelectedId(null)}
                        t={t}
                      />
                    </div>
                  )}
                </div>
                <Legend t={t} />
              </div>
            </>
          )}
        </main>
      </div>
    </AppLayout>
  );
}
