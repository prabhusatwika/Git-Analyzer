"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ZoomIn,
  ZoomOut,
  Maximize2,
  RotateCcw,
  Search,
  Filter,
  Layers,
  X,
} from "lucide-react";

import { ArchitectureSelect } from "../architecture-select";

import type {
  AggregatedFileEdgeSchema,
  DependencyNodeMetricSchema,
} from "@/lib/api/architecture";

interface InteractiveGraphCanvasProps {
  nodes: DependencyNodeMetricSchema[];
  edges: AggregatedFileEdgeSchema[];
  selectedNode: DependencyNodeMetricSchema | null;
  onSelectNode: (node: DependencyNodeMetricSchema | null) => void;
  circularEdges?: Set<string>;
}

interface LayoutNode {
  id: string;
  metric: DependencyNodeMetricSchema;
  x: number;
  y: number;
  radius: number;
  layer: string;
  color: string;
}

interface LayoutEdge {
  id: string;
  source: string;
  target: string;
  weight: number;
  symbols: string[];
  isCircular: boolean;
  sx: number;
  sy: number;
  tx: number;
  ty: number;
}

const LAYER_COLORS: Record<string, string> = {
  api: "#537A9C",
  routes: "#537A9C",
  endpoints: "#537A9C",
  services: "#477B60",
  service: "#477B60",
  business: "#477B60",
  models: "#8065A3",
  model: "#8065A3",
  database: "#8065A3",
  db: "#8065A3",
  core: "#A56E36",
  auth: "#B94D43",
  utils: "#65716D",
  common: "#65716D",
  frontend: "#A45F7B",
  ui: "#A45F7B",
  default: "#40583E",
};

function getLayerColor(layer?: string, filePath?: string): string {
  const normLayer = (layer ?? "").toLowerCase();
  for (const [key, color] of Object.entries(LAYER_COLORS)) {
    if (normLayer.includes(key)) return color;
  }
  const normPath = (filePath ?? "").toLowerCase();
  for (const [key, color] of Object.entries(LAYER_COLORS)) {
    if (normPath.includes(`/${key}/`) || normPath.startsWith(`${key}/`)) return color;
  }
  return LAYER_COLORS.default;
}

export function InteractiveGraphCanvas({
  nodes,
  edges,
  selectedNode,
  onSelectNode,
  circularEdges,
}: InteractiveGraphCanvasProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [scale, setScale] = useState(1);
  const [offset, setOffset] = useState({ x: 0, y: 0 });
  const [isDragging, setIsDragging] = useState(false);
  const [dragStart, setDragStart] = useState({ x: 0, y: 0 });
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedLayer, setSelectedLayer] = useState<string>("all");

  // Distinct layers for filtering
  const distinctLayers = useMemo(() => {
    const set = new Set<string>();
    nodes.forEach((n) => {
      if (n.layer) set.add(n.layer);
      else {
        const parts = n.file_path.split("/");
        set.add(parts.length > 1 ? parts[0] : "root");
      }
    });
    return Array.from(set).sort();
  }, [nodes]);

  // Compute deterministic layout
  const { layoutNodes, layoutEdges, bounds } = useMemo(() => {
    if (nodes.length === 0) {
      return { layoutNodes: [], layoutEdges: [], bounds: { minX: 0, maxX: 800, minY: 0, maxY: 600 } };
    }

    // Group nodes by layer or directory for layered layout
    const layerMap = new Map<string, DependencyNodeMetricSchema[]>();
    nodes.forEach((n) => {
      const lyr = n.layer || (n.file_path.includes("/") ? n.file_path.split("/")[0] : "root");
      if (!layerMap.has(lyr)) layerMap.set(lyr, []);
      layerMap.get(lyr)!.push(n);
    });

    const layersList = Array.from(layerMap.keys());
    const layerSpacingX = 280;
    const nodeSpacingY = 80;

    const nodeCoords = new Map<string, { x: number; y: number; color: string }>();
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;

    layersList.forEach((layerName, layerIdx) => {
      const layerNodes = layerMap.get(layerName)!;
      // Sort nodes in layer by in_degree descending
      layerNodes.sort((a, b) => (b.in_degree + b.out_degree) - (a.in_degree + a.out_degree));

      const x = 150 + layerIdx * layerSpacingX;
      layerNodes.forEach((node, nodeIdx) => {
        const y = 100 + nodeIdx * nodeSpacingY;
        const color = getLayerColor(node.layer, node.file_path);
        nodeCoords.set(node.file_path, { x, y, color });

        minX = Math.min(minX, x);
        maxX = Math.max(maxX, x);
        minY = Math.min(minY, y);
        maxY = Math.max(maxY, y);
      });
    });

    const lNodes: LayoutNode[] = nodes.map((n) => {
      const coord = nodeCoords.get(n.file_path) ?? { x: 200, y: 200, color: "#40583E" };
      return {
        id: n.file_path,
        metric: n,
        x: coord.x,
        y: coord.y,
        radius: Math.min(24, Math.max(14, 12 + Math.log2((n.in_degree || 0) + (n.out_degree || 0) + 1) * 3)),
        layer: n.layer || (n.file_path.includes("/") ? n.file_path.split("/")[0] : "root"),
        color: coord.color,
      };
    });

    const nodeLookup = new Map<string, LayoutNode>();
    lNodes.forEach((n) => nodeLookup.set(n.id, n));

    const lEdges: LayoutEdge[] = [];
    edges.forEach((e, idx) => {
      const src = nodeLookup.get(e.source_file);
      const tgt = nodeLookup.get(e.target);
      if (src && tgt) {
        const isCirc = !!circularEdges?.has(`${e.source_file}->${e.target}`);
        lEdges.push({
          id: `edge-${idx}-${e.source_file}-${e.target}`,
          source: e.source_file,
          target: e.target,
          weight: e.weight ?? 1,
          symbols: e.symbols ?? [],
          isCircular: isCirc,
          sx: src.x,
          sy: src.y,
          tx: tgt.x,
          ty: tgt.y,
        });
      }
    });

    return {
      layoutNodes: lNodes,
      layoutEdges: lEdges,
      bounds: {
        minX: Math.max(0, minX - 100),
        maxX: maxX + 250,
        minY: Math.max(0, minY - 100),
        maxY: maxY + 150,
      },
    };
  }, [nodes, edges, circularEdges]);

  // Handle pan & zoom
  const handleWheel = useCallback((e: React.WheelEvent) => {
    e.preventDefault();
    const zoomFactor = e.deltaY < 0 ? 1.15 : 0.85;
    setScale((prev) => Math.min(2.5, Math.max(0.2, prev * zoomFactor)));
  }, []);

  const handleMouseDown = useCallback((e: React.MouseEvent) => {
    if (e.button === 0) {
      setIsDragging(true);
      setDragStart({ x: e.clientX - offset.x, y: e.clientY - offset.y });
    }
  }, [offset]);

  const handleMouseMove = useCallback((e: React.MouseEvent) => {
    if (isDragging) {
      setOffset({
        x: e.clientX - dragStart.x,
        y: e.clientY - dragStart.y,
      });
    }
  }, [isDragging, dragStart]);

  const handleMouseUp = useCallback(() => {
    setIsDragging(false);
  }, []);

  const handleResetZoom = () => {
    setScale(1);
    setOffset({ x: 0, y: 0 });
  };

  const handleFitToView = () => {
    if (!containerRef.current) return;
    const width = containerRef.current.clientWidth;
    const height = containerRef.current.clientHeight;
    const graphWidth = bounds.maxX - bounds.minX || 800;
    const graphHeight = bounds.maxY - bounds.minY || 600;

    const scaleX = (width - 80) / graphWidth;
    const scaleY = (height - 80) / graphHeight;
    const newScale = Math.min(1.2, Math.max(0.25, Math.min(scaleX, scaleY)));

    setScale(newScale);
    setOffset({
      x: (width - graphWidth * newScale) / 2 - bounds.minX * newScale,
      y: (height - graphHeight * newScale) / 2 - bounds.minY * newScale,
    });
  };

  // Center once when nodes load
  useEffect(() => {
    if (nodes.length > 0) {
      handleFitToView();
    }
  }, [nodes.length]);

  // Selected node connectivity
  const connectedNodeIds = useMemo(() => {
    if (!selectedNode) return null;
    const set = new Set<string>();
    set.add(selectedNode.file_path);
    layoutEdges.forEach((e) => {
      if (e.source === selectedNode.file_path) set.add(e.target);
      if (e.target === selectedNode.file_path) set.add(e.source);
    });
    return set;
  }, [selectedNode, layoutEdges]);

  // Filtered nodes
  const filteredNodes = useMemo(() => {
    return layoutNodes.filter((n) => {
      if (selectedLayer !== "all" && n.layer !== selectedLayer) return false;
      if (searchQuery.trim()) {
        const q = searchQuery.trim().toLowerCase();
        return n.id.toLowerCase().includes(q) || n.layer.toLowerCase().includes(q);
      }
      return true;
    });
  }, [layoutNodes, selectedLayer, searchQuery]);

  const filteredNodeIds = useMemo(() => new Set(filteredNodes.map((n) => n.id)), [filteredNodes]);

  return (
    <div className="relative flex h-[620px] w-full flex-col rounded-[24px] border border-white/90 bg-white/65 shadow-[0_12px_36px_rgba(48,72,49,0.10)] backdrop-blur-xl">
      {/* Top Toolbar */}
      <div className="relative z-20 flex flex-wrap items-center justify-between gap-2 rounded-t-[24px] border-b border-[#CDD9C5] bg-gradient-to-r from-[#D2E1C8]/95 via-[#EAF0E4]/90 to-[#F1EBDD]/90 px-4 py-3 backdrop-blur-xl">
        {/* Search & Filter */}
        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search className="absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-[#526B50]" />
            <input
              type="text"
              aria-label="Search file nodes"
              placeholder="Search files..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="h-10 w-44 rounded-xl border border-[#71866A] bg-[#FFFEFA] pl-8 pr-8 text-sm text-[#304831] placeholder:text-[#526B50] focus:border-[#40583E] focus:outline-none sm:w-60"
            />
            {searchQuery && (
              <button
                onClick={() => setSearchQuery("")}
                className="absolute right-2 top-1/2 -translate-y-1/2 text-[#657B5D] hover:text-[#304831]"
              >
                <X className="size-3" />
              </button>
            )}
          </div>

          {distinctLayers.length > 0 && (
            <div className="flex items-center gap-1.5 text-xs text-[#526B50]">
              <Filter className="size-3.5" />
              <ArchitectureSelect
                ariaLabel="Filter by layer"
                value={selectedLayer}
                onChange={setSelectedLayer}
                className="max-w-[220px]"
                options={[
                  { value: "all", label: `All Layers (${distinctLayers.length})` },
                  ...distinctLayers.map((lyr) => ({ value: lyr, label: lyr })),
                ]}
              />
            </div>
          )}
        </div>

        {/* Zoom & View Controls */}
        <div className="flex items-center gap-1.5">
          <button
            onClick={() => setScale((s) => Math.min(2.5, s * 1.2))}
            title="Zoom In"
            className="flex size-9 items-center justify-center rounded-xl border border-white/80 bg-white/70 text-[#40583E] shadow-sm transition-colors hover:bg-[#40583E] hover:text-white focus-visible:outline-2 focus-visible:outline-[#40583E]"
          >
            <ZoomIn className="size-3.5" />
          </button>
          <button
            onClick={() => setScale((s) => Math.max(0.2, s * 0.8))}
            title="Zoom Out"
            className="flex size-9 items-center justify-center rounded-xl border border-white/80 bg-white/70 text-[#40583E] shadow-sm transition-colors hover:bg-[#40583E] hover:text-white focus-visible:outline-2 focus-visible:outline-[#40583E]"
          >
            <ZoomOut className="size-3.5" />
          </button>
          <button
            onClick={handleFitToView}
            title="Fit to View"
            className="flex size-9 items-center justify-center rounded-xl border border-white/80 bg-white/70 text-[#40583E] shadow-sm transition-colors hover:bg-[#40583E] hover:text-white focus-visible:outline-2 focus-visible:outline-[#40583E]"
          >
            <Maximize2 className="size-3.5" />
          </button>
          <button
            onClick={handleResetZoom}
            title="Reset"
            className="flex size-9 items-center justify-center rounded-xl border border-white/80 bg-white/70 text-[#40583E] shadow-sm transition-colors hover:bg-[#40583E] hover:text-white focus-visible:outline-2 focus-visible:outline-[#40583E]"
          >
            <RotateCcw className="size-3.5" />
          </button>
          <span className="ml-1 text-[11px] font-mono font-medium text-[#526B50]">
            {Math.round(scale * 100)}%
          </span>
        </div>
      </div>

      {/* SVG Canvas */}
      <div
        ref={containerRef}
        onWheel={handleWheel}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
        className={`relative min-h-0 flex-1 ${isDragging ? "cursor-grabbing" : "cursor-grab"} select-none overflow-hidden rounded-b-[24px] bg-[#FAF9F5]`}
        style={{ backgroundImage: "radial-gradient(circle, #A9B99C80 1px, transparent 1px), linear-gradient(135deg, #FBFAF5, #EAF0E4)", backgroundSize: "18px 18px, 100% 100%" }}
      >
        <svg className="size-full">
          <defs>
            {/* Arrowhead marker for normal edges */}
            <marker
              id="arrow-normal"
              viewBox="0 0 10 10"
              refX="18"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 9 5 L 0 9 z" fill="#84967D" />
            </marker>
            {/* Arrowhead marker for circular/cyclic edges */}
            <marker
              id="arrow-circular"
              viewBox="0 0 10 10"
              refX="18"
              refY="5"
              markerWidth="7"
              markerHeight="7"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 9 5 L 0 9 z" fill="#B94D43" />
            </marker>
            {/* Arrowhead marker for active/selected edges */}
            <marker
              id="arrow-active"
              viewBox="0 0 10 10"
              refX="18"
              refY="5"
              markerWidth="7"
              markerHeight="7"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 9 5 L 0 9 z" fill="#40583E" />
            </marker>
          </defs>

          <g transform={`translate(${offset.x}, ${offset.y}) scale(${scale})`}>
            {/* Render Edges */}
            {layoutEdges.map((edge) => {
              const isRelevant =
                filteredNodeIds.has(edge.source) && filteredNodeIds.has(edge.target);
              if (!isRelevant) return null;

              const isEdgeActive =
                selectedNode &&
                (edge.source === selectedNode.file_path || edge.target === selectedNode.file_path);
              const isDimmed = selectedNode && !isEdgeActive;

              const strokeColor = edge.isCircular
                ? "#B94D43"
                : isEdgeActive
                ? "#40583E"
                : "#A5B49D";
              const strokeWidth = isEdgeActive ? 2.5 : edge.isCircular ? 2 : Math.min(3, 1 + edge.weight * 0.4);
              const marker = edge.isCircular
                ? "url(#arrow-circular)"
                : isEdgeActive
                ? "url(#arrow-active)"
                : "url(#arrow-normal)";

              // Draw curved cubic bezier or quadratic bezier
              const dx = edge.tx - edge.sx;
              const dy = edge.ty - edge.sy;
              const cx = edge.sx + dx * 0.5;
              const cy = edge.sy + dy * 0.5 - (dx > 0 ? 12 : -12);

              return (
                <path
                  key={edge.id}
                  d={`M ${edge.sx} ${edge.sy} Q ${cx} ${cy} ${edge.tx} ${edge.ty}`}
                  fill="none"
                  stroke={strokeColor}
                  strokeWidth={strokeWidth}
                  strokeDasharray={edge.isCircular ? "4 3" : undefined}
                  markerEnd={marker}
                  opacity={isDimmed ? 0.15 : 0.85}
                  className="transition-opacity duration-200"
                />
              );
            })}

            {/* Render Nodes */}
            {layoutNodes.map((node) => {
              const isVisible = filteredNodeIds.has(node.id);
              if (!isVisible) return null;

              const isSelected = selectedNode?.file_path === node.id;
              const isConnected = connectedNodeIds ? connectedNodeIds.has(node.id) : true;
              const isDimmed = selectedNode && !isConnected;

              const shortName = node.id.split("/").pop() ?? node.id;
              const dirName = node.id.includes("/") ? node.id.split("/").slice(0, -1).join("/") : "";

              return (
                <g
                  key={node.id}
                  transform={`translate(${node.x}, ${node.y})`}
                  onClick={(e) => {
                    e.stopPropagation();
                    onSelectNode(isSelected ? null : node.metric);
                  }}
                  role="button"
                  tabIndex={0}
                  aria-label={`Inspect ${node.id}`}
                  onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onSelectNode(isSelected ? null : node.metric); } }}
                  className="cursor-pointer outline-none focus-visible:opacity-80"
                  opacity={isDimmed ? 0.25 : 1}
                >
                  {/* Selection Glow / Pulse */}
                  {isSelected && (
                    <circle
                      r={node.radius + 8}
                      fill="none"
                      stroke="#40583E"
                      strokeWidth="3"
                      strokeDasharray="4 3"
                      opacity="0.8"
                    />
                  )}

                  {/* Node Circle */}
                  <circle
                    r={node.radius}
                    fill={node.color}
                    style={{ filter: "drop-shadow(0px 3px 4px rgba(48,72,49,0.20))" }}
                    stroke={isSelected ? "#304831" : "#FFFFFF"}
                    strokeWidth={isSelected ? 2.5 : 2}
                    className="shadow-sm transition-colors hover:brightness-110"
                  />

                  {/* In/Out degree indicator pill inside circle */}
                  <text
                    textAnchor="middle"
                    dy=".3em"
                    fill="#FFFFFF"
                    fontSize={Math.max(9, node.radius * 0.65)}
                    fontWeight="600"
                    fontFamily="monospace"
                  >
                    {node.metric.in_degree}
                  </text>

                  {/* Node Text Label (File Name) */}
                  <g transform={`translate(${node.radius + 6}, 3)`}>
                    <rect
                      x={-2}
                      y={-16}
                      width={Math.max(60, Math.max(shortName.length * 7.5, dirName.length * 6.5) + 14)}
                      height={dirName ? 34 : 24}
                      rx="7"
                      fill="#FFFEFA"
                      fillOpacity="0.96"
                      stroke="#CDD9C5"
                      strokeWidth="1"
                    />
                    <text
                      x="3"
                      y="0"
                      fontSize="12"
                      fontWeight="600"
                      fill="#304831"
                      className="select-none font-mono"
                    >
                      {shortName}
                    </text>
                    {dirName && (
                      <text
                        x="3"
                        y="13"
                        fontSize="10"
                        fill="#526B50"
                        className="select-none font-mono"
                      >
                        {dirName}
                      </text>
                    )}
                  </g>
                </g>
              );
            })}
          </g>
        </svg>

        {filteredNodes.length === 0 && (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center p-8 text-center">
            <div className="rounded-2xl border border-white/90 bg-white/85 p-6 shadow-sm backdrop-blur-md">
              <p className="text-base font-semibold text-[#304831]">{nodes.length ? "No matching files" : "No files to display"}</p>
              <p className="mt-2 text-sm text-[#526B50]">{nodes.length ? "Try another search or layer filter." : "No dependency nodes were returned for this repository."}</p>
            </div>
          </div>
        )}

        {/* Floating Legend */}
        <div className="pointer-events-none absolute bottom-3 left-3 right-3 flex flex-wrap items-center gap-x-3 gap-y-1 rounded-xl border border-white/90 bg-[#FFFEFA]/90 px-3 py-2 text-xs shadow-sm backdrop-blur-md">
          <div className="flex items-center gap-1.5 font-medium text-[#304831]">
            <Layers className="size-3 text-[#40583E]" />
            <span>Layers:</span>
          </div>
          {Object.entries({ API: LAYER_COLORS.api, Services: LAYER_COLORS.services, Models: LAYER_COLORS.models, Core: LAYER_COLORS.core, Auth: LAYER_COLORS.auth, Utils: LAYER_COLORS.utils, UI: LAYER_COLORS.ui, Other: LAYER_COLORS.default }).map(([key, color]) => (
            <div key={key} className="flex items-center gap-1 text-[#526B50]">
              <span className="size-2 rounded-full" style={{ backgroundColor: color }} />
              <span className="capitalize">{key}</span>
            </div>
          ))}
          <div className="flex items-center gap-1 text-[#B94D43]">
            <span className="size-2 rounded-full bg-[#B94D43]" />
            <span>Circular/Cycle</span>
          </div>
        </div>

        {/* Graph Quick Stats Badge */}
        <div className="pointer-events-none absolute right-3 top-3 flex items-center gap-3 rounded-xl border border-white/30 bg-[#40583E]/95 px-3 py-2 text-xs text-[#EAF0E4] shadow-md backdrop-blur-md">
          <span>
            <strong className="font-semibold text-white">{filteredNodes.length}</strong> nodes
          </span>
          <span className="text-[#CDD9C5]">|</span>
          <span>
            <strong className="font-semibold text-white">{layoutEdges.filter((edge) => filteredNodeIds.has(edge.source) && filteredNodeIds.has(edge.target)).length}</strong> edges
          </span>
        </div>
      </div>
    </div>
  );
}
