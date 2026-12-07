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
  api: "#3B82F6",
  routes: "#3B82F6",
  endpoints: "#3B82F6",
  services: "#10B981",
  service: "#10B981",
  business: "#10B981",
  models: "#8B5CF6",
  model: "#8B5CF6",
  database: "#8B5CF6",
  db: "#8B5CF6",
  core: "#F59E0B",
  auth: "#EF4444",
  utils: "#6B7280",
  common: "#6B7280",
  frontend: "#EC4899",
  ui: "#EC4899",
  default: "#52634D",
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
        if (parts.length > 1) set.add(parts[0]);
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
      const coord = nodeCoords.get(n.file_path) ?? { x: 200, y: 200, color: "#52634D" };
      return {
        id: n.file_path,
        metric: n,
        x: coord.x,
        y: coord.y,
        radius: Math.min(24, Math.max(14, 12 + Math.log2((n.in_degree || 0) + (n.out_degree || 0) + 1) * 3)),
        layer: n.layer || "default",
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
        const q = searchQuery.toLowerCase();
        return n.id.toLowerCase().includes(q) || n.layer.toLowerCase().includes(q);
      }
      return true;
    });
  }, [layoutNodes, selectedLayer, searchQuery]);

  const filteredNodeIds = useMemo(() => new Set(filteredNodes.map((n) => n.id)), [filteredNodes]);

  return (
    <div className="relative flex h-[620px] w-full flex-col overflow-hidden rounded-xl border border-[#DEDCD1] bg-[#FFFEFA] shadow-sm">
      {/* Top Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#DEDCD1] bg-[#F4F2E9]/70 px-4 py-2.5 backdrop-blur-sm">
        {/* Search & Filter */}
        <div className="flex items-center gap-2">
          <div className="relative">
            <Search className="absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-[#777B72]" />
            <input
              type="text"
              placeholder="Search file node..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="h-8 w-44 rounded-lg border border-[#DEDCD1] bg-white pl-8 pr-2.5 text-xs text-[#303A32] placeholder:text-[#92958A] focus:border-[#52634D] focus:outline-none sm:w-60"
            />
            {searchQuery && (
              <button
                onClick={() => setSearchQuery("")}
                className="absolute right-2 top-1/2 -translate-y-1/2 text-[#92958A] hover:text-[#303A32]"
              >
                <X className="size-3" />
              </button>
            )}
          </div>

          {distinctLayers.length > 0 && (
            <div className="flex items-center gap-1.5 text-xs text-[#777B72]">
              <Filter className="size-3.5" />
              <select
                value={selectedLayer}
                onChange={(e) => setSelectedLayer(e.target.value)}
                className="h-8 rounded-lg border border-[#DEDCD1] bg-white px-2 py-1 text-xs text-[#303A32] focus:border-[#52634D] focus:outline-none"
              >
                <option value="all">All Layers ({distinctLayers.length})</option>
                {distinctLayers.map((lyr) => (
                  <option key={lyr} value={lyr}>
                    {lyr}
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>

        {/* Zoom & View Controls */}
        <div className="flex items-center gap-1.5">
          <button
            onClick={() => setScale((s) => Math.min(2.5, s * 1.2))}
            title="Zoom In"
            className="flex size-7 items-center justify-center rounded-lg border border-[#DEDCD1] bg-white text-[#52634D] shadow-xs hover:bg-[#E8E8DC]"
          >
            <ZoomIn className="size-3.5" />
          </button>
          <button
            onClick={() => setScale((s) => Math.max(0.2, s * 0.8))}
            title="Zoom Out"
            className="flex size-7 items-center justify-center rounded-lg border border-[#DEDCD1] bg-white text-[#52634D] shadow-xs hover:bg-[#E8E8DC]"
          >
            <ZoomOut className="size-3.5" />
          </button>
          <button
            onClick={handleFitToView}
            title="Fit to View"
            className="flex size-7 items-center justify-center rounded-lg border border-[#DEDCD1] bg-white text-[#52634D] shadow-xs hover:bg-[#E8E8DC]"
          >
            <Maximize2 className="size-3.5" />
          </button>
          <button
            onClick={handleResetZoom}
            title="Reset"
            className="flex size-7 items-center justify-center rounded-lg border border-[#DEDCD1] bg-white text-[#52634D] shadow-xs hover:bg-[#E8E8DC]"
          >
            <RotateCcw className="size-3.5" />
          </button>
          <span className="ml-1 text-[11px] font-mono font-medium text-[#777B72]">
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
        className={`relative flex-1 cursor-${isDragging ? "grabbing" : "grab"} select-none overflow-hidden bg-[#FAF9F5]`}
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
              <path d="M 0 1 L 9 5 L 0 9 z" fill="#A5A69C" />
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
              <path d="M 0 1 L 9 5 L 0 9 z" fill="#EF4444" />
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
              <path d="M 0 1 L 9 5 L 0 9 z" fill="#52634D" />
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
                ? "#EF4444"
                : isEdgeActive
                ? "#52634D"
                : "#C8C6BA";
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
                  className="cursor-pointer transition-transform duration-150"
                  opacity={isDimmed ? 0.25 : 1}
                >
                  {/* Selection Glow / Pulse */}
                  {isSelected && (
                    <circle
                      r={node.radius + 8}
                      fill="none"
                      stroke="#52634D"
                      strokeWidth="3"
                      strokeDasharray="4 3"
                      className="animate-spin-slow"
                    />
                  )}

                  {/* Node Circle */}
                  <circle
                    r={node.radius}
                    fill={node.color}
                    stroke={isSelected ? "#303A32" : "#FFFFFF"}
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
                      y={-12}
                      width={Math.max(60, shortName.length * 6.8 + 8)}
                      height={dirName ? 26 : 16}
                      rx="4"
                      fill="#FFFEFA"
                      fillOpacity="0.88"
                      stroke="#DEDCD1"
                      strokeWidth="1"
                    />
                    <text
                      x="3"
                      y="0"
                      fontSize="10"
                      fontWeight="600"
                      fill="#303A32"
                      className="select-none font-mono"
                    >
                      {shortName}
                    </text>
                    {dirName && (
                      <text
                        x="3"
                        y="10"
                        fontSize="8"
                        fill="#777B72"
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

        {/* Floating Legend */}
        <div className="pointer-events-none absolute bottom-3 left-3 flex flex-wrap items-center gap-3 rounded-lg border border-[#DEDCD1]/80 bg-[#FFFEFA]/90 px-3 py-1.5 text-[11px] backdrop-blur-xs">
          <div className="flex items-center gap-1.5 font-medium text-[#303A32]">
            <Layers className="size-3 text-[#52634D]" />
            <span>Layers:</span>
          </div>
          {Object.entries(LAYER_COLORS).slice(0, 5).map(([key, color]) => (
            <div key={key} className="flex items-center gap-1 text-[#777B72]">
              <span className="size-2 rounded-full" style={{ backgroundColor: color }} />
              <span className="capitalize">{key}</span>
            </div>
          ))}
          <div className="flex items-center gap-1 text-[#EF4444]">
            <span className="size-2 rounded-full bg-[#EF4444]" />
            <span>Circular/Cycle</span>
          </div>
        </div>

        {/* Graph Quick Stats Badge */}
        <div className="pointer-events-none absolute right-3 top-3 flex items-center gap-3 rounded-lg border border-[#DEDCD1]/80 bg-[#FFFEFA]/90 px-3 py-1.5 text-xs text-[#777B72] backdrop-blur-xs">
          <span>
            <strong className="font-semibold text-[#303A32]">{filteredNodes.length}</strong> nodes
          </span>
          <span className="text-[#DEDCD1]">|</span>
          <span>
            <strong className="font-semibold text-[#303A32]">{layoutEdges.length}</strong> edges
          </span>
        </div>
      </div>
    </div>
  );
}
