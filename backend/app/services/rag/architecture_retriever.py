"""
Architecture-Aware Retrieval Engine.

Queries deterministic Phase 4 architecture intelligence indices (graphs, declarations,
APIs, database models, auth flows, execution traces, impact blast radii) to supply
grounded architectural evidence for RAG question answering.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.connected_repository import ConnectedRepository
from app.schemas.chat import ArchitectureEntity
from app.services.architecture.graph_service import ArchitectureGraphService
from app.services.rag.architecture_query_classifier import (
    ArchitectureIntent,
    ArchitectureQueryClassification,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ArchitectureContextResult:
    available: bool
    context_text: str
    entities: list[ArchitectureEntity] = field(default_factory=list)
    sources: list[dict[str, str]] = field(default_factory=list)
    graph_id: str | None = None
    commit_hash: str | None = None


class ArchitectureRetriever:
    """
    Retrieves bounded, targeted architectural context from stored Phase 4 analysis models.
    """

    def __init__(self, graph_service: ArchitectureGraphService | None = None) -> None:
        self.graph_service = graph_service or ArchitectureGraphService()

    def retrieve(
        self,
        db: Session,
        repository: ConnectedRepository,
        question: str,
        classification: ArchitectureQueryClassification,
        detected_files: list[str] | None = None,
        max_chars: int | None = None,
    ) -> ArchitectureContextResult:
        if not settings.ARCHITECTURE_RAG_ENABLED:
            return ArchitectureContextResult(available=False, context_text="")

        if (
            not classification.requires_architecture_context
            and classification.primary_intent == ArchitectureIntent.GENERAL_CODE
        ):
            return ArchitectureContextResult(available=False, context_text="")

        active_graph = self.graph_service.get_active_graph(db, repository.id)
        if not active_graph or active_graph.status != "active":
            return ArchitectureContextResult(
                available=False,
                context_text="",
            )

        limit_chars = max_chars or settings.ARCHITECTURE_RAG_MAX_CHARS
        entities: list[ArchitectureEntity] = []
        source_files: set[str] = set()
        sections: list[str] = []

        # 1. Base Topology Summary
        commit_sha = active_graph.commit_hash or "HEAD"
        topology_summary = (
            f"Active Graph ID: {active_graph.id}\n"
            f"Commit SHA: {commit_sha} (v{active_graph.schema_version})\n"
            f"Total Analyzed Source Files: {active_graph.total_nodes}, "
            f"Dependency Edges: {active_graph.total_edges}"
        )
        sections.append(f"### System Topology\n{topology_summary}")

        if hasattr(active_graph, "nodes") and active_graph.nodes:
            for n in active_graph.nodes:
                if getattr(n, "node_type", "") == "file":
                    source_files.add(n.file_path)
                    mod_label = getattr(n, "label", None) or n.file_path
                    mod_layer = getattr(n, "layer", "unknown")
                    mod_in = getattr(n, "in_degree", 0)
                    mod_out = getattr(n, "out_degree", 0)
                    entities.append(
                        ArchitectureEntity(
                            entity_type="module",
                            name=mod_label,
                            file_path=n.file_path,
                            details=(
                                f"Layer: {mod_layer}, "
                                f"In-degree: {mod_in}, "
                                f"Out-degree: {mod_out}"
                            ),
                        )
                    )

        intents_to_process = (
            list(classification.matched_intents)
            if classification.matched_intents
            else [classification.primary_intent]
        )
        if classification.primary_intent == ArchitectureIntent.MIXED and not intents_to_process:
            intents_to_process = [
                ArchitectureIntent.ARCHITECTURE_OVERVIEW,
                ArchitectureIntent.DEPENDENCIES,
            ]

        # 2. Subsystem Retrievals
        # Overview or General Topology
        if (
            ArchitectureIntent.ARCHITECTURE_OVERVIEW in intents_to_process
            or ArchitectureIntent.MIXED in intents_to_process
        ):
            dep_graph = self.graph_service.get_dependency_graph(db, repository.id)
            if dep_graph:
                layer_counts: dict[str, int] = {}
                for node in dep_graph.file_nodes.values():
                    layer = getattr(node, "layer", None) or (
                        node.file_path.split("/")[0] if "/" in node.file_path else "root"
                    )
                    layer_counts[layer] = layer_counts.get(layer, 0) + 1

                layer_text = ", ".join(
                    f"{lay}: {c} files" for lay, c in sorted(layer_counts.items())
                )
                sections.append(f"### Architectural Layers\n{layer_text}")

                # Highly coupled nodes (fan-in / fan-out)
                high_fan_in = sorted(
                    dep_graph.file_nodes.values(),
                    key=lambda n: getattr(n, "in_degree", 0),
                    reverse=True,
                )[:5]
                if high_fan_in:
                    fan_lines = [
                        f"- `{n.file_path}` (imported by {getattr(n, 'in_degree', 0)} files, "
                        f"imports {getattr(n, 'out_degree', 0)})"
                        for n in high_fan_in
                        if getattr(n, "in_degree", 0) > 0
                    ]
                    if fan_lines:
                        sections.append(
                            "### Core Hub Files (Highest Inward Coupling)\n" + "\n".join(fan_lines)
                        )
                        for n in high_fan_in:
                            source_files.add(n.file_path)

        # Dependencies & Cycles
        if (
            ArchitectureIntent.DEPENDENCIES in intents_to_process
            or ArchitectureIntent.ARCHITECTURE_OVERVIEW in intents_to_process
            or ArchitectureIntent.MIXED in intents_to_process
        ):
            dep_graph = self.graph_service.get_dependency_graph(db, repository.id)
            if dep_graph:
                sccs, self_loops, _, _ = dep_graph.get_sccs_and_cycles(max_cycles=5)
                if sccs:
                    cycle_lines = [
                        f"- Circular component ({s.size} files): {', '.join(s.member_files[:5])}"
                        for s in sccs[:3]
                    ]
                    sections.append(
                        "### Circular Dependency Cycles (SCCs)\n" + "\n".join(cycle_lines)
                    )
                    for s in sccs[:3]:
                        source_files.update(s.member_files[:5])

                # Targeted dependency edges for detected files or extracted symbols
                target_symbols = {
                    e.lower()
                    for e in classification.extracted_entities
                    if "." not in e and "/" not in e and len(e) > 2
                }
                if target_symbols:
                    from app.models.architecture import ArchitectureEdgeRecord
                    edges_query = (
                        db.query(ArchitectureEdgeRecord)
                        .filter(
                            ArchitectureEdgeRecord.graph_id == active_graph.id,
                        )
                        .all()
                    )
                    symbol_deps: list[str] = []
                    for e in edges_query:
                        if e.symbol_name and e.symbol_name.lower() in target_symbols:
                            target_ref = e.resolved_target_file or e.symbol_name
                            symbol_deps.append(
                                f"- `{e.source_file}` depends on `{target_ref}` "
                                f"(imports `{e.symbol_name}` from `{target_ref}`)"
                            )
                            source_files.add(e.source_file)
                            if e.resolved_target_file:
                                source_files.add(e.resolved_target_file)
                            entities.append(
                                ArchitectureEntity(
                                    entity_type="dependency",
                                    name=f"{e.source_file} -> {target_ref}",
                                    file_path=e.source_file,
                                    details=(
                                        f"Imports `{e.symbol_name}` from `{target_ref}`"
                                    ),
                                )
                            )
                    if symbol_deps:
                        sections.append(
                            "### Symbol Import Dependencies\n" + "\n".join(symbol_deps[:10])
                        )

                candidate_files: list[str] = list(detected_files or [])
                if target_symbols:
                    norm_targets = {t.replace("_", "").lower() for t in target_symbols}
                    for fp in dep_graph.file_nodes:
                        stem = fp.rsplit("/", 1)[-1].rsplit(".", 1)[0].replace("_", "").lower()
                        if stem and (
                            stem in norm_targets
                            or any(
                                t.startswith(stem) or stem.startswith(t)
                                for t in norm_targets
                                if len(stem) >= 4
                            )
                        ):
                            if fp not in candidate_files:
                                candidate_files.append(fp)

                if candidate_files:
                    agg_edges = getattr(
                        dep_graph,
                        "aggregated_edges",
                        getattr(dep_graph, "aggregated_file_edges", []),
                    )
                    for df in candidate_files[:6]:
                        incoming = [
                            e.source_file
                            for e in agg_edges
                            if getattr(e, "target", None) == df
                        ][:5]
                        outgoing = [
                            getattr(e, "target", "")
                            for e in agg_edges
                            if e.source_file == df
                        ][:5]
                        dep_info: list[str] = []
                        if outgoing:
                            dep_info.append(f"  Depends on (imports): {', '.join(outgoing)}")
                            source_files.update(outgoing)
                        if incoming:
                            dep_info.append(f"  Imported by (dependents): {', '.join(incoming)}")
                            source_files.update(incoming)
                        if dep_info:
                            sections.append(f"### Dependencies for `{df}`\n" + "\n".join(dep_info))

        # API Discovery
        if (
            ArchitectureIntent.APIS in intents_to_process
            or ArchitectureIntent.AUTH in intents_to_process
            or ArchitectureIntent.API_SERVICE in intents_to_process
            or ArchitectureIntent.MIXED in intents_to_process
        ):
            api_index = self.graph_service.api_discovery_service.get_api_index(db, repository)
            if api_index and api_index.endpoints:
                matched_eps = []
                for ep in api_index.endpoints:
                    q_lower = question.lower()
                    if ArchitectureIntent.API_SERVICE in intents_to_process:
                        ignored_terms = {
                            "a", "about", "all", "and", "api", "are", "backend", "by",
                            "called", "calls", "dependencies", "does", "endpoint", "endpoints",
                            "for", "from", "get", "handle", "handler", "handlers", "handles",
                            "how", "implement", "implements", "in", "is", "it", "method",
                            "of", "on", "or", "post", "put", "patch", "delete", "route",
                            "routes", "service", "services", "the", "to", "trace", "used",
                            "what", "which", "where", "with",
                        }
                        query_terms = {
                            term
                            for term in re.findall(r"[a-z0-9]+", q_lower)
                            if len(term) > 2 and term not in ignored_terms
                        }
                        endpoint_text = " ".join(
                            (
                                ep.route_path,
                                ep.handler_name,
                                ep.file_path,
                                ep.docstring or "",
                            )
                        ).lower()
                        endpoint_terms = set(re.findall(r"[a-z0-9]+", endpoint_text))
                        endpoint_terms.update(
                            {"prediction", "predict"}
                            if "prediction" in endpoint_terms or "predict" in endpoint_terms
                            else set()
                        )
                        query_terms.update(
                            {"prediction", "predict"}
                            if "prediction" in query_terms or "predict" in query_terms
                            else set()
                        )
                        route_entities = [
                            ent.lower()
                            for ent in classification.extracted_entities
                            if ent.startswith("/")
                        ]
                        if route_entities and any(
                            entity.rstrip("/") in ep.route_path.lower().rstrip("/")
                            or ep.route_path.lower().rstrip("/") in entity.rstrip("/")
                            for entity in route_entities
                        ):
                            matched_eps.append(ep)
                        elif query_terms.intersection(endpoint_terms):
                            matched_eps.append(ep)
                        if len(matched_eps) >= 8:
                            break
                        continue
                    if (
                        any(
                            ent.lower() in ep.route_path.lower()
                            for ent in classification.extracted_entities
                        )
                        or any(
                            term in ep.route_path.lower()
                            for term in ("user", "auth", "login", "repo", "api")
                        )
                        or ep.http_method.lower() in q_lower
                    ):
                        matched_eps.append(ep)
                    if len(matched_eps) >= 8:
                        break

                display_eps = (
                    matched_eps
                    if matched_eps or ArchitectureIntent.API_SERVICE in intents_to_process
                    else api_index.endpoints[:6]
                )
                if display_eps:
                    api_lines = []
                    for ep in display_eps:
                        auth_ind = getattr(ep, "auth_indicators", None)
                        auth_str = (
                            f" [Auth: {', '.join(auth_ind)}]"
                            if auth_ind
                            else ""
                        )
                        api_lines.append(
                            f"- **{ep.http_method} {ep.route_path}** &rarr; "
                            f"`{ep.file_path}:{ep.start_line}` ({ep.handler_name}){auth_str}"
                        )
                        source_files.add(ep.file_path)
                        entities.append(
                            ArchitectureEntity(
                                entity_type="api_endpoint",
                                name=f"{ep.http_method} {ep.route_path}",
                                file_path=ep.file_path,
                                details=(
                                    f"Handler: {ep.handler_name}, Framework: {ep.framework}, "
                                    f"Definition line: {ep.start_line}"
                                ),
                            )
                        )
                    sections.append("### Discovered REST API Endpoints\n" + "\n".join(api_lines))

                if ArchitectureIntent.API_SERVICE in intents_to_process:
                    if not display_eps:
                        sections.append(
                            "### API-to-Service Evidence\n"
                            "No matching endpoint was found in the repository-scoped API "
                            "discovery index; an endpoint-to-service relationship cannot be "
                            "established from this evidence."
                        )
                    else:
                        flow_index = (
                            self.graph_service.execution_flow_service.get_execution_index(
                                db, repository
                            )
                        )
                        call_lines: list[str] = []
                        call_edges = getattr(flow_index, "call_edges", []) or []
                        for ep in display_eps:
                            handler = ep.handler_name.rsplit(".", 1)[-1].lower()
                            direct_calls = [
                                edge
                                for edge in call_edges
                                if edge.caller_file.replace("\\", "/").lower()
                                == ep.file_path.replace("\\", "/").lower()
                                and edge.caller_name.rsplit(".", 1)[-1].lower() == handler
                                and not getattr(edge, "is_external", False)
                            ]
                            for edge in direct_calls[:5]:
                                target_file = getattr(edge, "callee_file", None)
                                service_target = bool(
                                    re.search(
                                        r"\b[a-z0-9_]*(?:service|repository|manager|provider|client)\b",
                                        edge.callee_name.lower(),
                                    )
                                    or (
                                        target_file
                                        and re.search(
                                            r"(?:^|/)(?:services?|repositories|managers|providers|clients?)(?:/|$)",
                                            target_file.replace("\\", "/").lower(),
                                        )
                                    )
                                )
                                target_description = (
                                    f"in `{target_file}`"
                                    if target_file
                                    else "(implementation file unresolved)"
                                )
                                call_lines.append(
                                    f"- `{ep.http_method} {ep.route_path}` handler "
                                    f"`{ep.handler_name}` calls `{edge.callee_name}` at "
                                    f"`{ep.file_path}:{edge.line_number}` {target_description}."
                                )
                                source_files.add(ep.file_path)
                                if target_file:
                                    source_files.add(target_file)
                                entities.append(
                                    ArchitectureEntity(
                                        entity_type=(
                                            "api_service_call"
                                            if service_target
                                            else "api_handler_call"
                                        ),
                                        name=(
                                            f"{ep.http_method} {ep.route_path} -> "
                                            f"{edge.callee_name}"
                                        ),
                                        file_path=target_file or ep.file_path,
                                        details=(
                                            f"Direct call by handler {ep.handler_name} at "
                                            f"{ep.file_path}:{edge.line_number}; "
                                            f"implementation file: {target_file or 'unresolved'}"
                                        ),
                                    )
                                )
                            if not direct_calls:
                                call_lines.append(
                                    f"- `{ep.http_method} {ep.route_path}` handler "
                                    f"`{ep.handler_name}` has no matching direct call edge in "
                                    "the stored execution-flow index; its service mapping "
                                    "cannot be established from imports alone."
                                )
                        if call_lines:
                            sections.append(
                                "### Direct API Handler Calls\n" + "\n".join(call_lines)
                            )
                        else:
                            sections.append(
                                "### API-to-Service Evidence\n"
                                "API discovery identifies the route and handler, but the "
                                "stored execution-flow index has no matching direct handler "
                                "call evidence. Imports alone do not establish which service "
                                "implements the endpoint."
                            )

        # Database Schema & Models
        if (
            ArchitectureIntent.DATABASE in intents_to_process
            or ArchitectureIntent.MIXED in intents_to_process
        ):
            db_index = self.graph_service.database_schema_service.get_database_index(
                db, repository
            )
            if db_index and db_index.models:
                db_lines = []
                for mod in db_index.models[:8]:
                    cols = [
                        c.name + ("(PK)" if getattr(c, "is_primary_key", False) else "")
                        for c in getattr(mod, "columns", [])[:6]
                    ]
                    table_name = mod.table_name or mod.model_name
                    db_lines.append(
                        f"- **Table `{table_name}`** ({mod.orm_framework}) "
                        f"in `{mod.file_path}`: {', '.join(cols)}"
                    )
                    source_files.add(mod.file_path)
                    entities.append(
                        ArchitectureEntity(
                            entity_type="database_model",
                            name=table_name,
                            file_path=mod.file_path,
                            details=(
                                f"ORM: {mod.orm_framework}, "
                                f"Columns: {len(getattr(mod, 'columns', []))}"
                            ),
                        )
                    )
                sections.append("### Database Schema Models\n" + "\n".join(db_lines))

                if getattr(db_index, "relationships", None):
                    rel_lines = [
                        f"- `{r.source_model}` &rarr; `{r.target_model}` ({r.relationship_type})"
                        for r in db_index.relationships[:5]
                    ]
                    sections.append("### Model Entity-Relationships\n" + "\n".join(rel_lines))

        # Authentication Posture
        if (
            ArchitectureIntent.AUTH in intents_to_process
            or ArchitectureIntent.MIXED in intents_to_process
        ):
            auth_index = self.graph_service.auth_flow_service.get_auth_index(db, repository)
            if auth_index:
                auth_summary = getattr(auth_index, "summary", {}) or {}
                endpoints_count = len(getattr(auth_index, "protected_endpoints", []))
                prot_count = auth_summary.get("protected_routes", endpoints_count)
                pub_count = auth_summary.get("public_routes", 0)
                unprot_count = auth_summary.get("unprotected_routes", 0)
                posture_line = (
                    f"Protected Routes: {prot_count}, "
                    f"Public Routes: {pub_count}, "
                    f"Unprotected Routes: {unprot_count}"
                )
                auth_sec = [f"- {posture_line}"]
                if auth_index.providers:
                    p_desc = ", ".join(
                        p.name + " (" + p.provider_type + ")"
                        for p in auth_index.providers[:4]
                    )
                    auth_sec.append(f"- Providers: {p_desc}")
                    for p in auth_index.providers[:4]:
                        source_files.add(p.file_path)

                routes_sample = getattr(auth_index, "protected_endpoints", [])[:5]
                if routes_sample:
                    for rt in routes_sample:
                        guards_list = (
                            getattr(rt, "guard_chain", None)
                            or getattr(rt, "mechanisms", None)
                        )
                        guards = f" [Guards: {', '.join(guards_list)}]" if guards_list else ""
                        auth_sec.append(
                            f"- `{rt.http_method} {rt.route_path}`: {rt.protection_status}{guards}"
                        )
                        source_files.add(rt.file_path)
                        entities.append(
                            ArchitectureEntity(
                                entity_type="auth_route",
                                name=f"{rt.http_method} {rt.route_path}",
                                file_path=rt.file_path,
                                details=f"Status: {rt.protection_status}",
                            )
                        )
                sections.append("### Authentication & Security Posture\n" + "\n".join(auth_sec))

        # Execution & Data Flows
        if (
            ArchitectureIntent.EXECUTION_FLOW in intents_to_process
            or ArchitectureIntent.DATA_FLOW in intents_to_process
            or ArchitectureIntent.MIXED in intents_to_process
        ):
            exec_index = self.graph_service.execution_flow_service.get_execution_index(
                db, repository
            )
            if exec_index:
                flow_lines = []
                if exec_index.entry_points:
                    ep_desc = ", ".join(
                        f"`{ep.name}` ({ep.entry_type})"
                        for ep in exec_index.entry_points[:5]
                    )
                    flow_lines.append(f"Entry Points: {ep_desc}")
                    for ep in exec_index.entry_points[:5]:
                        source_files.add(ep.file_path)

                flows_list = getattr(exec_index, "flows", getattr(exec_index, "data_flows", []))
                if flows_list:
                    sensitive_flows = [
                        f for f in flows_list if getattr(f, "is_sensitive", False)
                    ]
                    flows_sample = (
                        sensitive_flows if sensitive_flows else flows_list
                    )[:4]
                    for fl in flows_sample:
                        sens_tag = " [SENSITIVE DATA]" if getattr(fl, "is_sensitive", False) else ""
                        flow_lines.append(
                            f"- Flow: `{fl.source.name}` ({fl.source.source_type}) &rarr; "
                            f"`{fl.sink.name}` ({fl.sink.sink_type}){sens_tag}"
                        )
                        source_files.add(fl.source.file_path)
                        source_files.add(fl.sink.file_path)
                        entities.append(
                            ArchitectureEntity(
                                entity_type="data_flow",
                                name=f"{fl.source.name} -> {fl.sink.name}",
                                file_path=fl.source.file_path,
                                details=(
                                    f"Source: {fl.source.source_type}, "
                                    f"Sink: {fl.sink.sink_type}"
                                ),
                            )
                        )
                if flow_lines:
                    sections.append(
                        "### Execution Entry Points & Data Flows\n" + "\n".join(flow_lines)
                    )

        # Declarations (Classes & Functions)
        if (
            ArchitectureIntent.DECLARATIONS in intents_to_process
            or ArchitectureIntent.DEPENDENCIES in intents_to_process
            or ArchitectureIntent.MIXED in intents_to_process
            or detected_files
        ):
            decl_index = self.graph_service.declaration_service.get_declaration_index(
                db, repository
            )
            all_decls = (
                list(decl_index.declarations_by_id.values())
                if (decl_index and hasattr(decl_index, "declarations_by_id"))
                else getattr(decl_index, "declarations", [])
            )
            if decl_index and all_decls:
                matched_decls = []
                target_names = {e.lower() for e in classification.extracted_entities}
                for d in all_decls:
                    if (
                        d.name.lower() in target_names
                        or (detected_files and d.file_path in detected_files)
                        or d.declaration_type in ("class", "function")
                    ):
                        matched_decls.append(d)
                    if len(matched_decls) >= 8:
                        break

                display_decls = matched_decls if matched_decls else all_decls[:6]
                if display_decls:
                    decl_lines = []
                    for d in display_decls:
                        params = ", ".join(p.name for p in getattr(d, "parameters", [])[:4])
                        ret = f" -> {d.return_type}" if getattr(d, "return_type", None) else ""
                        doc = (
                            f" - {d.docstring.splitlines()[0]}"
                            if getattr(d, "docstring", None)
                            else ""
                        )
                        decl_lines.append(
                            f"- `{d.declaration_type}` **{d.name}**({params}){ret} "
                            f"in `{d.file_path}:{d.start_line}`{doc}"
                        )
                        source_files.add(d.file_path)
                        entities.append(
                            ArchitectureEntity(
                                entity_type="declaration",
                                name=d.name,
                                file_path=d.file_path,
                                details=f"Type: {d.declaration_type}, Line: {d.start_line}",
                            )
                        )
                    sections.append("### Symbol Declarations\n" + "\n".join(decl_lines))

        # Cross-File Impact
        if ArchitectureIntent.IMPACT in intents_to_process:
            target_file = None
            if detected_files:
                target_file = detected_files[0]
            elif classification.extracted_entities:
                for ent in classification.extracted_entities:
                    if "." in ent:
                        target_file = ent
                        break

            if target_file:
                try:
                    dep_graph = self.graph_service.get_dependency_graph(db, repository.id)
                    if dep_graph:
                        impact, _ = self.graph_service.impact_service.analyze_file_impact(
                            db=db,
                            repository=repository,
                            dep_graph=dep_graph,
                            file_path=target_file,
                            max_depth=3,
                        )
                        if impact:
                            direct_entities = [
                                e.name or e.file_path
                                for e in impact.impacted_entities
                                if e.impact_type == "direct"
                            ]
                            trans_entities = [
                                e.name or e.file_path
                                for e in impact.impacted_entities
                                if e.impact_type == "transitive"
                            ]
                            direct_dep_str = ", ".join(direct_entities[:6]) or "None"
                            trans_dep_str = ", ".join(trans_entities[:6]) or "None"
                            imp_lines = [
                                f"Target File: `{impact.target_file}` | "
                                f"Risk Level: **{impact.highest_risk_level.upper()}**",
                                (
                                    f"Direct Dependents ({impact.direct_impact_count}): "
                                    f"{direct_dep_str}"
                                ),
                                (
                                    f"Transitive Dependents ({impact.transitive_impact_count}): "
                                    f"{trans_dep_str}"
                                ),
                            ]
                            sections.append(
                                "### Cross-File Blast Radius Impact\n" + "\n".join(imp_lines)
                            )
                            source_files.add(impact.target_file)
                            for ie in impact.impacted_entities[:8]:
                                if ie.file_path:
                                    source_files.add(ie.file_path)
                                entities.append(
                                    ArchitectureEntity(
                                        entity_type=f"impact_{ie.impact_type}",
                                        name=ie.name,
                                        file_path=ie.file_path,
                                        details=f"Risk: {ie.risk_level}, Rel: {ie.relationship}",
                                    )
                                )
                except Exception as exc:
                    logger.debug("Failed to calculate impact in retriever: %s", exc)

        # Assemble and enforce max character budget
        full_context = "\n\n".join(sections)
        if len(full_context) > limit_chars:
            full_context = (
                full_context[:limit_chars]
                + "\n... [Architecture Context Truncated to Budget]"
            )

        # Format sources
        sources_list: list[dict[str, str]] = []
        for sf in sorted(source_files):
            if sf.endswith(".py"):
                lang = "Python"
            elif sf.endswith((".ts", ".tsx")):
                lang = "TypeScript"
            elif sf.endswith((".js", ".jsx")):
                lang = "JavaScript"
            else:
                lang = "Code"
            sources_list.append({"file_path": sf, "language": lang})

        return ArchitectureContextResult(
            available=True,
            context_text=full_context,
            entities=entities[:settings.ARCHITECTURE_RAG_MAX_ENTITIES],
            sources=sources_list,
            graph_id=str(active_graph.id),
            commit_hash=active_graph.commit_hash,
        )
