import pytest

from app.models.architecture import (
    ArchitectureEdgeRecord,
    ArchitectureEvidenceRecord,
    ArchitectureNodeRecord,
)
from app.services.architecture.graph_service import ArchitectureGraphService


@pytest.fixture
def service():
    return ArchitectureGraphService()


def _valid_file_node(node_id="file:app/main.py", path="app/main.py", lines=10):
    return ArchitectureNodeRecord(
        node_id=node_id,
        file_path=path,
        name=path.split("/")[-1],
        node_type="file",
        layer="api",
        start_line=1,
        end_line=lines,
        file_hash="abc",
    )


def _valid_pkg_node(node_id="pkg:fastapi", name="fastapi"):
    return ArchitectureNodeRecord(
        node_id=node_id,
        file_path=name,
        name=name,
        node_type="package",
        layer="external",
        start_line=1,
        end_line=1,
        file_hash="",
    )


def _valid_edge(
    edge_id="e1",
    source_id="file:app/main.py",
    target_id="file:app/utils.py",
    source_file="app/main.py",
    start=2,
    end=3,
):
    ev = ArchitectureEvidenceRecord(
        evidence_type="SYNTACTIC_IMPORT",
        source_file=source_file,
        start_line=start,
        end_line=end,
        raw_snippet="import x",
        confidence="VERIFIED",
    )
    return ArchitectureEdgeRecord(
        edge_id=edge_id,
        source_node_id=source_id,
        target_node_id=target_id,
        source_file=source_file,
        target_raw="utils",
        dependency_type="import",
        resolution_status="RESOLVED_INTERNAL",
        evidence=[ev],
    )


def test_structural_validation_valid_graph(service):
    """Valid nodes and edges pass structural validation."""
    n1 = _valid_file_node("file:app/main.py", "app/main.py", 20)
    n2 = _valid_file_node("file:app/utils.py", "app/utils.py", 15)
    e1 = _valid_edge("e1", "file:app/main.py", "file:app/utils.py", "app/main.py", 2, 3)

    # Should pass without error
    service.validate_graph_structure([n1, n2], [e1])


def test_structural_validation_duplicate_node_id(service):
    """Duplicate node IDs must raise ValueError."""
    n1 = _valid_file_node("file:app/main.py", "app/main.py", 20)
    n2 = _valid_file_node("file:app/main.py", "app/main.py", 20)
    with pytest.raises(ValueError, match="Duplicate node ID"):
        service.validate_graph_structure([n1, n2], [])


def test_structural_validation_duplicate_edge_id(service):
    """Duplicate edge IDs must raise ValueError."""
    n1 = _valid_file_node("file:app/main.py", "app/main.py", 20)
    n2 = _valid_file_node("file:app/utils.py", "app/utils.py", 15)
    e1 = _valid_edge("e1", "file:app/main.py", "file:app/utils.py", "app/main.py")
    e2 = _valid_edge("e1", "file:app/main.py", "file:app/utils.py", "app/main.py")
    with pytest.raises(ValueError, match="Duplicate edge ID"):
        service.validate_graph_structure([n1, n2], [e1, e2])


def test_structural_validation_orphan_edge_source(service):
    """Orphan edge source not in nodes must raise ValueError."""
    n2 = _valid_file_node("file:app/utils.py", "app/utils.py", 15)
    e1 = _valid_edge("e1", "file:missing.py", "file:app/utils.py", "missing.py")
    with pytest.raises(ValueError, match="Orphan edge source"):
        service.validate_graph_structure([n2], [e1])


def test_structural_validation_missing_internal_target_node(service):
    """Internal target node starting with file: must exist in nodes."""
    n1 = _valid_file_node("file:app/main.py", "app/main.py", 20)
    e1 = _valid_edge("e1", "file:app/main.py", "file:app/missing.py", "app/main.py")
    with pytest.raises(ValueError, match="Internal target node not found in graph"):
        service.validate_graph_structure([n1], [e1])


def test_structural_validation_external_package_target_consistency(service):
    """External package target starting with pkg: must exist and have node_type='package'."""
    n1 = _valid_file_node("file:app/main.py", "app/main.py", 20)
    # Target pkg:fastapi is missing
    ev = ArchitectureEvidenceRecord(
        evidence_type="SYNTACTIC_IMPORT",
        source_file="app/main.py",
        start_line=1,
        end_line=1,
        raw_snippet="import fastapi",
        confidence="VERIFIED",
    )
    e1 = ArchitectureEdgeRecord(
        edge_id="e1",
        source_node_id="file:app/main.py",
        target_node_id="pkg:fastapi",
        source_file="app/main.py",
        target_raw="fastapi",
        dependency_type="import",
        resolution_status="RESOLVED_THIRD_PARTY",
        evidence=[ev],
    )
    with pytest.raises(ValueError, match="External package target node 'pkg:fastapi' not found"):
        service.validate_graph_structure([n1], [e1])

    # Now add target node with wrong node_type='file'
    bad_pkg = ArchitectureNodeRecord(
        node_id="pkg:fastapi",
        file_path="fastapi",
        name="fastapi",
        node_type="file",  # Incorrect for pkg:
        layer="external",
        start_line=1,
        end_line=1,
        file_hash="",
    )
    with pytest.raises(ValueError, match="must have node_type='package'"):
        service.validate_graph_structure([n1, bad_pkg], [e1])


def test_structural_validation_evidence_source_file_missing(service):
    """Evidence referring to a source file not in nodes must raise ValueError."""
    n1 = _valid_file_node("file:app/main.py", "app/main.py", 20)
    n2 = _valid_file_node("file:app/utils.py", "app/utils.py", 15)
    # Evidence says source_file is 'app/other.py' which is not in nodes
    e1 = _valid_edge("e1", "file:app/main.py", "file:app/utils.py", "app/other.py")
    with pytest.raises(ValueError, match="Evidence source file 'app/other.py' does not exist"):
        service.validate_graph_structure([n1, n2], [e1])


def test_structural_validation_evidence_exceeds_source_line_count(service):
    """Evidence end_line exceeding actual file's line count must raise ValueError."""
    # File has 10 lines
    n1 = _valid_file_node("file:app/main.py", "app/main.py", 10)
    n2 = _valid_file_node("file:app/utils.py", "app/utils.py", 15)
    # Evidence claims to be at line 15 in main.py
    e1 = _valid_edge("e1", "file:app/main.py", "file:app/utils.py", "app/main.py", start=5, end=15)
    with pytest.raises(ValueError, match="exceeds source file line count"):
        service.validate_graph_structure([n1, n2], [e1])


def test_structural_validation_permits_unresolved_without_target(service):
    """Legitimate unresolved imports with target_node_id=None are permitted."""
    n1 = _valid_file_node("file:app/main.py", "app/main.py", 20)
    ev = ArchitectureEvidenceRecord(
        evidence_type="SYNTACTIC_IMPORT",
        source_file="app/main.py",
        start_line=3,
        end_line=3,
        raw_snippet="from non_existent import something",
        confidence="VERIFIED",
    )
    e1 = ArchitectureEdgeRecord(
        edge_id="e1",
        source_node_id="file:app/main.py",
        target_node_id=None,  # No internal or pkg target
        source_file="app/main.py",
        target_raw="non_existent",
        dependency_type="import",
        resolution_status="UNRESOLVED",
        evidence=[ev],
    )
    # Must succeed without error
    service.validate_graph_structure([n1], [e1])
