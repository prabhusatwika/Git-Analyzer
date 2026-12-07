import uuid

from app.services.architecture.api_discovery_service import ApiDiscoveryService


def _routes(files):
    api_index = ApiDiscoveryService().build_index_from_files(
        repository_id=uuid.uuid4(),
        graph_id=uuid.uuid4(),
        files_dict=files,
    )
    return api_index.endpoints


def test_fastapi_include_router_prefix_is_composed_and_provenanced():
    endpoints = _routes(
        {
            "app/main.py": """
from fastapi import FastAPI
from app.routers import stock
app = FastAPI()
app.include_router(stock.router, prefix='/stock')
""",
            "app/routers/stock.py": """
from fastapi import APIRouter
router = APIRouter()
@router.get('/{ticker}/prediction')
def predict(ticker: str):
    return {}
""",
        }
    )
    assert len(endpoints) == 1
    endpoint = endpoints[0]
    assert endpoint.route_path == "/{ticker}/prediction"
    assert endpoint.original_route_path == "/{ticker}/prediction"
    assert endpoint.effective_route_path == "/stock/{ticker}/prediction"
    assert endpoint.effective_route_status == "resolved"
    assert "app/main.py:5" in endpoint.route_prefix_provenance


def test_nested_router_prefixes_compose_in_order():
    endpoints = _routes(
        {
            "app/main.py": """
from fastapi import FastAPI
from app.routers import parent
app = FastAPI()
app.include_router(parent.router, prefix='/api')
""",
            "app/routers/parent.py": """
from fastapi import APIRouter
from app.routers import child
router = APIRouter(prefix='/v1')
router.include_router(child.router, prefix='/items')
""",
            "app/routers/child.py": """
from fastapi import APIRouter
router = APIRouter(prefix='/catalog')
@router.get('/{item_id}')
def get_item(item_id: str):
    return {}
""",
        }
    )
    assert endpoints[0].effective_route_path == "/api/v1/items/catalog/{item_id}"
    assert endpoints[0].effective_route_status == "resolved"


def test_dynamic_prefix_and_unmounted_router_remain_unresolved():
    dynamic = _routes(
        {
            "app/main.py": """
from fastapi import FastAPI
from app.routers import routes
app = FastAPI()
prefix = '/api'
app.include_router(routes.router, prefix=prefix)
""",
            "app/routers/routes.py": """
from fastapi import APIRouter
router = APIRouter()
@router.get('/items')
def items():
    return []
""",
        }
    )
    unmounted = _routes(
        {
            "app/routes.py": """
from fastapi import APIRouter
router = APIRouter(prefix='/v1')
@router.get('/items')
def items():
    return []
""",
        }
    )
    assert dynamic[0].effective_route_status == "unresolved"
    assert dynamic[0].effective_route_path is None
    assert unmounted[0].effective_route_status == "unresolved"
    assert unmounted[0].effective_route_path is None


def test_dynamic_router_prefix_and_multiple_mount_paths_remain_unresolved():
    dynamic_router_prefix = _routes(
        {
            "app/main.py": """
from fastapi import FastAPI
from app.routers import routes
app = FastAPI()
app.include_router(routes.router, prefix='/api')
""",
            "app/routers/routes.py": """
from fastapi import APIRouter
prefix = '/v1'
router = APIRouter(prefix=prefix)
@router.get('/items')
def items():
    return []
""",
        }
    )
    multiply_mounted = _routes(
        {
            "app/main.py": """
from fastapi import FastAPI
from app.routers import routes
app = FastAPI()
app.include_router(routes.router, prefix='/v1')
app.include_router(routes.router, prefix='/v2')
""",
            "app/routers/routes.py": """
from fastapi import APIRouter
router = APIRouter()
@router.get('/items')
def items():
    return []
""",
        }
    )
    assert dynamic_router_prefix[0].effective_route_status == "unresolved"
    assert multiply_mounted[0].effective_route_status == "unresolved"


def test_direct_fastapi_route_has_resolved_effective_path():
    endpoints = _routes(
        {
            "app/main.py": """
from fastapi import FastAPI
app = FastAPI()
@app.get('/health')
def health():
    return {'ok': True}
""",
        }
    )
    assert endpoints[0].effective_route_path == "/health"
    assert endpoints[0].effective_route_status == "resolved"
