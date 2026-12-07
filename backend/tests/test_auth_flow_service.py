from __future__ import annotations

import uuid

from app.services.architecture.auth_flow_service import (
    AuthFlowService,
    BoundedAuthFlowCache,
    RepositoryAuthIndex,
)


def test_auth_flow_service_build_index() -> None:
    service = AuthFlowService()

    files = {
        "app/main.py": """
from fastapi import FastAPI, Depends, Security
from fastapi.security import OAuth2PasswordBearer

app = FastAPI()
oauth2 = OAuth2PasswordBearer(tokenUrl="token")

def get_current_user(token: str = Depends(oauth2)):
    return {"user": "admin"}

@app.get("/api/users")
def get_users(user: dict = Depends(get_current_user)):
    return []

@app.delete("/api/users/{user_id}")
def delete_user(user_id: int, user: dict = Security(get_current_user, scopes=["admin"])):
    return {"deleted": user_id}

@app.get("/health")
def health():
    return {"ok": True}
""",
        "frontend/src/Login.tsx": """
import { signIn, signOut } from "next-auth/react";

export function Login() {
    return (
        <div>
            <button onClick={() => signIn("github")}>Login</button>
            <button onClick={() => signOut()}>Logout</button>
        </div>
    );
}
""",
        "src/middleware.ts": """
import { withAuth } from "next-auth/middleware";

export default withAuth();
export const config = {
  matcher: ["/dashboard/:path*"],
};
""",
        "config/app_config.py": """
# Configuration
API_KEY = "sk-live-sample-token-123456789"
""",
    }

    repo_id = uuid.uuid4()
    graph_id = uuid.uuid4()

    index = service.build_index_from_files(
        repository_id=repo_id,
        graph_id=graph_id,
        files_dict=files,
    )

    assert isinstance(index, RepositoryAuthIndex)
    overview = index.get_overview()
    assert overview["total_providers"] >= 1
    assert overview["total_routes"] == 3
    assert overview["protected_routes"] == 2
    assert overview["public_routes"] == 1
    assert overview["total_roles"] >= 1
    assert overview["total_flows"] >= 2
    assert overview["total_findings"] >= 1

    # 1. Test listing providers
    providers, total_p, is_trunc_p = index.list_providers(limit=10, offset=0)
    assert total_p >= 1
    assert len(providers) >= 1
    assert not is_trunc_p

    # 2. Test listing protected routes
    routes, total_r, is_trunc_r = index.list_protected_routes(
        protection_status="protected", limit=10, offset=0
    )
    assert total_r == 2
    assert len(routes) == 2

    # Test route detail
    route_detail = index.get_route_detail(routes[0].endpoint_id)
    assert route_detail is not None
    assert route_detail.endpoint_id == routes[0].endpoint_id

    # 3. Test listing permissions & roles
    roles_perms, total_rp, is_trunc_rp = index.list_permissions(kind="role")
    assert total_rp >= 1
    assert any(rp.name == "admin" for rp in roles_perms)

    # 4. Test listing flows
    flows, total_f, is_trunc_f = index.list_flows(limit=10, offset=0)
    assert total_f >= 2
    flow_types = {f.flow_type for f in flows}
    assert "login_flow" in flow_types

    # 5. Test listing findings (security diagnostics)
    findings, total_fn, is_trunc_fn = index.list_findings(category="hardcoded_secret_indicator")
    assert total_fn >= 1
    assert "***REDACTED***" in findings[0].evidence


def test_bounded_auth_cache_lru_and_invalidation() -> None:
    cache = BoundedAuthFlowCache(max_entries=2)
    repo1 = uuid.uuid4()
    graph1 = uuid.uuid4()
    repo2 = uuid.uuid4()
    graph2 = uuid.uuid4()
    repo3 = uuid.uuid4()
    graph3 = uuid.uuid4()

    idx1 = RepositoryAuthIndex(repo1, graph1, [], [], [], [], [], [])
    idx2 = RepositoryAuthIndex(repo2, graph2, [], [], [], [], [], [])
    idx3 = RepositoryAuthIndex(repo3, graph3, [], [], [], [], [], [])

    cache.put(repo1, graph1, idx1)
    cache.put(repo2, graph2, idx2)

    assert cache.get(repo1, graph1) is idx1
    assert cache.get(repo2, graph2) is idx2

    # Put 3rd entry -> evicts least recently used
    cache.get(repo1, graph1)  # refresh repo1
    cache.put(repo3, graph3, idx3)

    assert cache.get(repo1, graph1) is idx1
    assert cache.get(repo3, graph3) is idx3
    assert cache.get(repo2, graph2) is None  # evicted!

    # Test invalidation
    cache.invalidate_repository(repo1)
    assert cache.get(repo1, graph1) is None
