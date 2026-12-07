/** @param {string} value */
export function isConnectedRepositoryId(value) {
  return /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(value);
}

/**
 * @param {{ repository_id: string, is_active: boolean, status: string, stage: string | null } | null | undefined} response
 * @param {string} selectedRepositoryId
 */
export function isVerifiedRepositoryStatus(response, selectedRepositoryId) {
  return (
    response?.repository_id === selectedRepositoryId &&
    response.is_active === true &&
    response.status === "ready" &&
    response.stage === "completed"
  );
}
