// allow.js - the ONLY home-server routes the remote page may ask for (JSON, no pictures).
// Must match REMOTE_PATHS in server.py (tools/test_remote.py checks that).
export const ALLOWED_PATHS = [
  '/api/health', '/api/status', '/api/gamemode', '/api/house', '/api/cameras', '/api/reality',
  '/api/events/recent', '/api/unifi/status', '/api/faces',
];
