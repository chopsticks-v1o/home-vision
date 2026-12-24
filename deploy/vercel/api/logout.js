// api/logout.js - GET: forget the session cookie, back to the login page.
import { clearCookie } from '../lib/session.js';

export function GET() {
  return new Response(null, { status: 303, headers: { Location: '/login', 'Set-Cookie': clearCookie(), 'Cache-Control': 'no-store' } });
}
