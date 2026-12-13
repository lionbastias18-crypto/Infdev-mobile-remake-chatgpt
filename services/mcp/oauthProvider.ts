import crypto from "crypto";
import type { Request, Response } from "express";
import {
  checkRateLimit,
  getAuth0Domain,
  getClientIp,
  getMcpAuthToken,
  getMcpPairingCode,
  getOAuthProtectedResourceMetadata,
  getPublicBaseUrl,
  resolveMcpOAuthConfig,
  timingSafeEqualStrings,
} from "../serverSecurity";
import { ToolScope } from "./types";

const EPHEMERAL_OAUTH_SIGNING_KEY = crypto.randomBytes(32).toString("hex");
const MAX_CLIENTS = 64;
const MAX_AUTH_CODES = 128;
const MAX_REFRESH_TOKENS = 256;
const MAX_REVOKED_JTIS = 512;

const AUTH_CODE_TTL_MS = 120_000;
const ACCESS_TOKEN_TTL_SEC = 4 * 3600;
const REFRESH_TOKEN_TTL_MS = 7 * 24 * 3600 * 1000;

const SUPPORTED_SCOPES: ToolScope[] = [
  "mcp:read",
  "mcp:write",
  "mcp:external",
  "mcp:admin",
  "game:command",
];

interface RegisteredOAuthClient {
  clientId: string;
  clientName: string;
  redirectUris: string[];
  grantTypes: string[];
  tokenEndpointAuthMethod: string;
  createdAt: number;
}

interface PendingAuthCode {
  code: string;
  clientId: string;
  redirectUri: string;
  codeChallenge: string;
  scope: string;
  subject: string;
  expiresAt: number;
}

interface RefreshTokenRecord {
  tokenHash: string;
  clientId: string;
  subject: string;
  scope: string;
  expiresAt: number;
}

export interface VerifiedSelfOAuthToken {
  sub: string;
  clientId: string;
  scopes: Set<ToolScope>;
  jti: string;
  exp: number;
}

const registeredClients = new Map<string, RegisteredOAuthClient>();
const authCodes = new Map<string, PendingAuthCode>();
const refreshTokens = new Map<string, RefreshTokenRecord>();
const revokedJtis = new Map<string, number>();

function getOAuthSigningSecret(): string {
  return (
    process.env.MCP_OAUTH_SECRET?.trim() ||
    process.env.GAME_SESSION_SECRET?.trim() ||
    EPHEMERAL_OAUTH_SIGNING_KEY
  );
}

export function isSelfOAuthEnabled(): boolean {
  return resolveMcpOAuthConfig().selfOAuthEnabled;
}

function escapeHtml(input: string): string {
  return String(input)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function isValidPkceChallenge(challenge: string): boolean {
  return /^[A-Za-z0-9_-]{43,128}$/.test(challenge);
}

function isAllowedRedirectUri(rawUri: string): boolean {
  try {
    const u = new URL(rawUri);
    if (u.username || u.password) return false;
    if (u.protocol === "https:") return true;
    if (u.protocol === "http:" && (u.hostname === "localhost" || u.hostname === "127.0.0.1")) {
      return true;
    }
    return false;
  } catch {
    return false;
  }
}

function parseScopes(rawScope?: string): ToolScope[] {
  if (!rawScope || !rawScope.trim()) {
    return ["mcp:read", "mcp:write", "mcp:external", "game:command"];
  }
  const requested = rawScope
    .trim()
    .split(/\s+/)
    .filter((s): s is ToolScope => SUPPORTED_SCOPES.includes(s as ToolScope));
  return requested.length > 0 ? requested : ["mcp:read"];
}

function signTokenParts(headerB64: string, payloadB64: string): string {
  return crypto
    .createHmac("sha256", getOAuthSigningSecret())
    .update(`${headerB64}.${payloadB64}`)
    .digest("base64url");
}

function issueAccessToken(options: {
  issuer: string;
  audience: string;
  subject: string;
  clientId: string;
  scope: string;
}): { accessToken: string; expiresIn: number; jti: string } {
  const nowSec = Math.floor(Date.now() / 1000);
  const exp = nowSec + ACCESS_TOKEN_TTL_SEC;
  const jti = `jti_${crypto.randomUUID()}`;
  const headerB64 = Buffer.from(JSON.stringify({ alg: "HS256", typ: "JWT" }), "utf8").toString("base64url");
  const payloadB64 = Buffer.from(
    JSON.stringify({
      token_provider: "infdev_self_oauth",
      iss: options.issuer,
      aud: options.audience,
      sub: options.subject,
      client_id: options.clientId,
      scope: options.scope,
      iat: nowSec,
      exp,
      jti,
    }),
    "utf8"
  ).toString("base64url");
  const sig = signTokenParts(headerB64, payloadB64);
  return {
    accessToken: `${headerB64}.${payloadB64}.${sig}`,
    expiresIn: ACCESS_TOKEN_TTL_SEC,
    jti,
  };
}

export function verifySelfOAuthAccessToken(
  token: string,
  options?: { expectedIssuer?: string; expectedAudience?: string }
): VerifiedSelfOAuthToken | null {
  if (!token || typeof token !== "string") return null;
  const parts = token.split(".");
  if (parts.length !== 3) return null;
  const [headerB64, payloadB64, sigB64] = parts;
  if (!headerB64 || !payloadB64 || !sigB64) return null;

  const expectedSig = signTokenParts(headerB64, payloadB64);
  if (!timingSafeEqualStrings(sigB64, expectedSig)) return null;

  try {
    const header = JSON.parse(Buffer.from(headerB64, "base64url").toString("utf8")) as {
      alg?: string;
      typ?: string;
    };
    if (header.alg !== "HS256" || header.typ !== "JWT") return null;
    const payload = JSON.parse(Buffer.from(payloadB64, "base64url").toString("utf8")) as Record<string, any>;
    if (payload.token_provider !== "infdev_self_oauth") return null;
    if (typeof payload.iss !== "string" || !payload.iss.trim()) return null;
    if (typeof payload.aud !== "string" || !payload.aud.trim()) return null;
    if (options?.expectedIssuer && payload.iss !== options.expectedIssuer) return null;
    if (options?.expectedAudience && payload.aud !== options.expectedAudience) return null;
    if (typeof payload.sub !== "string" || !payload.sub.trim()) return null;
    if (typeof payload.jti !== "string" || !payload.jti.trim()) return null;

    const nowSec = Math.floor(Date.now() / 1000);
    if (typeof payload.exp !== "number" || !Number.isFinite(payload.exp) || payload.exp <= nowSec) return null;
    if (typeof payload.iat !== "number" || !Number.isFinite(payload.iat) || payload.iat > nowSec + 60) return null;
    if (revokedJtis.has(payload.jti)) return null;

    const scopes = new Set<ToolScope>(parseScopes(typeof payload.scope === "string" ? payload.scope : undefined));
    return {
      sub: payload.sub,
      clientId: String(payload.client_id || "unknown"),
      scopes,
      jti: payload.jti,
      exp: payload.exp,
    };
  } catch {
    return null;
  }
}

export function revokeAccessToken(
  token: string,
  options?: { expectedIssuer?: string; expectedAudience?: string }
): boolean {
  const verified = verifySelfOAuthAccessToken(token, options);
  if (!verified || !verified.jti) return false;
  if (revokedJtis.size >= MAX_REVOKED_JTIS) {
    const oldest = revokedJtis.keys().next().value;
    if (oldest) revokedJtis.delete(oldest);
  }
  revokedJtis.set(verified.jti, verified.exp * 1000);
  return true;
}

export function getAuthorizationServerMetadata(req: Request) {
  const baseUrl = getPublicBaseUrl(req);
  return {
    issuer: baseUrl,
    authorization_endpoint: `${baseUrl}/oauth/authorize`,
    token_endpoint: `${baseUrl}/oauth/token`,
    registration_endpoint: `${baseUrl}/oauth/register`,
    revocation_endpoint: `${baseUrl}/oauth/revoke`,
    scopes_supported: SUPPORTED_SCOPES,
    response_types_supported: ["code"],
    grant_types_supported: ["authorization_code", "refresh_token"],
    token_endpoint_auth_methods_supported: ["none", "client_secret_post"],
    code_challenge_methods_supported: ["S256"],
    service_documentation: `${baseUrl}/mcp`,
  };
}

export function handleWellKnownProtectedResource(req: Request, res: Response) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  const cfg = resolveMcpOAuthConfig();
  if (!cfg.oauthConfigured) {
    return res.status(404).json({ error: "OAuth protected resource metadata not configured" });
  }
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.setHeader("Cache-Control", "public, max-age=3600");
  return res.json(getOAuthProtectedResourceMetadata(req));
}

export function handleWellKnownAuthorizationServer(req: Request, res: Response) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  const cfg = resolveMcpOAuthConfig();
  if (cfg.selfOAuthEnabled) {
    res.setHeader("Content-Type", "application/json; charset=utf-8");
    res.setHeader("Cache-Control", "public, max-age=3600");
    return res.json(getAuthorizationServerMetadata(req));
  }
  if (cfg.auth0Enabled) {
    const domain = getAuth0Domain();
    if (domain) {
      return res.redirect(307, `https://${domain}/.well-known/oauth-authorization-server`);
    }
  }
  return res.status(404).json({ error: "OAuth authorization server not configured" });
}

export function handleWellKnownOpenIdConfiguration(req: Request, res: Response) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  const cfg = resolveMcpOAuthConfig();
  if (cfg.selfOAuthEnabled) {
    res.setHeader("Content-Type", "application/json; charset=utf-8");
    res.setHeader("Cache-Control", "public, max-age=3600");
    return res.json(getAuthorizationServerMetadata(req));
  }
  if (cfg.auth0Enabled) {
    const domain = getAuth0Domain();
    if (domain) {
      return res.redirect(307, `https://${domain}/.well-known/openid-configuration`);
    }
  }
  return res.status(404).json({ error: "OAuth OpenID configuration not configured" });
}

function createCsrfToken(clientId: string, state: string): string {
  const ts = String(Date.now());
  const nonce = crypto.randomBytes(12).toString("hex");
  const sig = crypto
    .createHmac("sha256", getOAuthSigningSecret())
    .update(`${ts}:${nonce}:${clientId}:${state}`)
    .digest("base64url");
  return `${ts}.${nonce}.${sig}`;
}

function verifyCsrfToken(token: string, clientId: string, state: string): boolean {
  const parts = String(token || "").split(".");
  if (parts.length !== 3) return false;
  const [ts, nonce, sig] = parts;
  const age = Date.now() - Number(ts);
  if (!Number.isFinite(age) || age < 0 || age > 10 * 60_000) return false;
  const expected = crypto
    .createHmac("sha256", getOAuthSigningSecret())
    .update(`${ts}:${nonce}:${clientId}:${state}`)
    .digest("base64url");
  return timingSafeEqualStrings(sig, expected);
}

function pruneMaps() {
  const now = Date.now();
  for (const [code, rec] of authCodes.entries()) {
    if (rec.expiresAt <= now) authCodes.delete(code);
  }
  for (const [hash, rec] of refreshTokens.entries()) {
    if (rec.expiresAt <= now) refreshTokens.delete(hash);
  }
  for (const [jti, expMs] of revokedJtis.entries()) {
    if (expMs <= now) revokedJtis.delete(jti);
  }
  while (registeredClients.size > MAX_CLIENTS) {
    const oldest = registeredClients.keys().next().value;
    if (!oldest) break;
    registeredClients.delete(oldest);
  }
  while (authCodes.size > MAX_AUTH_CODES) {
    const oldest = authCodes.keys().next().value;
    if (!oldest) break;
    authCodes.delete(oldest);
  }
  while (refreshTokens.size > MAX_REFRESH_TOKENS) {
    const oldest = refreshTokens.keys().next().value;
    if (!oldest) break;
    refreshTokens.delete(oldest);
  }
}

export function handleOAuthRegister(req: Request, res: Response) {
  if (!isSelfOAuthEnabled()) {
    return res.status(503).json({
      error: "server_unavailable",
      error_description: "Configure MCP_AUTH_TOKEN or MCP_PAIRING_CODE to enable self-hosted OAuth registration.",
    });
  }
  const ip = getClientIp(req);
  const rl = checkRateLimit("oauth-register", ip, 20, 60_000);
  if (!rl.allowed) {
    res.setHeader("Retry-After", String(rl.retryAfterSec));
    return res.status(429).json({ error: "too_many_requests" });
  }

  pruneMaps();
  const body = req.body && typeof req.body === "object" ? req.body : {};
  const rawRedirectUris = Array.isArray(body.redirect_uris) ? body.redirect_uris : [];
  const validUris = rawRedirectUris.filter(
    (u: unknown): u is string => typeof u === "string" && isAllowedRedirectUri(u)
  );
  if (validUris.length === 0) {
    return res.status(400).json({
      error: "invalid_redirect_uri",
      error_description: "At least one valid HTTPS (or localhost) redirect_uri is required.",
    });
  }

  const clientId = `mcp_client_${crypto.randomBytes(12).toString("hex")}`;
  const clientName = typeof body.client_name === "string" && body.client_name.trim()
    ? body.client_name.trim().slice(0, 80)
    : "ChatGPT MCP Client";

  registeredClients.set(clientId, {
    clientId,
    clientName,
    redirectUris: validUris.slice(0, 8),
    grantTypes: ["authorization_code", "refresh_token"],
    tokenEndpointAuthMethod: "none",
    createdAt: Date.now(),
  });

  return res.status(201).json({
    client_id: clientId,
    client_name: clientName,
    redirect_uris: validUris.slice(0, 8),
    grant_types: ["authorization_code", "refresh_token"],
    response_types: ["code"],
    token_endpoint_auth_method: "none",
  });
}

export function handleOAuthAuthorizeGet(req: Request, res: Response) {
  if (!isSelfOAuthEnabled()) {
    return res.status(503).send("OAuth is not configured on this server.");
  }
  const clientId = String(req.query.client_id || "").trim();
  const redirectUri = String(req.query.redirect_uri || "").trim();
  const responseType = String(req.query.response_type || "").trim();
  const state = String(req.query.state || "").trim();
  const codeChallenge = String(req.query.code_challenge || "").trim();
  const codeChallengeMethod = String(req.query.code_challenge_method || "S256").trim();
  const scopeList = parseScopes(typeof req.query.scope === "string" ? req.query.scope : undefined);

  if (state.length > 512) {
    return res.status(400).send("Authorization state exceeds maximum length.");
  }

  const client = registeredClients.get(clientId);
  if (!client || !client.redirectUris.includes(redirectUri)) {
    return res.status(400).send("Unknown client_id or unregistered redirect_uri.");
  }
  if (responseType !== "code") {
    return res.status(400).send("Unsupported response_type; expected 'code'.");
  }
  if (!isValidPkceChallenge(codeChallenge) || codeChallengeMethod !== "S256") {
    return res.status(400).send("PKCE S256 code_challenge is required.");
  }

  const csrfToken = createCsrfToken(clientId, state);
  const scopeStr = scopeList.join(" ");

  res.setHeader("Content-Type", "text/html; charset=utf-8");
  res.setHeader("Cache-Control", "no-store");
  res.setHeader("X-Frame-Options", "DENY");
  return res.status(200).send(`<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Authorize INFDEV MCP</title>
  <style>
    body { font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; display: flex; align-items: center; justify-content: center; min-height: 100vh; margin: 0; padding: 16px; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 12px; max-width: 420px; width: 100%; padding: 24px; box-shadow: 0 20px 50px rgba(0,0,0,0.4); }
    h1 { margin: 0 0 8px; font-size: 20px; }
    p { margin: 0 0 16px; font-size: 14px; color: #94a3b8; line-height: 1.5; }
    label { display: block; font-size: 13px; margin-bottom: 6px; color: #cbd5e1; }
    input[type="password"] { width: 100%; box-sizing: border-box; padding: 10px 12px; border-radius: 8px; border: 1px solid #475569; background: #0f172a; color: #f8fafc; font-size: 14px; margin-bottom: 14px; }
    .scopes { background: #0f172a; border-radius: 8px; padding: 10px 12px; margin-bottom: 16px; font-size: 13px; color: #93c5fd; }
    button { width: 100%; padding: 11px; border-radius: 8px; border: none; background: #10b981; color: #06281e; font-weight: 700; font-size: 14px; cursor: pointer; }
  </style>
</head>
<body>
  <div class="card">
    <h1>Authorize INFDEV MCP</h1>
    <p>Client <strong>${escapeHtml(client.clientName)}</strong> requests access to your INFDEV MCP server.</p>
    <div class="scopes">Scopes: ${escapeHtml(scopeStr)}</div>
    <form method="POST" action="/oauth/authorize">
      <input type="hidden" name="client_id" value="${escapeHtml(clientId)}" />
      <input type="hidden" name="redirect_uri" value="${escapeHtml(redirectUri)}" />
      <input type="hidden" name="state" value="${escapeHtml(state)}" />
      <input type="hidden" name="code_challenge" value="${escapeHtml(codeChallenge)}" />
      <input type="hidden" name="scope" value="${escapeHtml(scopeStr)}" />
      <input type="hidden" name="csrf_token" value="${escapeHtml(csrfToken)}" />
      <label for="secret">Server Access Token or Pairing Code</label>
      <input id="secret" name="access_secret" type="password" autocomplete="off" required placeholder="MCP_AUTH_TOKEN or MCP_PAIRING_CODE" />
      <button type="submit">Approve &amp; Connect</button>
    </form>
  </div>
</body>
</html>`);
}

export function handleOAuthAuthorizePost(req: Request, res: Response) {
  if (!isSelfOAuthEnabled()) {
    return res.status(503).send("OAuth is not configured on this server.");
  }
  const ip = getClientIp(req);
  const rl = checkRateLimit("oauth-auth-post", ip, 15, 60_000);
  if (!rl.allowed) {
    res.setHeader("Retry-After", String(rl.retryAfterSec));
    return res.status(429).send("Too many authorization attempts.");
  }

  const body = req.body && typeof req.body === "object" ? req.body : {};
  const clientId = String(body.client_id || "").trim();
  const redirectUri = String(body.redirect_uri || "").trim();
  const state = String(body.state || "").trim();
  const codeChallenge = String(body.code_challenge || "").trim();
  const csrfToken = String(body.csrf_token || "").trim();
  const accessSecret = String(body.access_secret || "").trim();
  const requestedScopes = parseScopes(typeof body.scope === "string" ? body.scope : undefined);

  if (!verifyCsrfToken(csrfToken, clientId, state)) {
    return res.status(403).send("Invalid or expired authorization form token.");
  }

  const client = registeredClients.get(clientId);
  if (!client || !client.redirectUris.includes(redirectUri) || !isValidPkceChallenge(codeChallenge)) {
    return res.status(400).send("Invalid OAuth authorization request.");
  }

  const configuredToken = getMcpAuthToken();
  const configuredPairing = getMcpPairingCode();
  const isTokenValid = Boolean(configuredToken && accessSecret && timingSafeEqualStrings(accessSecret, configuredToken));
  const isPairingValid = Boolean(configuredPairing && accessSecret && timingSafeEqualStrings(accessSecret, configuredPairing));

  if (!isTokenValid && !isPairingValid) {
    return res.status(401).send("Invalid server access token or pairing code.");
  }

  // Shared bootstrap credentials authenticate the MCP connection, not a verified OWNER identity.
  // Keep every Self OAuth grant non-administrative until OWNER identity is bound to Firebase UID.
  const grantedScopes = requestedScopes.filter((s) => s !== "mcp:admin");
  const effectiveScopeStr = (grantedScopes.length > 0 ? grantedScopes : (["mcp:read"] as ToolScope[])).join(" ");

  pruneMaps();
  const code = `ac_${crypto.randomBytes(24).toString("hex")}`;
  authCodes.set(code, {
    code,
    clientId,
    redirectUri,
    codeChallenge,
    scope: effectiveScopeStr,
    subject: isTokenValid ? "oauth_token_client" : "oauth_paired_user",
    expiresAt: Date.now() + AUTH_CODE_TTL_MS,
  });

  const redirectTarget = new URL(redirectUri);
  redirectTarget.searchParams.set("code", code);
  if (state) redirectTarget.searchParams.set("state", state);
  return res.redirect(302, redirectTarget.toString());
}

export function handleOAuthToken(req: Request, res: Response) {
  if (!isSelfOAuthEnabled()) {
    return res.status(503).json({ error: "server_unavailable" });
  }
  const ip = getClientIp(req);
  const rl = checkRateLimit("oauth-token", ip, 30, 60_000);
  if (!rl.allowed) {
    res.setHeader("Retry-After", String(rl.retryAfterSec));
    return res.status(429).json({ error: "too_many_requests" });
  }

  pruneMaps();
  const body = req.body && typeof req.body === "object" ? req.body : {};
  const grantType = String(body.grant_type || "").trim();
  const baseUrl = getPublicBaseUrl(req);
  const audience = `${baseUrl}/mcp`;

  if (grantType === "authorization_code") {
    const code = String(body.code || "").trim();
    const redirectUri = String(body.redirect_uri || "").trim();
    const clientId = String(body.client_id || "").trim();
    const codeVerifier = String(body.code_verifier || "").trim();

    const rec = authCodes.get(code);
    authCodes.delete(code); // single-use
    if (!rec || Date.now() > rec.expiresAt) {
      return res.status(400).json({ error: "invalid_grant", error_description: "Authorization code invalid or expired" });
    }
    if (rec.clientId !== clientId || rec.redirectUri !== redirectUri) {
      return res.status(400).json({ error: "invalid_grant", error_description: "client_id or redirect_uri mismatch" });
    }
    const computedChallenge = crypto
      .createHash("sha256")
      .update(codeVerifier, "utf8")
      .digest("base64url");
    if (!codeVerifier || !timingSafeEqualStrings(computedChallenge, rec.codeChallenge)) {
      return res.status(400).json({ error: "invalid_grant", error_description: "PKCE code_verifier verification failed" });
    }

    const issued = issueAccessToken({
      issuer: baseUrl,
      audience,
      subject: rec.subject,
      clientId: rec.clientId,
      scope: rec.scope,
    });
    const refreshRaw = `rt_${crypto.randomBytes(32).toString("hex")}`;
    const refreshHash = crypto.createHash("sha256").update(refreshRaw).digest("hex");
    refreshTokens.set(refreshHash, {
      tokenHash: refreshHash,
      clientId: rec.clientId,
      subject: rec.subject,
      scope: rec.scope,
      expiresAt: Date.now() + REFRESH_TOKEN_TTL_MS,
    });

    res.setHeader("Cache-Control", "no-store");
    return res.status(200).json({
      access_token: issued.accessToken,
      token_type: "Bearer",
      expires_in: issued.expiresIn,
      refresh_token: refreshRaw,
      scope: rec.scope,
    });
  }

  if (grantType === "refresh_token") {
    const rawRefresh = String(body.refresh_token || "").trim();
    const clientId = String(body.client_id || "").trim();
    if (!rawRefresh) {
      return res.status(400).json({ error: "invalid_request", error_description: "refresh_token is required" });
    }
    const refreshHash = crypto.createHash("sha256").update(rawRefresh).digest("hex");
    const rec = refreshTokens.get(refreshHash);
    refreshTokens.delete(refreshHash); // rotate
    if (!rec || Date.now() > rec.expiresAt) {
      return res.status(400).json({ error: "invalid_grant", error_description: "Refresh token invalid or expired" });
    }
    if (clientId && rec.clientId !== clientId) {
      return res.status(400).json({ error: "invalid_grant", error_description: "client_id mismatch" });
    }

    const issued = issueAccessToken({
      issuer: baseUrl,
      audience,
      subject: rec.subject,
      clientId: rec.clientId,
      scope: rec.scope,
    });
    const nextRefresh = `rt_${crypto.randomBytes(32).toString("hex")}`;
    const nextHash = crypto.createHash("sha256").update(nextRefresh).digest("hex");
    refreshTokens.set(nextHash, {
      tokenHash: nextHash,
      clientId: rec.clientId,
      subject: rec.subject,
      scope: rec.scope,
      expiresAt: Date.now() + REFRESH_TOKEN_TTL_MS,
    });

    res.setHeader("Cache-Control", "no-store");
    return res.status(200).json({
      access_token: issued.accessToken,
      token_type: "Bearer",
      expires_in: issued.expiresIn,
      refresh_token: nextRefresh,
      scope: rec.scope,
    });
  }

  return res.status(400).json({ error: "unsupported_grant_type" });
}

export function handleOAuthRevoke(req: Request, res: Response) {
  if (!isSelfOAuthEnabled()) {
    return res.status(503).json({ error: "server_unavailable" });
  }
  const token = String(req.body?.token || "").trim();
  const baseUrl = getPublicBaseUrl(req);
  if (token) {
    revokeAccessToken(token, {
      expectedIssuer: baseUrl,
      expectedAudience: `${baseUrl}/mcp`,
    });
    const hash = crypto.createHash("sha256").update(token).digest("hex");
    refreshTokens.delete(hash);
  }
  res.setHeader("Cache-Control", "no-store");
  return res.status(200).json({ revoked: true });
}

export function registerOAuthClientForTests(clientId: string, redirectUri: string) {
  registeredClients.set(clientId, {
    clientId,
    clientName: "Test Client",
    redirectUris: [redirectUri],
    grantTypes: ["authorization_code", "refresh_token"],
    tokenEndpointAuthMethod: "none",
    createdAt: Date.now(),
  });
}

export function resetSelfOAuthStateForTests(): void {
  registeredClients.clear();
  authCodes.clear();
  refreshTokens.clear();
  revokedJtis.clear();
}
