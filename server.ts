import express from "express";
import path from "path";
import { fileURLToPath } from "url";
import { GoogleGenAI, ThinkingLevel, Type } from "@google/genai";
import {
  getPublicMcpDiscoverySummary,
  handleMcpJsonRpc,
  MCP_PROTOCOL_SERVER_INFO,
} from "./services/mcp/protocolServer";
import {
  handleOAuthAuthorizeGet,
  handleOAuthAuthorizePost,
  handleOAuthRegister,
  handleOAuthRevoke,
  handleOAuthToken,
  handleWellKnownAuthorizationServer,
  handleWellKnownOpenIdConfiguration,
  handleWellKnownProtectedResource,
} from "./services/mcp/oauthProvider";
import { mcpSessions } from "./services/mcp/sessionManager";
import { mcpRegistry } from "./services/mcp/toolRegistry";
import {
  McpAuthContext,
  SUPPORTED_MCP_PROTOCOL_VERSIONS,
} from "./services/mcp/types";
import {
  consumeBridgeSseTicket,
  createBridgePairingSession,
  dispatchGameCommand,
  getBridgeStatus,
  getBridgeTelemetry,
  McpGameCommandAction,
  registerGameBridgeClient,
  submitGameBridgeResult,
  unpairGameBridgeClient,
  updateBridgeWorldMeta,
} from "./services/mcpBridge";
import { mcpSessionMemory } from "./services/mcpSessionMemory";
import {
  applyCorsHeadersIfAllowlisted,
  checkRateLimit,
  extractBearerToken,
  getAuth0Audience,
  getAuth0Domain,
  getClientIp,
  getGeminiMaxRpm,
  getMcpAllowedEmail,
  getMcpPairingCode,
  isAuthorizedInternalOrMcpCaller,
  isGeminiGoogleAuthRequired,
  issueGameSession,
  requireGameSession,
  requireMcpAuth,
  resolveMcpOAuthConfig,
  timingSafeEqualStrings,
  verifyBrowserSameOrigin,
  verifyFirebaseIdToken,
  verifyGameSessionToken,
} from "./services/serverSecurity";
import { fetchAndSanitizeWebPage, fetchAndValidateFavicon } from "./services/webViewerService";
import { getConfiguredOwnerUid, setManagedUserRole } from "./services/ownerRoleService";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const rawEnvPort = Number(process.env.PORT || 3000);
const PORT = Number.isInteger(rawEnvPort) && rawEnvPort > 0 && rawEnvPort <= 65535 ? rawEnvPort : 3000;
const ACTIVE_GEMINI_FLASH_MODEL = "gemini-4-hydrogen";

function createGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY || process.env.API_KEY;
  if (!apiKey) return null;
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        "User-Agent": "aistudio-build",
      },
    },
  });
}

function classifyGeminiError(error: unknown): { status: number; message: string; raw: string } {
  const err = error as any;
  const rawMsg = err instanceof Error ? err.message : String(error || "Gemini API error");
  const statusCode = Number(err?.status || err?.code || 500);
  const lower = rawMsg.toLowerCase();
  if (lower.includes("leaked")) {
    return {
      status: 403,
      message: "La API key de Gemini fue reportada como filtrada o bloqueada. Genera una nueva clave en Settings > Secrets.",
      raw: rawMsg,
    };
  }
  if (
    rawMsg.includes("PERMISSION_DENIED") ||
    rawMsg.includes("API_KEY_INVALID") ||
    lower.includes("api key not valid") ||
    lower.includes("api_key_invalid") ||
    statusCode === 403
  ) {
    return {
      status: 403,
      message: "API key de Gemini inválida o sin permisos. Verifica tu clave en Settings > Secrets.",
      raw: rawMsg,
    };
  }
  if (rawMsg.includes("RESOURCE_EXHAUSTED") || statusCode === 429) {
    return {
      status: 429,
      message: "Cuota de Gemini alcanzada temporalmente (429). Reintentando aprendizaje autónomo.",
      raw: rawMsg,
    };
  }
  if (rawMsg.includes("NOT_FOUND") || statusCode === 404) {
    return {
      status: 404,
      message: `Modelo ${ACTIVE_GEMINI_FLASH_MODEL} no disponible en esta cuenta.`,
      raw: rawMsg,
    };
  }
  return {
    status: statusCode >= 400 && statusCode < 600 ? statusCode : 500,
    message: rawMsg.slice(0, 240),
    raw: rawMsg,
  };
}

async function authorizeGeminiRequest(
  req: express.Request,
  res: express.Response,
  options: {
    namespace: string;
    sessionMaxPerMin: number;
    ipMaxPerMin: number;
    consumeGlobalQuota: boolean;
  }
): Promise<boolean> {
  const originCheck = verifyBrowserSameOrigin(req);
  if (!originCheck.ok) {
    res.status(403).json({ ok: false, error: originCheck.reason || "Forbidden origin" });
    return false;
  }

  const session = requireGameSession(req, res);
  if (!session) return false;

  if (isGeminiGoogleAuthRequired()) {
    const firebaseToken = String(req.headers["x-firebase-id-token"] || "").trim();
    const verified = await verifyFirebaseIdToken(firebaseToken);
    if (!verified) {
      res.status(401).json({
        ok: false,
        error: "Se requiere iniciar sesión con Google para usar las funciones de Gemini en este servidor.",
      });
      return false;
    }
  }

  const ip = getClientIp(req);
  const sessionRl = checkRateLimit(`${options.namespace}:sess`, session.sessionId, options.sessionMaxPerMin, 60_000);
  if (!sessionRl.allowed) {
    res.setHeader("Retry-After", String(sessionRl.retryAfterSec));
    res.status(429).json({
      ok: false,
      error: `Demasiadas solicitudes a Gemini. Espera ${sessionRl.retryAfterSec}s.`,
    });
    return false;
  }

  const ipRl = checkRateLimit(`${options.namespace}:ip`, ip, options.ipMaxPerMin, 60_000);
  if (!ipRl.allowed) {
    res.setHeader("Retry-After", String(ipRl.retryAfterSec));
    res.status(429).json({
      ok: false,
      error: `Límite temporal por IP alcanzado. Espera ${ipRl.retryAfterSec}s.`,
    });
    return false;
  }

  if (options.consumeGlobalQuota) {
    const globalRl = checkRateLimit("gemini:global", "all", getGeminiMaxRpm(), 60_000);
    if (!globalRl.allowed) {
      res.setHeader("Retry-After", String(globalRl.retryAfterSec));
      res.status(429).json({
        ok: false,
        error: "Capacidad global de Gemini temporalmente saturada. Intenta de nuevo en unos segundos.",
      });
      return false;
    }
  }

  return true;
}

async function startServer() {
  const app = express();
  // Required behind Render's TLS reverse proxy so req.ip and X-Forwarded-* resolve accurately
  app.set("trust proxy", 1);
  app.disable("x-powered-by");

  app.use((_req, res, next) => {
    res.setHeader("X-Content-Type-Options", "nosniff");
    res.setHeader("Referrer-Policy", "strict-origin-when-cross-origin");
    res.setHeader("X-DNS-Prefetch-Control", "off");
    next();
  });

  app.use(express.json({ limit: "1mb" }));
  app.use(express.urlencoded({ extended: false, limit: "64kb" }));

  // Render health check endpoint (no secrets exposed)
  app.get("/healthz", (_req, res) => {
    const summary = getPublicMcpDiscoverySummary();
    const oauthCfg = resolveMcpOAuthConfig();
    res.status(200).json({
      ok: oauthCfg.mode !== "invalid",
      status: oauthCfg.mode === "invalid" ? "misconfigured" : "healthy",
      uptimeSec: Math.round(process.uptime()),
      toolsCount: summary.toolsCount,
      oauthConfigured: oauthCfg.oauthConfigured,
      oauthMode: oauthCfg.mode,
    });
  });

  // Owner-only role management. Never accepts an OWNER assignment.
  app.post("/api/admin/user-role", async (req, res) => {
    const originCheck = verifyBrowserSameOrigin(req);
    if (!originCheck.ok) {
      return res.status(403).json({ ok: false, error: "Origen no permitido." });
    }

    const firebaseToken = String(req.headers["x-firebase-id-token"] || "").trim();
    const verified = await verifyFirebaseIdToken(firebaseToken);
    if (!verified) {
      return res.status(401).json({ ok: false, error: "Se requiere una sesión válida de Firebase." });
    }

    const ownerUid = getConfiguredOwnerUid();
    if (!ownerUid || verified.uid !== ownerUid) {
      return res.status(403).json({ ok: false, error: "Solo el propietario puede administrar STAFF." });
    }

    const rateLimit = checkRateLimit("owner-role-admin", verified.uid, 20, 60_000);
    if (!rateLimit.allowed) {
      res.setHeader("Retry-After", String(rateLimit.retryAfterSec));
      return res.status(429).json({ ok: false, error: "Demasiadas modificaciones de roles. Intenta más tarde." });
    }

    const body = req.body && typeof req.body === "object" ? req.body : {};
    const targetUid = typeof body.targetUid === "string" ? body.targetUid.trim() : "";
    const role = body.role;
    if (!targetUid || targetUid === verified.uid) {
      return res.status(400).json({ ok: false, error: "No puedes modificar tu propio rol." });
    }
    if (role !== "staff" && role !== "user") {
      return res.status(400).json({ ok: false, error: "Solo se permite asignar o retirar STAFF." });
    }

    const result = await setManagedUserRole(targetUid, role);
    if (!result.ok) {
      return res.status(503).json({ ok: false, error: result.error });
    }
    return res.status(200).json({ ok: true, uid: targetUid, role });
  });

  // Public Glama domain verification endpoint (must stay public for Glama connector verification)
  app.get("/.well-known/glama.json", (_req, res) => {
    res.setHeader("Access-Control-Allow-Origin", "*");
    res.type("application/json").json({
      "$schema": "https://glama.ai/mcp/schemas/connector.json",
      claim: "glama_claim_FBrvf61EXYWCv0elw4i9_12OHF4rd4PB",
    });
  });

  // --- OAuth 2.0 Protected Resource & Authorization Server Metadata (RFC 9728 / RFC 8414) ---
  app.options("/.well-known/oauth-protected-resource", (_req, res) => {
    res.setHeader("Access-Control-Allow-Origin", "*");
    res.setHeader("Access-Control-Allow-Methods", "GET, OPTIONS");
    res.setHeader("Access-Control-Allow-Headers", "Content-Type, Authorization, Accept");
    return res.status(204).end();
  });

  app.get("/.well-known/oauth-protected-resource", handleWellKnownProtectedResource);

  app.options("/.well-known/oauth-authorization-server", (_req, res) => {
    res.setHeader("Access-Control-Allow-Origin", "*");
    res.setHeader("Access-Control-Allow-Methods", "GET, OPTIONS");
    res.setHeader("Access-Control-Allow-Headers", "Content-Type, Authorization, Accept");
    return res.status(204).end();
  });

  app.get("/.well-known/oauth-authorization-server", handleWellKnownAuthorizationServer);

  app.options("/.well-known/openid-configuration", (_req, res) => {
    res.setHeader("Access-Control-Allow-Origin", "*");
    res.setHeader("Access-Control-Allow-Methods", "GET, OPTIONS");
    res.setHeader("Access-Control-Allow-Headers", "Content-Type, Authorization, Accept");
    return res.status(204).end();
  });

  app.get("/.well-known/openid-configuration", handleWellKnownOpenIdConfiguration);

  // --- Self-Hosted OAuth 2.0 + PKCE + Dynamic Client Registration (for ChatGPT Custom Connectors) ---
  app.post("/oauth/register", handleOAuthRegister);
  app.get("/oauth/authorize", handleOAuthAuthorizeGet);
  app.post("/oauth/authorize", handleOAuthAuthorizePost);
  app.post("/oauth/token", handleOAuthToken);
  app.post("/oauth/revoke", handleOAuthRevoke);

  // --- Remote Streamable HTTP & SSE MCP Endpoint ---
  app.options("/mcp", (req, res) => {
    applyCorsHeadersIfAllowlisted(
      req,
      res,
      "GET, POST, DELETE, OPTIONS",
      "Content-Type, Authorization, Mcp-Session-Id, MCP-Protocol-Version, Accept, Last-Event-ID"
    );
    res.setHeader("Access-Control-Expose-Headers", "WWW-Authenticate, Mcp-Session-Id, MCP-Protocol-Version");
    res.setHeader("Allow", "GET, POST, DELETE, OPTIONS");
    return res.status(204).end();
  });

  app.get("/mcp", async (req, res) => {
    applyCorsHeadersIfAllowlisted(
      req,
      res,
      "GET, POST, DELETE, OPTIONS",
      "Content-Type, Authorization, Mcp-Session-Id, MCP-Protocol-Version, Accept, Last-Event-ID"
    );
    res.setHeader("Access-Control-Expose-Headers", "WWW-Authenticate, Mcp-Session-Id, MCP-Protocol-Version");
    if (!(await requireMcpAuth(req, res, { isPost: false }))) return;

    const authCtx = (req as any).mcpAuthContext as McpAuthContext;
    const requestedSessionId = typeof req.headers["mcp-session-id"] === "string"
      ? req.headers["mcp-session-id"].trim()
      : "";
    const accept = String(req.headers.accept || "");

    if (accept.includes("text/event-stream")) {
      let sid = requestedSessionId;
      if (sid) {
        const owned = mcpSessions.getOwnedSession(sid, authCtx);
        if (owned.forbidden) {
          return res.status(403).json({ ok: false, error: "Forbidden: MCP session belongs to another caller." });
        }
        if (!owned.session) {
          return res.status(404).json({ ok: false, error: "MCP session not found or expired." });
        }
      } else {
        const created = mcpSessions.createSession({
          transport: "streamable-http",
          auth: authCtx,
        });
        sid = created.sessionId;
      }

      const detach = mcpSessions.attachSseStream(sid, res, `/mcp`);
      req.on("close", detach);
      return;
    }

    const summary = getPublicMcpDiscoverySummary();
    const oauthCfg = resolveMcpOAuthConfig();
    const authInfo =
      oauthCfg.mode === "self"
        ? { type: "oauth2_pkce_or_bearer", provider: "self_oauth", mode: "self", metadata: "/.well-known/oauth-protected-resource" }
        : oauthCfg.mode === "auth0"
          ? { type: "oauth2_bearer", provider: "auth0", mode: "auth0", domain: getAuth0Domain(), metadata: "/.well-known/oauth-protected-resource" }
          : oauthCfg.mode === "dual"
            ? {
                type: "oauth2_pkce_and_auth0",
                provider: "dual",
                mode: "dual",
                primaryOAuth: "self_oauth",
                auth0Domain: getAuth0Domain(),
                metadata: "/.well-known/oauth-protected-resource",
              }
            : { type: "bearer_pre_shared", provider: "bearer", mode: oauthCfg.mode };

    return res.json({
      ...summary,
      transport: "streamable-http",
      serverInfo: MCP_PROTOCOL_SERVER_INFO,
      auth: authInfo,
      tools: mcpRegistry.listTools({ auth: authCtx }).map((t) => t.name),
      resources: mcpRegistry.listResources().map((r) => r.uri),
      resourceTemplates: mcpRegistry.listResourceTemplates().map((rt) => rt.uriTemplate),
      prompts: mcpRegistry.listPrompts().map((p) => p.name),
    });
  });

  app.post("/mcp", async (req, res) => {
    applyCorsHeadersIfAllowlisted(
      req,
      res,
      "GET, POST, DELETE, OPTIONS",
      "Content-Type, Authorization, Mcp-Session-Id, MCP-Protocol-Version, Accept, Last-Event-ID"
    );
    res.setHeader("Access-Control-Expose-Headers", "WWW-Authenticate, Mcp-Session-Id, MCP-Protocol-Version");

    const payload = req.body;
    if (!(await requireMcpAuth(req, res, { isPost: true, jsonRpcId: payload?.id ?? null }))) return;
    const authCtx = (req as any).mcpAuthContext as McpAuthContext;

    const protoHeader = typeof req.headers["mcp-protocol-version"] === "string"
      ? req.headers["mcp-protocol-version"].trim()
      : "";
    if (protoHeader && !(SUPPORTED_MCP_PROTOCOL_VERSIONS as readonly string[]).includes(protoHeader)) {
      return res.status(400).json({
        jsonrpc: "2.0",
        id: payload?.id ?? null,
        error: {
          code: -32600,
          message: `Unsupported MCP-Protocol-Version "${protoHeader}". Supported: ${SUPPORTED_MCP_PROTOCOL_VERSIONS.join(", ")}`,
        },
      });
    }

    if (!payload || typeof payload !== "object") {
      return res.status(400).json({
        jsonrpc: "2.0",
        id: null,
        error: { code: -32600, message: "Invalid JSON-RPC request body" },
      });
    }

    const headerSessionId = typeof req.headers["mcp-session-id"] === "string"
      ? req.headers["mcp-session-id"].trim()
      : "";
    const firstMethod = Array.isArray(payload) ? payload[0]?.method : payload.method;

    let resolvedHeaderSessionProtocol = protoHeader || "";
    if (headerSessionId && firstMethod !== "initialize") {
      const owned = mcpSessions.getOwnedSession(headerSessionId, authCtx);
      if (owned.forbidden) {
        return res.status(403).json({
          jsonrpc: "2.0",
          id: payload?.id ?? null,
          error: { code: -32001, message: "Forbidden: session belongs to a different authenticated subject" },
        });
      }
      if (!owned.session) {
        return res.status(404).json({
          jsonrpc: "2.0",
          id: payload?.id ?? null,
          error: { code: -32001, message: "Session not found or expired" },
        });
      }
      resolvedHeaderSessionProtocol = owned.session.protocolVersion;
    }

    const wantsEventStream = String(req.headers.accept || "").includes("text/event-stream") &&
      !Array.isArray(payload) &&
      payload?.method === "tools/call";

    try {
      if (Array.isArray(payload)) {
        if (payload.length === 0 || payload.length > 25) {
          return res.status(400).json({
            jsonrpc: "2.0",
            id: null,
            error: { code: -32600, message: "Batch request must contain between 1 and 25 items" },
          });
        }
        let resolvedSid = headerSessionId || undefined;
        let resolvedProto: string | undefined;
        const responses = [];
        for (const item of payload) {
          const outcome = await handleMcpJsonRpc(item, {
            sessionId: resolvedSid,
            transport: "streamable-http",
            auth: authCtx,
          });
          if (outcome.sessionId) resolvedSid = outcome.sessionId;
          if (outcome.protocolVersion) resolvedProto = outcome.protocolVersion;
          if (outcome.response) responses.push(outcome.response);
        }
        if (resolvedSid) res.setHeader("Mcp-Session-Id", resolvedSid);
        if (resolvedProto) res.setHeader("MCP-Protocol-Version", resolvedProto);
        if (responses.length === 0) return res.status(202).end();
        return res.json(responses);
      }

      if (wantsEventStream) {
        res.setHeader("Content-Type", "text/event-stream");
        res.setHeader("Cache-Control", "no-cache, no-transform");
        res.setHeader("Connection", "keep-alive");
        res.setHeader("X-Accel-Buffering", "no");
        if (headerSessionId) res.setHeader("Mcp-Session-Id", headerSessionId);
        if (resolvedHeaderSessionProtocol) res.setHeader("MCP-Protocol-Version", resolvedHeaderSessionProtocol);

        const outcome = await handleMcpJsonRpc(payload, {
          sessionId: headerSessionId || undefined,
          transport: "streamable-http",
          auth: authCtx,
          onNotification: (notification) => {
            if (!res.writableEnded && !res.destroyed) {
              res.write(`event: message\ndata: ${JSON.stringify(notification)}\n\n`);
            }
          },
        });
        if (!res.headersSent) {
          if (outcome.sessionId) res.setHeader("Mcp-Session-Id", outcome.sessionId);
          if (outcome.protocolVersion) res.setHeader("MCP-Protocol-Version", outcome.protocolVersion);
        }
        if (outcome.response && !res.writableEnded) {
          res.write(`event: message\ndata: ${JSON.stringify(outcome.response)}\n\n`);
        }
        return res.end();
      }

      const outcome = await handleMcpJsonRpc(payload, {
        sessionId: headerSessionId || undefined,
        transport: "streamable-http",
        auth: authCtx,
      });
      if (outcome.sessionId) res.setHeader("Mcp-Session-Id", outcome.sessionId);
      if (outcome.protocolVersion) res.setHeader("MCP-Protocol-Version", outcome.protocolVersion);
      if (!outcome.response) return res.status(202).end();
      return res.json(outcome.response);
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Internal MCP error";
      return res.status(500).json({
        jsonrpc: "2.0",
        id: payload?.id ?? null,
        error: { code: -32603, message: msg },
      });
    }
  });

  app.delete("/mcp", async (req, res) => {
    applyCorsHeadersIfAllowlisted(
      req,
      res,
      "GET, POST, DELETE, OPTIONS",
      "Content-Type, Authorization, Mcp-Session-Id, MCP-Protocol-Version, Accept"
    );
    if (!(await requireMcpAuth(req, res, { isPost: false }))) return;
    const authCtx = (req as any).mcpAuthContext as McpAuthContext;
    const sid = typeof req.headers["mcp-session-id"] === "string" ? req.headers["mcp-session-id"].trim() : "";
    if (!sid) {
      return res.status(400).json({ ok: false, error: "Mcp-Session-Id header is required for DELETE /mcp" });
    }
    const owned = mcpSessions.getOwnedSession(sid, authCtx);
    if (owned.forbidden) {
      return res.status(403).json({ ok: false, error: "Forbidden: session belongs to another caller" });
    }
    if (!owned.session) {
      return res.status(404).json({ ok: false, error: "Session not found or already closed" });
    }
    mcpSessions.terminateSession(sid, "client_delete");
    return res.status(204).end();
  });

  // --- Legacy HTTP+SSE Transport Compatibility Routes (/sse + /messages) ---
  app.get("/sse", async (req, res) => {
    applyCorsHeadersIfAllowlisted(req, res, "GET, OPTIONS", "Content-Type, Authorization, Accept");
    if (!(await requireMcpAuth(req, res, { isPost: false }))) return;
    const authCtx = (req as any).mcpAuthContext as McpAuthContext;
    const session = mcpSessions.createSession({
      transport: "sse",
      auth: authCtx,
    });
    const detach = mcpSessions.attachSseStream(
      session.sessionId,
      res,
      `/messages?sessionId=${encodeURIComponent(session.sessionId)}`
    );
    req.on("close", detach);
  });

  app.post("/messages", async (req, res) => {
    applyCorsHeadersIfAllowlisted(req, res, "POST, OPTIONS", "Content-Type, Authorization");
    const payload = req.body;
    if (!(await requireMcpAuth(req, res, { isPost: true, jsonRpcId: payload?.id ?? null }))) return;
    const authCtx = (req as any).mcpAuthContext as McpAuthContext;
    const sid = typeof req.query.sessionId === "string"
      ? req.query.sessionId.trim()
      : typeof req.headers["mcp-session-id"] === "string"
        ? req.headers["mcp-session-id"].trim()
        : "";
    if (!sid) {
      return res.status(400).json({ ok: false, error: "Missing sessionId query parameter" });
    }
    const owned = mcpSessions.getOwnedSession(sid, authCtx);
    if (owned.forbidden) {
      return res.status(403).json({ ok: false, error: "Forbidden session" });
    }
    if (!owned.session) {
      return res.status(404).json({ ok: false, error: "SSE session not found or expired" });
    }

    const outcome = await handleMcpJsonRpc(payload, {
      sessionId: sid,
      transport: "sse",
      auth: authCtx,
    });
    if (outcome.response) {
      mcpSessions.sendNotification(sid, outcome.response as any);
    }
    return res.status(202).json({ accepted: true });
  });

  // --- Ephemeral Game Session Minting (no server secrets shipped in browser JS) ---
  app.post("/api/game-session", (req, res) => {
    const originCheck = verifyBrowserSameOrigin(req);
    if (!originCheck.ok) {
      return res.status(403).json({ ok: false, error: originCheck.reason || "Forbidden origin" });
    }
    const ip = getClientIp(req);
    const rl = checkRateLimit("game-session", ip, 25, 60_000);
    if (!rl.allowed) {
      res.setHeader("Retry-After", String(rl.retryAfterSec));
      return res.status(429).json({ ok: false, error: "Too many session requests" });
    }

    const issued = issueGameSession(req);
    return res.json({
      ok: true,
      token: issued.token,
      expiresAt: issued.expiresAt,
      pairingRequired: issued.pairingRequired,
    });
  });

  // --- MCP Browser Game Bridge (Secure Pairing + Single-Use SSE Ticket + Bearer Result Auth) ---
  app.get("/api/mcp-bridge/status", async (req, res) => {
    const isMcpOrLoopback = await isAuthorizedInternalOrMcpCaller(req);
    const bearer = extractBearerToken(req);
    const hasGameSession = Boolean(bearer && verifyGameSessionToken(bearer));
    if (!isMcpOrLoopback && !hasGameSession) {
      return res.status(401).json({ ok: false, error: "Unauthorized" });
    }
    return res.json(getBridgeStatus());
  });

  app.post("/api/mcp-bridge/pair", async (req, res) => {
    const originCheck = verifyBrowserSameOrigin(req);
    if (!originCheck.ok) {
      return res.status(403).json({ ok: false, error: originCheck.reason || "Forbidden origin" });
    }
    const session = requireGameSession(req, res);
    if (!session) return;

    const ip = getClientIp(req);
    const rl = checkRateLimit("mcp-pair", `${ip}:${session.sessionId}`, 20, 60_000);
    if (!rl.allowed) {
      res.setHeader("Retry-After", String(rl.retryAfterSec));
      return res.status(429).json({ ok: false, error: "Too many bridge pairing requests" });
    }

    const body = req.body && typeof req.body === "object" ? req.body : {};
    const pairingCode = typeof body.pairingCode === "string" ? body.pairingCode.trim() : "";
    const resumeToken = typeof body.resumeToken === "string" ? body.resumeToken.trim() : undefined;

    const requiredPairingCode = getMcpPairingCode();
    const allowedEmail = getMcpAllowedEmail();
    let pairingOverride = false;

    if (requiredPairingCode || allowedEmail) {
      let authorized = false;

      if (requiredPairingCode && pairingCode && timingSafeEqualStrings(pairingCode, requiredPairingCode)) {
        authorized = true;
        pairingOverride = true;
      }

      if (!authorized && allowedEmail) {
        const firebaseToken = String(req.headers["x-firebase-id-token"] || body.firebaseIdToken || "").trim();
        const verified = await verifyFirebaseIdToken(firebaseToken);
        if (verified && verified.emailVerified && verified.email === allowedEmail) {
          authorized = true;
          pairingOverride = true;
        }
      }

      if (!authorized) {
        return res.status(403).json({
          ok: false,
          pairingRequired: true,
          error: "Pairing authorization required (use /mcppair <code> or sign in with the authorized Google account).",
        });
      }
    }

    const paired = createBridgePairingSession({
      gameSessionId: session.sessionId,
      resumeToken,
      overrideLock: pairingOverride,
      worldMeta: {
        worldId: typeof body.worldId === "string" ? body.worldId : null,
        worldName: typeof body.worldName === "string" ? body.worldName : null,
        dimension: typeof body.dimension === "string" ? body.dimension : null,
        gameMode: typeof body.gameMode === "string" ? body.gameMode : null,
        isPlaying: body.isPlaying === true || Boolean(body.worldId),
      },
    });

    if (!paired.ok) {
      return res.status(paired.status || 409).json({ ok: false, error: paired.error || "Pairing rejected" });
    }

    return res.json({
      ok: true,
      clientId: paired.clientId,
      sseTicket: paired.sseTicket,
      bridgeToken: paired.bridgeToken,
      resumeToken: paired.resumeToken,
      expiresInMs: paired.expiresInMs,
    });
  });

  app.get("/api/mcp-bridge/events", (req, res) => {
    const clientId = typeof req.query.clientId === "string" ? req.query.clientId.trim() : "";
    const ticket = typeof req.query.ticket === "string" ? req.query.ticket.trim() : "";

    if (!clientId || !ticket) {
      return res.status(401).json({ ok: false, error: "Missing bridge clientId or single-use SSE ticket" });
    }

    const paired = consumeBridgeSseTicket(clientId, ticket);
    if (!paired) {
      return res.status(401).json({ ok: false, error: "Invalid, expired, or already used SSE pairing ticket" });
    }

    const cleanup = registerGameBridgeClient(paired.clientId, res, {
      bridgeToken: paired.bridgeToken,
      resumeToken: paired.resumeToken,
      gameSessionId: paired.gameSessionId,
      worldMeta: paired.worldMeta,
    });
    req.on("close", cleanup);
  });

  app.post("/api/mcp-bridge/result", (req, res) => {
    const ip = getClientIp(req);
    const rl = checkRateLimit("mcp-result", ip, 240, 60_000);
    if (!rl.allowed) {
      res.setHeader("Retry-After", String(rl.retryAfterSec));
      return res.status(429).json({ ok: false, error: "Too many bridge result submissions" });
    }

    const bridgeToken = extractBearerToken(req);
    if (!bridgeToken) {
      return res.status(401).json({ ok: false, error: "Unauthorized: missing bridge Bearer token" });
    }

    const { requestId, clientId, ok, data, error } = req.body || {};
    if (
      typeof requestId !== "string" ||
      typeof clientId !== "string" ||
      requestId.length === 0 ||
      requestId.length > 128 ||
      clientId.length === 0 ||
      clientId.length > 128
    ) {
      return res.status(400).json({ ok: false, error: "Invalid requestId or clientId" });
    }

    const outcome = submitGameBridgeResult(requestId, clientId, bridgeToken, {
      ok: Boolean(ok),
      data,
      error: typeof error === "string" ? error.slice(0, 1000) : undefined,
    });

    if (!outcome.accepted) {
      if (outcome.reason === "unauthorized") {
        return res.status(401).json({ accepted: false, error: "Unauthorized bridge client or token" });
      }
      return res.status(404).json({ accepted: false, error: "Pending request not found or expired" });
    }

    return res.status(200).json({ accepted: true });
  });

  app.post("/api/mcp-bridge/unpair", (req, res) => {
    const bridgeToken = extractBearerToken(req);
    const clientId = typeof req.body?.clientId === "string" ? req.body.clientId.trim() : "";
    if (!bridgeToken || !clientId) {
      return res.status(401).json({ ok: false, error: "Unauthorized" });
    }
    const unpaired = unpairGameBridgeClient(clientId, bridgeToken);
    return res.status(unpaired ? 200 : 404).json({ ok: unpaired });
  });

  // Diagnostic ping endpoint for measuring round-trip latency
  app.get("/api/mcp-bridge/ping", (_req, res) => {
    return res.json({ ok: true, timestamp: Date.now() });
  });

  // Bridge telemetry endpoint for live diagnostics
  app.get("/api/mcp-bridge/telemetry", async (req, res) => {
    const isMcpOrLoopback = await isAuthorizedInternalOrMcpCaller(req);
    const bearer = extractBearerToken(req);
    const hasGameSession = Boolean(bearer && verifyGameSessionToken(bearer));
    if (!isMcpOrLoopback && !hasGameSession) {
      return res.status(401).json({ ok: false, error: "Unauthorized" });
    }
    const summary = getPublicMcpDiscoverySummary();
    const oauthCfg = resolveMcpOAuthConfig();
    return res.json({
      ...getBridgeTelemetry(),
      toolsCount: summary.toolsCount,
      oauthConfigured: oauthCfg.oauthConfigured,
      oauthMode: oauthCfg.mode,
    });
  });

  // Dynamic world metadata update without dropping the SSE connection
  app.post("/api/mcp-bridge/meta", (req, res) => {
    const bridgeToken = extractBearerToken(req);
    const { clientId, ...meta } = req.body || {};
    if (!bridgeToken || !clientId) {
      return res.status(401).json({ ok: false, error: "Unauthorized" });
    }
    const updated = updateBridgeWorldMeta(clientId, bridgeToken, meta);
    return res.status(updated ? 200 : 404).json({ ok: updated });
  });

  app.get("/api/mcp-bridge/memory", async (req, res) => {
    if (!(await isAuthorizedInternalOrMcpCaller(req))) {
      return res.status(401).json({ ok: false, error: "Unauthorized: valid MCP_AUTH_TOKEN, OAuth JWT or local loopback required" });
    }
    return res.json(mcpSessionMemory.getSnapshot());
  });

  app.post("/api/mcp-bridge/command", async (req, res) => {
    if (!(await isAuthorizedInternalOrMcpCaller(req))) {
      return res.status(401).json({ ok: false, error: "Unauthorized: valid MCP_AUTH_TOKEN, OAuth JWT or local loopback required" });
    }

    const { action, params, timeoutMs } = req.body || {};
    const validActions = new Set<McpGameCommandAction>([
      "get_player_state",
      "move_player",
      "look_around",
      "attack",
      "place_block",
      "interact",
      "observe_environment",
      "get_inventory",
      "select_item",
      "get_nearby_entities",
      "get_block_at",
      "break_block",
      "get_survival_status",
      "craft_item",
      "control_autonomous_agent",
      "get_autonomous_agent_status",
      "pause_autonomous_agent",
      "resume_autonomous_agent",
      "stop_autonomous_agent",
      "set_autonomous_agent_goal",
      "get_autonomous_agent_tasks",
      "get_autonomous_agent_memory",
      "get_autonomous_agent_telemetry",
      "get_autonomous_agent_decision",
      "break_block_at",
      "place_block_at",
      "inspect_block",
      "get_block_neighbors",
      "break_blocks_area",
      "place_blocks_sequence",
      "mine_block_direction",
      "get_reachable_positions",
      "interact_with_block_at",
      "verify_block_action",
      "open_furnace",
      "put_furnace_input",
      "put_furnace_fuel",
      "collect_furnace_output",
      "get_furnace_status",
      "cook_item",
      "open_chest",
      "close_chest",
      "get_chest_contents",
      "deposit_item",
      "withdraw_item",
      "transfer_items",
      "find_nearby_chests",
      "get_crafting_recipes",
      "craft_from_inventory",
      "organize_inventory",
      "find_item_storage",
      "get_world_state",
      "get_dimension_info",
      "get_active_players",
      "get_game_events",
      "get_system_compatibility",
    ]);
    if (typeof action !== "string" || !validActions.has(action as McpGameCommandAction)) {
      return res.status(400).json({ ok: false, error: "Invalid bridge action" });
    }

    const safeTimeout =
      typeof timeoutMs === "number" && Number.isFinite(timeoutMs)
        ? Math.max(1000, Math.min(20000, Math.round(timeoutMs)))
        : 6000;

    const result = await dispatchGameCommand(
      action as McpGameCommandAction,
      params && typeof params === "object" && !Array.isArray(params) ? params : {},
      safeTimeout
    );
    return res.status(result.ok ? 200 : 503).json(result);
  });

  // --- Protected Gemini API Proxy Routes ---
  app.get("/api/gemini/status", async (req, res) => {
    const allowed = await authorizeGeminiRequest(req, res, {
      namespace: "gemini-status",
      sessionMaxPerMin: 60,
      ipMaxPerMin: 90,
      consumeGlobalQuota: false,
    });
    if (!allowed) return;

    const hasKey = Boolean(process.env.GEMINI_API_KEY || process.env.API_KEY);
    return res.json({
      configured: hasKey,
      model: ACTIVE_GEMINI_FLASH_MODEL,
      requestedFamily: "gemini-flash",
    });
  });

  app.post("/api/gemini/agent-step", async (req, res) => {
    const allowed = await authorizeGeminiRequest(req, res, {
      namespace: "gemini-agent",
      sessionMaxPerMin: 24,
      ipMaxPerMin: 40,
      consumeGlobalQuota: true,
    });
    if (!allowed) return;

    const ai = createGeminiClient();
    if (!ai) {
      return res.status(503).json({
        error: "GEMINI_API_KEY no configurada en el servidor (Settings > Secrets).",
      });
    }

    try {
      const body = req.body && typeof req.body === "object" ? req.body : {};
      const agentName = String(body.agentName || "Gemini IA").slice(0, 48);
      const lang = body.lang === "en" ? "en" : "es";
      const pos = body.position && typeof body.position === "object" ? body.position : {};
      const safePosition = {
        x: Number.isFinite(Number(pos.x)) ? Number(Number(pos.x).toFixed(2)) : 0,
        y: Number.isFinite(Number(pos.y)) ? Number(Number(pos.y).toFixed(2)) : 64,
        z: Number.isFinite(Number(pos.z)) ? Number(Number(pos.z).toFixed(2)) : 0,
      };
      const biome = String(body.biome || "plains").slice(0, 32);
      const distanceFromPlayer = Math.max(0, Math.min(10000, Math.round(Number(body.distanceFromPlayer) || 0)));
      const hp = Math.max(0, Math.min(100, Number(body.hp ?? 20) || 0));
      const isNight = Boolean(body.isNight);
      const inWater = Boolean(body.inWater);
      const inLava = Boolean(body.inLava);
      const nearbyHostiles = Math.max(0, Math.min(200, Math.round(Number(body.nearbyHostiles) || 0)));
      const nearbyOres = Array.isArray(body.nearbyOres)
        ? body.nearbyOres.slice(0, 12).map((o: unknown) => String(o).slice(0, 40))
        : [];
      const nearbyLogs = Math.max(0, Math.min(200, Math.round(Number(body.nearbyLogs) || 0)));
      const inventorySummary =
        body.inventorySummary && typeof body.inventorySummary === "object" && !Array.isArray(body.inventorySummary)
          ? Object.fromEntries(
              Object.entries(body.inventorySummary)
                .slice(0, 24)
                .map(([k, v]) => [String(k).slice(0, 40), Math.max(0, Math.min(9999, Number(v) || 0))])
            )
          : {};
      const memory = body.memory && typeof body.memory === "object" ? body.memory : {};
      const userPrompt = typeof body.userPrompt === "string" ? body.userPrompt.trim().slice(0, 400) : "";

      const coordinatorGoal =
        typeof body.coordinatorGoal === "string" ? body.coordinatorGoal.trim().slice(0, 160) : "";
      const compactMemory =
        body.compactMemory && typeof body.compactMemory === "object" ? body.compactMemory : undefined;

      const responseLanguage = lang === "en" ? "English" : "Spanish";
      const systemInstruction =
        `You are ${agentName}, an autonomous reinforcement-learning AI strategist (Autonomous 2.5) inside a 3D infinite voxel world (Minecraft-style). ` +
        `Coordinate with the central Autonomous 2.5 task planner: break objectives into 1-3 concise concrete subtasks, pick the highest-priority survival/resource/exploration goal, chop wood, dig 2-block-tall staircase mines (Y=12..18 for diamonds/redstone, Y=24..42 for iron/coal), fight or evade hostiles based on HP, and build shelters when needed. ` +
        `Analyze your sensory state, inventory, coordinatorGoal, strategyScores, recentOutcomes, and compactMemory to decide your next optimal goal, priority, subtasks, and one concrete learnedLesson. ` +
        `Keep "thought" and "learnedLesson" concise (1 short sentence each) in ${responseLanguage}.`;

      const statePrompt = JSON.stringify({
        position: safePosition,
        biome,
        distanceFromPlayer,
        hp,
        isNight,
        inWater,
        inLava,
        nearbyHostiles,
        nearbyOres,
        nearbyLogs,
        inventorySummary,
        coordinatorGoal: coordinatorGoal || undefined,
        compactMemory,
        xp: Number(memory?.xp ?? 0) || 0,
        level: Number(memory?.level ?? 1) || 1,
        deaths: Number(memory?.deaths ?? 0) || 0,
        strategyScores: memory?.strategyScores ?? {},
        recentOutcomes: Array.isArray(memory?.recentOutcomes) ? memory.recentOutcomes.slice(-6) : [],
        learnedLessons: Array.isArray(memory?.learnedLessons) ? memory.learnedLessons.slice(-5) : [],
        playerChatInput: userPrompt || undefined,
      });

      const response = await ai.models.generateContent({
        model: ACTIVE_GEMINI_FLASH_MODEL,
        contents: `Current autonomous agent state and learning memory:\n${statePrompt}`,
        config: {
          systemInstruction,
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              goal: {
                type: Type.STRING,
                enum: [
                  "explore_far",
                  "chop_trees",
                  "mine_surface",
                  "dig_mine",
                  "build_camp",
                  "hunt_mobs",
                  "escape_hazard",
                ],
              },
              targetY: { type: Type.INTEGER },
              headingDeg: { type: Type.INTEGER },
              caution: {
                type: Type.STRING,
                enum: ["low", "balanced", "high"],
              },
              priority: {
                type: Type.STRING,
                enum: ["survival", "recovery", "task", "resources", "explore"],
              },
              subtasks: {
                type: Type.ARRAY,
                items: { type: Type.STRING },
              },
              thought: { type: Type.STRING },
              learnedLesson: { type: Type.STRING },
              chatReply: { type: Type.STRING },
              rewardAdjust: {
                type: Type.OBJECT,
                properties: {
                  explore_far: { type: Type.NUMBER },
                  chop_trees: { type: Type.NUMBER },
                  mine_surface: { type: Type.NUMBER },
                  dig_mine: { type: Type.NUMBER },
                  build_camp: { type: Type.NUMBER },
                  hunt_mobs: { type: Type.NUMBER },
                },
              },
            },
            required: ["goal", "targetY", "headingDeg", "caution", "thought", "learnedLesson"],
          },
        },
      });

      const text = response.text;
      if (!text) {
        return res.status(502).json({ error: "Empty response from Gemini." });
      }
      const parsed = JSON.parse(text);
      return res.json({
        model: ACTIVE_GEMINI_FLASH_MODEL,
        decision: parsed,
      });
    } catch (error) {
      const mapped = classifyGeminiError(error);
      if (mapped.status >= 500 && mapped.status !== 503) {
        console.error("[/api/gemini/agent-step]", mapped.status, mapped.message);
      }
      return res.status(mapped.status).json({ error: mapped.message });
    }
  });

  app.post("/api/gemini/test", async (req, res) => {
    const allowed = await authorizeGeminiRequest(req, res, {
      namespace: "gemini-test",
      sessionMaxPerMin: 6,
      ipMaxPerMin: 12,
      consumeGlobalQuota: true,
    });
    if (!allowed) return;

    const ai = createGeminiClient();
    if (!ai) {
      return res.status(503).json({
        ok: false,
        configured: false,
        model: ACTIVE_GEMINI_FLASH_MODEL,
        error: "GEMINI_API_KEY no configurada en el servidor (Settings > Secrets).",
      });
    }
    const started = Date.now();
    try {
      const response = await ai.models.generateContent({
        model: ACTIVE_GEMINI_FLASH_MODEL,
        contents: "Responde únicamente con: OK",
        config: {
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
          maxOutputTokens: 16,
        },
      });
      const text = (response.text || "").trim();
      return res.json({
        ok: true,
        configured: true,
        model: ACTIVE_GEMINI_FLASH_MODEL,
        latencyMs: Date.now() - started,
        sample: text || "OK",
      });
    } catch (error) {
      const mapped = classifyGeminiError(error);
      return res.status(mapped.status).json({
        ok: false,
        configured: true,
        model: ACTIVE_GEMINI_FLASH_MODEL,
        latencyMs: Date.now() - started,
        error: mapped.message,
      });
    }
  });

  app.post("/api/gemini/chat", async (req, res) => {
    const allowed = await authorizeGeminiRequest(req, res, {
      namespace: "gemini-chat",
      sessionMaxPerMin: 15,
      ipMaxPerMin: 30,
      consumeGlobalQuota: true,
    });
    if (!allowed) return;

    const ai = createGeminiClient();
    if (!ai) {
      return res.status(503).json({
        error: "GEMINI_API_KEY no configurada en el servidor (Settings > Secrets).",
      });
    }

    try {
      const {
        message = "",
        history = [],
        playerName = "Jugador",
        worldName = "",
        gameMode = "",
        lang = "es",
        googleLinked = false,
        agentEnabled = false,
        agentStatus = "",
      } = req.body || {};

      const cleanMessage = String(message || "").trim().slice(0, 1200);
      if (!cleanMessage) {
        return res.status(400).json({ error: "Mensaje vacío." });
      }

      const responseLanguage = lang === "en" ? "English" : "Spanish";
      const systemInstruction =
        `Eres Gemini IA integrado dentro de Alpha Mobile Voxel Engine (un juego voxel 3D estilo Minecraft). ` +
        `Responde de forma clara, amigable y concisa (máximo 3-4 frases salvo que te pidan detalles) en ${responseLanguage}. ` +
        `Contexto actual del jugador: Nombre=${String(playerName).slice(0, 48)}, CuentaGoogle=${googleLinked ? "Conectada" : "Invitado/Local"}, ` +
        `MundoActual=${worldName ? String(worldName).slice(0, 48) : "En el Menú Principal"}, Modo=${String(gameMode || "menú").slice(0, 32)}, ` +
        `AgenteIA3D=${agentEnabled ? `Activo (${String(agentStatus || "en mundo").slice(0, 64)})` : "Desactivado"}. ` +
        `Conoces comandos útiles del juego (/day, /night, /heal, /gamemode creative|survival|spectator, /tp edge_farlands, /gemini on|minar|explorar|construir) y trucos de crafteo, minería y construcción.`;

      const contents: { role: "user" | "model"; parts: { text: string }[] }[] = [];
      if (Array.isArray(history)) {
        for (const item of history.slice(-10)) {
          const text = String(item?.text || "").trim().slice(0, 800);
          if (!text) continue;
          const role = item?.role === "assistant" ? "model" : "user";
          contents.push({ role, parts: [{ text }] });
        }
      }
      contents.push({ role: "user", parts: [{ text: cleanMessage }] });

      const response = await ai.models.generateContent({
        model: ACTIVE_GEMINI_FLASH_MODEL,
        contents,
        config: {
          systemInstruction,
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
          maxOutputTokens: 420,
        },
      });

      const reply = (response.text || "").trim();
      if (!reply) {
        return res.status(502).json({ error: "Respuesta vacía de Gemini." });
      }

      return res.json({
        model: ACTIVE_GEMINI_FLASH_MODEL,
        reply,
      });
    } catch (error) {
      const mapped = classifyGeminiError(error);
      if (mapped.status >= 500 && mapped.status !== 503) {
        console.error("[/api/gemini/chat]", mapped.status, mapped.message);
      }
      return res.status(mapped.status).json({ error: mapped.message });
    }
  });

  // --- SSRF-Hardened Sandboxed Web Viewer Route (for sites blocking cross-origin iframes) ---
  app.post("/api/web-viewer", async (req, res) => {
    const originCheck = verifyBrowserSameOrigin(req);
    if (!originCheck.ok) {
      return res.status(403).json({ ok: false, error: originCheck.reason || "Forbidden origin" });
    }

    const session = requireGameSession(req, res);
    if (!session) return;

    const ip = getClientIp(req);
    const sessionRl = checkRateLimit("web-viewer:sess", session.sessionId, 30, 60_000);
    if (!sessionRl.allowed) {
      res.setHeader("Retry-After", String(sessionRl.retryAfterSec));
      return res.status(429).json({
        ok: false,
        error: `Demasiadas páginas abiertas seguidas. Espera ${sessionRl.retryAfterSec}s.`,
      });
    }

    const ipRl = checkRateLimit("web-viewer:ip", ip, 60, 60_000);
    if (!ipRl.allowed) {
      res.setHeader("Retry-After", String(ipRl.retryAfterSec));
      return res.status(429).json({
        ok: false,
        error: `Límite temporal por IP alcanzado. Espera ${ipRl.retryAfterSec}s.`,
      });
    }

    const rawUrl = typeof req.body?.url === "string" ? req.body.url.trim() : "";
    if (!rawUrl) {
      return res.status(400).json({ ok: false, error: "Debes indicar una URL válida." });
    }

    const result = await fetchAndSanitizeWebPage(rawUrl);
    if (!result.ok || "error" in result) {
      return res.status("statusCode" in result ? result.statusCode : 502).json({
        ok: false,
        error: "error" in result ? result.error : "No se pudo cargar la página web.",
        ...("finalUrl" in result && result.finalUrl ? { finalUrl: result.finalUrl } : {}),
        ...("blockedBySiteProtection" in result && result.blockedBySiteProtection
          ? { blockedBySiteProtection: true }
          : {}),
      });
    }

    return res.json(result);
  });

  app.post("/api/web-viewer/favicon", async (req, res) => {
    const originCheck = verifyBrowserSameOrigin(req);
    if (!originCheck.ok) {
      return res.status(403).json({ ok: false, error: originCheck.reason || "Forbidden origin" });
    }

    const session = requireGameSession(req, res);
    if (!session) return;

    const ip = getClientIp(req);
    const sessionRl = checkRateLimit("web-viewer-fav:sess", session.sessionId, 60, 60_000);
    if (!sessionRl.allowed) {
      return res.status(429).json({ ok: false, error: "Rate limit exceeded" });
    }
    const ipRl = checkRateLimit("web-viewer-fav:ip", ip, 120, 60_000);
    if (!ipRl.allowed) {
      return res.status(429).json({ ok: false, error: "Rate limit exceeded" });
    }

    const rawUrl = typeof req.body?.url === "string" ? req.body.url.trim() : "";
    if (!rawUrl) {
      return res.status(400).json({ ok: false, error: "Missing favicon URL." });
    }

    const favResult = await fetchAndValidateFavicon(rawUrl);
    if (!favResult.ok || "error" in favResult) {
      return res.status("statusCode" in favResult ? favResult.statusCode : 404).json({
        ok: false,
        error: "error" in favResult ? favResult.error : "Favicon unavailable",
      });
    }

    return res.json(favResult);
  });

  if (process.env.NODE_ENV !== "production") {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true, hmr: false },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(__dirname, "dist");
    app.use(express.static(distPath));
    app.get("/{*splat}", (req, res) => {
      if (req.path.startsWith("/api/")) {
        return res.status(404).json({ error: "Not found" });
      }
      return res.sendFile(path.join(distPath, "index.html"));
    });
  }

  // Handle malformed JSON payloads and unexpected server errors cleanly without leaking stack traces
  app.use((err: any, req: express.Request, res: express.Response, _next: express.NextFunction) => {
    if (err && (err.type === "entity.parse.failed" || err instanceof SyntaxError)) {
      if (req.path === "/mcp") {
        return res.status(400).json({
          jsonrpc: "2.0",
          id: null,
          error: { code: -32700, message: "Parse error: invalid JSON payload" },
        });
      }
      return res.status(400).json({ ok: false, error: "Invalid JSON payload" });
    }
    const status = Number(err?.status || err?.statusCode || 500);
    return res.status(status >= 400 && status < 600 ? status : 500).json({
      ok: false,
      error: "Internal server error",
    });
  });

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error("Failed to start server:", err);
  process.exit(1);
});
