import crypto from "crypto";

interface FirebaseServiceAccount {
  project_id: string;
  client_email: string;
  private_key: string;
}

let cachedAccessToken = "";
let cachedAccessTokenExpiresAt = 0;

function base64Url(value: string | Buffer): string {
  return Buffer.from(value).toString("base64url");
}

function getServiceAccount(): FirebaseServiceAccount | null {
  const raw = process.env.FIREBASE_SERVICE_ACCOUNT_JSON?.trim();
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw) as Partial<FirebaseServiceAccount>;
    if (
      typeof parsed.project_id !== "string" ||
      typeof parsed.client_email !== "string" ||
      typeof parsed.private_key !== "string" ||
      !parsed.project_id.trim() ||
      !parsed.client_email.trim() ||
      !parsed.private_key.includes("PRIVATE KEY")
    ) return null;
    return parsed as FirebaseServiceAccount;
  } catch {
    return null;
  }
}

async function getFirestoreAccessToken(account: FirebaseServiceAccount): Promise<string | null> {
  if (cachedAccessToken && Date.now() < cachedAccessTokenExpiresAt - 60_000) {
    return cachedAccessToken;
  }

  const now = Math.floor(Date.now() / 1000);
  const header = base64Url(JSON.stringify({ alg: "RS256", typ: "JWT" }));
  const claims = base64Url(JSON.stringify({
    iss: account.client_email,
    scope: "https://www.googleapis.com/auth/datastore",
    aud: "https://oauth2.googleapis.com/token",
    iat: now,
    exp: now + 3600,
  }));
  const unsigned = `${header}.${claims}`;
  const signer = crypto.createSign("RSA-SHA256");
  signer.update(unsigned);
  signer.end();
  const assertion = `${unsigned}.${signer.sign(account.private_key).toString("base64url")}`;

  const response = await fetch("https://oauth2.googleapis.com/token", {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({
      grant_type: "urn:ietf:params:oauth:grant-type:jwt-bearer",
      assertion,
    }),
    signal: AbortSignal.timeout(10_000),
  });
  if (!response.ok) return null;
  const data = await response.json() as { access_token?: string; expires_in?: number };
  if (!data.access_token || typeof data.access_token !== "string") return null;
  cachedAccessToken = data.access_token;
  cachedAccessTokenExpiresAt = Date.now() + Math.max(60, Number(data.expires_in) || 3600) * 1000;
  return cachedAccessToken;
}

export function getConfiguredOwnerUid(): string {
  return process.env.OWNER_UID?.trim() || "";
}

export async function setManagedUserRole(
  targetUid: string,
  role: "staff" | "user"
): Promise<{ ok: true } | { ok: false; error: string }> {
  if (!/^[A-Za-z0-9:_-]{1,128}$/.test(targetUid)) {
    return { ok: false, error: "UID de destino inválido." };
  }
  if (targetUid === getConfiguredOwnerUid()) {
    return { ok: false, error: "El rol del propietario no se puede modificar." };
  }

  const account = getServiceAccount();
  if (!account) {
    return { ok: false, error: "El servidor no tiene credenciales administrativas de Firebase configuradas." };
  }

  try {
    const accessToken = await getFirestoreAccessToken(account);
    if (!accessToken) return { ok: false, error: "No se pudo autenticar el servicio administrativo de Firebase." };

    const documentPath = `projects/${account.project_id}/databases/(default)/documents/user_roles/${encodeURIComponent(targetUid)}`;
    const url = new URL(`https://firestore.googleapis.com/v1/${documentPath}`);
    url.searchParams.append("updateMask.fieldPaths", "uid");
    url.searchParams.append("updateMask.fieldPaths", "role");
    url.searchParams.append("updateMask.fieldPaths", "updatedAt");

    const response = await fetch(url, {
      method: "PATCH",
      headers: {
        Authorization: `Bearer ${accessToken}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        fields: {
          uid: { stringValue: targetUid },
          role: { stringValue: role },
          updatedAt: { integerValue: String(Date.now()) },
        },
      }),
      signal: AbortSignal.timeout(10_000),
    });
    if (!response.ok) {
      return { ok: false, error: "Firebase rechazó la actualización del rol." };
    }
    return { ok: true };
  } catch {
    return { ok: false, error: "No se pudo completar la actualización del rol." };
  }
}
