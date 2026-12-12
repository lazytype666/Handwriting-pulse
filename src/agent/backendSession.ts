import * as FileSystem from 'expo-file-system/legacy';
import { getEffectiveAgentBackendUrl } from '../config/apiConfig';

const AUTH_STORE_FILE = 'inkpulse-device-auth.json';
const SESSION_TIMEOUT_MS = 6000;

export interface DeviceAuthRecord {
  deviceUuid: string;
  userId: string;
  accessToken: string;
  refreshToken: string;
  expiresAt: number;
  boundAccount?: string;
  backendBaseUrl?: string;
}

function generateDeviceUuid(): string {
  const rand = () => Math.floor(Math.random() * 0xffffffff).toString(16).padStart(8, '0');
  return `dev-${rand()}-${Date.now().toString(16)}-${rand().slice(0, 4)}`;
}

function getAuthStoreUri(): string | null {
  const dir = FileSystem.documentDirectory;
  return dir ? dir + AUTH_STORE_FILE : null;
}

/** 读取已配置的独立智能体/托管网关后端基地址（优先客户端「模型设置」，其次环境变量，留空表示直连或离线） */
export function getAgentBackendUrl(): string | null {
  return getEffectiveAgentBackendUrl();
}

/** 当前是否已启用后端托管网关（隐藏商业 API Key + 启用云端共享图谱缓存） */
export function isHostedGatewayEnabled(): boolean {
  return getAgentBackendUrl() !== null;
}

/**
 * 端侧匿名设备会话管理器（对接 BR-01：POST /v1/auth/device-session / refresh / bind）。
 *
 * - 本地首次启动生成稳定 device_uuid 并持久化；
 * - 配置 EXPO_PUBLIC_AGENT_BACKEND_URL 时自动静默换取短期 JWT；
 * - 后端不可达或断网时优雅降级返回 null，绝不阻塞端侧离线演算。
 */
class DeviceSessionManager {
  private cached: DeviceAuthRecord | null = null;
  private inflight: Promise<DeviceAuthRecord | null> | null = null;

  private async loadStoredRecord(): Promise<DeviceAuthRecord | null> {
    if (this.cached) return this.cached;
    const uri = getAuthStoreUri();
    if (!uri) return null;
    try {
      const info = await FileSystem.getInfoAsync(uri);
      if (!info.exists) return null;
      const raw = await FileSystem.readAsStringAsync(uri);
      const parsed = JSON.parse(raw) as Partial<DeviceAuthRecord>;
      if (parsed && typeof parsed.deviceUuid === 'string' && parsed.deviceUuid) {
        this.cached = {
          deviceUuid: parsed.deviceUuid,
          userId: typeof parsed.userId === 'string' ? parsed.userId : '',
          accessToken: typeof parsed.accessToken === 'string' ? parsed.accessToken : '',
          refreshToken: typeof parsed.refreshToken === 'string' ? parsed.refreshToken : '',
          expiresAt: typeof parsed.expiresAt === 'number' ? parsed.expiresAt : 0,
          ...(typeof parsed.boundAccount === 'string' ? { boundAccount: parsed.boundAccount } : {}),
        };
        return this.cached;
      }
    } catch {
      // 忽略损坏缓存，自动重建
    }
    return null;
  }

  private async persistRecord(record: DeviceAuthRecord): Promise<void> {
    this.cached = record;
    const uri = getAuthStoreUri();
    if (!uri) return;
    const pending = uri + '.part';
    try {
      await FileSystem.writeAsStringAsync(pending, JSON.stringify(record));
      await FileSystem.moveAsync({ from: pending, to: uri });
    } catch {
      await FileSystem.deleteAsync(pending, { idempotent: true }).catch(() => {});
    }
  }

  public async getOrCreateDeviceUuid(): Promise<string> {
    const stored = await this.loadStoredRecord();
    if (stored?.deviceUuid) return stored.deviceUuid;
    const fresh: DeviceAuthRecord = {
      deviceUuid: generateDeviceUuid(),
      userId: '',
      accessToken: '',
      refreshToken: '',
      expiresAt: 0,
    };
    await this.persistRecord(fresh);
    return fresh.deviceUuid;
  }

  public getCachedUserId(): string | null {
    return this.cached?.userId || null;
  }

  public async ensureSession(forceRefresh = false): Promise<DeviceAuthRecord | null> {
    const base = getAgentBackendUrl();
    if (!base) return null;

    const existing = await this.loadStoredRecord();
    const now = Date.now();
    const sameBackend = !existing?.backendBaseUrl || existing.backendBaseUrl === base;
    if (
      !forceRefresh &&
      existing &&
      sameBackend &&
      existing.accessToken &&
      existing.userId &&
      existing.expiresAt > now + 30_000
    ) {
      return existing;
    }

    if (this.inflight) return this.inflight;

    this.inflight = (async () => {
      const deviceUuid = existing?.deviceUuid || (await this.getOrCreateDeviceUuid());
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), SESSION_TIMEOUT_MS);
      try {
        // 优先尝试用 refreshToken 续期（仅在同一后端地址下有效）
        if (existing?.refreshToken && sameBackend && !forceRefresh) {
          const refreshResp = await fetch(`${base}/v1/auth/refresh`, {
            method: 'POST',
            signal: controller.signal,
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ refreshToken: existing.refreshToken }),
          });
          if (refreshResp.ok) {
            const data = (await refreshResp.json()) as {
              userId?: string;
              accessToken?: string;
              refreshToken?: string;
              expiresInSec?: number;
            };
            if (data.accessToken && data.userId) {
              const updated: DeviceAuthRecord = {
                deviceUuid,
                userId: data.userId,
                accessToken: data.accessToken,
                refreshToken: data.refreshToken || existing.refreshToken,
                expiresAt: Date.now() + Math.max(120, data.expiresInSec ?? 3600) * 1000,
                backendBaseUrl: base,
                ...(existing.boundAccount ? { boundAccount: existing.boundAccount } : {}),
              };
              await this.persistRecord(updated);
              return updated;
            }
          }
        }

        // 匿名设备登录 / 初始化 user_id
        const resp = await fetch(`${base}/v1/auth/device-session`, {
          method: 'POST',
          signal: controller.signal,
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ deviceUuid }),
        });
        if (!resp.ok) return null;
        const data = (await resp.json()) as {
          userId?: string;
          accessToken?: string;
          refreshToken?: string;
          expiresInSec?: number;
        };
        if (!data.accessToken || !data.userId) return null;
        const next: DeviceAuthRecord = {
          deviceUuid,
          userId: data.userId,
          accessToken: data.accessToken,
          refreshToken: data.refreshToken ?? '',
          expiresAt: Date.now() + Math.max(120, data.expiresInSec ?? 3600) * 1000,
          backendBaseUrl: base,
          ...(existing?.boundAccount ? { boundAccount: existing.boundAccount } : {}),
        };
        await this.persistRecord(next);
        return next;
      } catch {
        return null;
      } finally {
        clearTimeout(timer);
        this.inflight = null;
      }
    })();

    return this.inflight;
  }

  public async getAuthHeaders(): Promise<Record<string, string>> {
    const headers: Record<string, string> = { 'Content-Type': 'application/json' };
    const session = await this.ensureSession();
    if (session?.accessToken) {
      headers.Authorization = `Bearer ${session.accessToken}`;
    }
    return headers;
  }

  public async bindAccount(accountIdentifier: string): Promise<{
    ok: boolean;
    userId?: string;
    mergedSessions?: number;
    message?: string;
  }> {
    const base = getAgentBackendUrl();
    if (!base) return { ok: false, message: '未配置托管后端地址' };
    const session = await this.ensureSession();
    if (!session?.accessToken) return { ok: false, message: '设备会话初始化失败，请检查网络' };

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), SESSION_TIMEOUT_MS);
    try {
      const resp = await fetch(`${base}/v1/auth/bind`, {
        method: 'POST',
        signal: controller.signal,
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${session.accessToken}`,
        },
        body: JSON.stringify({
          deviceUuid: session.deviceUuid,
          accountIdentifier: accountIdentifier.trim(),
        }),
      });
      if (!resp.ok) {
        return { ok: false, message: `账号绑定失败（HTTP ${resp.status}）` };
      }
      const data = (await resp.json()) as {
        userId?: string;
        accessToken?: string;
        refreshToken?: string;
        expiresInSec?: number;
        mergedSessions?: number;
      };
      if (data.userId && data.accessToken) {
        await this.persistRecord({
          deviceUuid: session.deviceUuid,
          userId: data.userId,
          accessToken: data.accessToken,
          refreshToken: data.refreshToken || session.refreshToken,
          expiresAt: Date.now() + Math.max(120, data.expiresInSec ?? 3600) * 1000,
          boundAccount: accountIdentifier.trim(),
        });
      }
      return {
        ok: true,
        userId: data.userId ?? session.userId,
        mergedSessions: data.mergedSessions ?? 0,
      };
    } catch {
      return { ok: false, message: '网络异常，请稍后重试' };
    } finally {
      clearTimeout(timer);
    }
  }
}

export const deviceSessionManager = new DeviceSessionManager();
