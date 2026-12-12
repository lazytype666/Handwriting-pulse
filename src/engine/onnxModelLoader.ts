import Constants, { AppOwnership } from 'expo-constants';
import * as FileSystem from 'expo-file-system/legacy';
import { getAgentBackendUrl } from '../agent/backendSession';
import {
  OnnxEdgeSyntaxAdapter,
  registerOnnxNativeRuntime,
  type OrtRuntimeLike,
} from './onnxSyntaxAdapter';

export interface OnnxModelArtifactSpec {
  filename: string;
  url: string;
  expectedSha256?: string;
}

export interface OnnxBootstrapResult {
  status: 'onnx_active' | 'expo_go_fallback' | 'runtime_unavailable' | 'download_or_verify_failed';
  adapter?: OnnxEdgeSyntaxAdapter;
  hasCoverageDecoder: boolean;
  detail: string;
}

const IS_EXPO_GO =
  Constants.appOwnership === AppOwnership.Expo || Boolean(Constants.expoGoConfig);

const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

/** 纯 TypeScript SHA-256 实现（零原生 Crypto 依赖，兼容 Expo Go / Hermes / Node） */
export function sha256Hex(bytes: Uint8Array): string {
  const bitLen = bytes.length * 8;
  const paddedLen = Math.ceil((bytes.length + 9) / 64) * 64;
  const padded = new Uint8Array(paddedLen);
  padded.set(bytes, 0);
  padded[bytes.length] = 0x80;
  const view = new DataView(padded.buffer);
  view.setUint32(paddedLen - 8, Math.floor(bitLen / 0x100000000), false);
  view.setUint32(paddedLen - 4, bitLen >>> 0, false);

  let h0 = 0x6a09e667;
  let h1 = 0xbb67ae85;
  let h2 = 0x3c6ef372;
  let h3 = 0xa54ff53a;
  let h4 = 0x510e527f;
  let h5 = 0x9b05688c;
  let h6 = 0x1f83d9ab;
  let h7 = 0x5be0cd19;

  const w = new Uint32Array(64);
  for (let off = 0; off < paddedLen; off += 64) {
    for (let i = 0; i < 16; i++) {
      w[i] = view.getUint32(off + i * 4, false);
    }
    for (let i = 16; i < 64; i++) {
      const s0 =
        ((w[i - 15] >>> 7) | (w[i - 15] << 25)) ^
        ((w[i - 15] >>> 18) | (w[i - 15] << 14)) ^
        (w[i - 15] >>> 3);
      const s1 =
        ((w[i - 2] >>> 17) | (w[i - 2] << 15)) ^
        ((w[i - 2] >>> 19) | (w[i - 2] << 13)) ^
        (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }
    let a = h0, b = h1, c = h2, d = h3, e = h4, f = h5, g = h6, h = h7;
    for (let i = 0; i < 64; i++) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const ch = (e & f) ^ (~e & g);
      const temp1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (S0 + maj) >>> 0;
      h = g;
      g = f;
      f = e;
      e = (d + temp1) >>> 0;
      d = c;
      c = b;
      b = a;
      a = (temp1 + temp2) >>> 0;
    }
    h0 = (h0 + a) >>> 0;
    h1 = (h1 + b) >>> 0;
    h2 = (h2 + c) >>> 0;
    h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0;
    h5 = (h5 + f) >>> 0;
    h6 = (h6 + g) >>> 0;
    h7 = (h7 + h) >>> 0;
  }

  return [h0, h1, h2, h3, h4, h5, h6, h7]
    .map((v) => v.toString(16).padStart(8, '0'))
    .join('');
}

const B64_ALPHA = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
const B64_LUT = new Int16Array(256).fill(-1);
for (let i = 0; i < B64_ALPHA.length; i++) {
  B64_LUT[B64_ALPHA.charCodeAt(i)] = i;
}

function base64ToUint8Array(b64: string): Uint8Array {
  const clean = b64.replace(/=+$/, '');
  const len = (clean.length * 3) >> 2;
  const out = new Uint8Array(len);
  let p = 0;
  for (let i = 0; i < clean.length; i += 4) {
    const c0 = B64_LUT[clean.charCodeAt(i)];
    const c1 = B64_LUT[clean.charCodeAt(i + 1)];
    const c2 = i + 2 < clean.length ? B64_LUT[clean.charCodeAt(i + 2)] : 0;
    const c3 = i + 3 < clean.length ? B64_LUT[clean.charCodeAt(i + 3)] : 0;
    const trip = (c0 << 18) | (c1 << 12) | (c2 << 6) | c3;
    if (p < len) out[p++] = (trip >> 16) & 0xff;
    if (p < len) out[p++] = (trip >> 8) & 0xff;
    if (p < len) out[p++] = trip & 0xff;
  }
  return out;
}

async function ensureVerifiedModelFile(spec: OnnxModelArtifactSpec): Promise<string | null> {
  const baseDir = FileSystem.documentDirectory;
  if (!baseDir) return null;
  const modelDir = baseDir + 'onnx_models/';
  const targetUri = modelDir + spec.filename;

  try {
    const dirInfo = await FileSystem.getInfoAsync(modelDir);
    if (!dirInfo.exists) {
      await FileSystem.makeDirectoryAsync(modelDir, { intermediates: true });
    }
    const existing = await FileSystem.getInfoAsync(targetUri);
    if (!existing.exists) {
      const pendingUri = targetUri + '.part';
      const dl = await FileSystem.downloadAsync(spec.url, pendingUri);
      if (dl.status < 200 || dl.status >= 300) {
        await FileSystem.deleteAsync(pendingUri, { idempotent: true }).catch(() => {});
        return null;
      }
      await FileSystem.moveAsync({ from: pendingUri, to: targetUri });
    }

    if (spec.expectedSha256) {
      const b64 = await FileSystem.readAsStringAsync(targetUri, {
        encoding: FileSystem.EncodingType.Base64,
      });
      const digest = sha256Hex(base64ToUint8Array(b64));
      if (digest.toLowerCase() !== spec.expectedSha256.trim().toLowerCase()) {
        await FileSystem.deleteAsync(targetUri, { idempotent: true }).catch(() => {});
        return null;
      }
    }
    return targetUri;
  } catch {
    return null;
  }
}

/**
 * FR-04：Dev Client / Release APK ONNX 原生加速与模型热下发引导器。
 *
 * - Expo Go 沙盒直接返回 `expo_go_fallback`（零原生依赖报错）；
 * - 非 Expo Go 构建且检测到已注入的 `onnxruntime-react-native` 运行时，自动从 CDN/后端
 *   拉取并按 SHA-256 校验 `edge_math_encoder.onnx` 与 `edge_math_coverage_decoder.onnx` 后初始化。
 */
export async function bootstrapOptionalOnnxAcceleration(options?: {
  ortModule?: OrtRuntimeLike | null;
  modelBaseUrl?: string;
  encoderSha256?: string;
  coverageSha256?: string;
}): Promise<OnnxBootstrapResult> {
  if (IS_EXPO_GO) {
    return {
      status: 'expo_go_fallback',
      hasCoverageDecoder: false,
      detail: 'Expo Go 运行环境：自动使用纯 TypeScript INT8 量化内核（832.4 KB）。',
    };
  }

  const g = globalThis as { __INKPULSE_ORT__?: OrtRuntimeLike };
  const ort = options?.ortModule ?? g.__INKPULSE_ORT__ ?? null;
  if (!ort) {
    return {
      status: 'runtime_unavailable',
      hasCoverageDecoder: false,
      detail: '未检测到原生 onnxruntime-react-native 注入，保持纯 TS INT8 推理内核。',
    };
  }

  registerOnnxNativeRuntime(ort);

  const cdnBase = (
    options?.modelBaseUrl ??
    process.env.EXPO_PUBLIC_ONNX_MODEL_BASE_URL ??
    (getAgentBackendUrl() ? `${getAgentBackendUrl()}/static/onnx` : '')
  )
    ?.trim()
    .replace(/\/+$/, '');

  if (!cdnBase) {
    return {
      status: 'download_or_verify_failed',
      hasCoverageDecoder: false,
      detail: '未配置 ONNX 模型托管基地址，保持纯 TS INT8 推理内核。',
    };
  }

  const encoderPath = await ensureVerifiedModelFile({
    filename: 'edge_math_encoder.onnx',
    url: `${cdnBase}/edge_math_encoder.onnx`,
    expectedSha256: options?.encoderSha256 ?? process.env.EXPO_PUBLIC_ONNX_ENCODER_SHA256,
  });
  if (!encoderPath) {
    return {
      status: 'download_or_verify_failed',
      hasCoverageDecoder: false,
      detail: 'ONNX 编码器下载或 SHA-256 校验未通过，自动回退纯 TS 核。',
    };
  }

  const coveragePath = await ensureVerifiedModelFile({
    filename: 'edge_math_coverage_decoder.onnx',
    url: `${cdnBase}/edge_math_coverage_decoder.onnx`,
    expectedSha256: options?.coverageSha256 ?? process.env.EXPO_PUBLIC_ONNX_COVERAGE_SHA256,
  });

  const adapter = new OnnxEdgeSyntaxAdapter({
    encoderModelPath: encoderPath,
    coverageDecoderPath: coveragePath ?? undefined,
    ortModule: ort,
  });
  const ok = await adapter.initialize();
  if (!ok) {
    return {
      status: 'download_or_verify_failed',
      hasCoverageDecoder: false,
      detail: 'ONNX InferenceSession 创建失败，自动回退纯 TS 核。',
    };
  }

  return {
    status: 'onnx_active',
    adapter,
    hasCoverageDecoder: adapter.hasCoverageDecoder(),
    detail: adapter.hasCoverageDecoder()
      ? '已启用原生 ONNX 编码器 + CoMER Coverage 自回归解码加速。'
      : '已启用原生 ONNX 编码器加速。',
  };
}
