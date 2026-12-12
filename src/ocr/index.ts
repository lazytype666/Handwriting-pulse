import Constants, { AppOwnership, ExecutionEnvironment } from 'expo-constants';
import { ImageManipulator, SaveFormat } from 'expo-image-manipulator';
import * as ImagePicker from 'expo-image-picker';
import { isHostedGatewayEnabled } from '../agent/backendSession';
import { getEffectiveVlmConfig } from '../config/apiConfig';

export type OcrSource = 'camera' | 'library';

export interface OcrCaptureResult {
  uri: string;
  mlkitText?: string;
  mode: 'mlkit_only' | 'vlm_only';
}

// 仅在真正运行于 Expo Go 沙盒（storeClient）时为 true；独立 APK / Dev Client 下恒为 false，保证离线 ML Kit 可用。
export const IS_EXPO_GO =
  Constants.executionEnvironment === ExecutionEnvironment.StoreClient ||
  Constants.appOwnership === AppOwnership.Expo;

// 保留较高分辨率（1920px / 0.90 压缩）以清晰辨认高数/线代中的微小上下标、积分限与矩阵元素
const MAX_EDGE = 1920;
const PAGE = '请点击顶栏「设置」填入支持识图的多模态 API Key 并测试连通，或使用独立 APK 运行离线 OCR。';

interface Picked {
  uri: string;
  width: number;
  height: number;
}

/** 是否已配置托管网关或可用（已实测支持或待实测）的多模态识图模型 */
export function hasConfiguredVlmEndpoint(): boolean {
  if (isHostedGatewayEnabled()) return true;
  return getEffectiveVlmConfig() !== null;
}

function permissionError(permission: ImagePicker.PermissionResponse, what: string): Error {
  return new Error(
    permission.canAskAgain
      ? `需要${what}权限才能识别题目，请在系统弹窗中允许。`
      : `${what}权限已关闭。请在系统设置中允许笔迹脉搏使用${what}后重试。`,
  );
}

async function pick(source: OcrSource): Promise<Picked | null> {
  if (source === 'camera') {
    const permission = await ImagePicker.requestCameraPermissionsAsync();
    if (!permission.granted) throw permissionError(permission, '相机');
    const result = await ImagePicker.launchCameraAsync({
      mediaTypes: ['images'],
      quality: 0.92,
      exif: false,
      allowsEditing: true,
    });
    if (result.canceled) return null;
    const asset = result.assets[0];
    return asset ? { uri: asset.uri, width: asset.width, height: asset.height } : null;
  }
  const permission = await ImagePicker.requestMediaLibraryPermissionsAsync();
  if (!permission.granted) throw permissionError(permission, '照片');
  const result = await ImagePicker.launchImageLibraryAsync({
    mediaTypes: ['images'],
    quality: 0.92,
    exif: false,
    allowsEditing: true,
  });
  if (result.canceled) return null;
  const asset = result.assets[0];
  return asset ? { uri: asset.uri, width: asset.width, height: asset.height } : null;
}

async function shrink({ uri, width, height }: Picked): Promise<string> {
  const longest = Math.max(width, height);
  try {
    const context = ImageManipulator.manipulate(uri);
    if (longest > MAX_EDGE) {
      const scale = MAX_EDGE / longest;
      context.resize({ width: Math.round(width * scale), height: Math.round(height * scale) });
    }
    const image = await context.renderAsync();
    const saved = await image.saveAsync({ compress: 0.9, format: SaveFormat.JPEG });
    return saved.uri;
  } catch {
    return uri;
  }
}

function clean(text: string): string {
  return text
    .replace(/\r\n?/g, '\n')
    .replace(/[ \t]+\n/g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

function isLinkingError(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error);
  return message.includes('rn-mlkit-ocr') || message.includes('seem to be linked');
}

export async function pickCroppedImageUri(source: OcrSource): Promise<string | null> {
  const picked = await pick(source);
  if (!picked) return null;
  return shrink(picked);
}

/** 使用设备端内置中英文 ML Kit 执行纯本地文本识别（独立 APK 离线可用，也可在纯文本 LLM 模式下作为前置提取） */
export async function recognizeRawTextWithMlKit(uri: string): Promise<string> {
  if (IS_EXPO_GO) {
    throw new Error('Expo Go 不包含设备端离线 OCR 模块。' + PAGE);
  }
  try {
    const { recognizeText } = await import('rn-mlkit-ocr');
    const recognized = await recognizeText(uri, 'chinese');
    return clean(recognized.text);
  } catch (error) {
    if (isLinkingError(error)) {
      throw new Error('当前安装包未链接离线文字识别模块。' + PAGE);
    }
    throw error;
  }
}

/**
 * 统一视觉采题入口：
 * - 若托管网关或已支持/待探测的 VLM 就绪 -> `vlm_only` 直传高清晰裁剪图；
 * - 若实测当前模型为纯文本 LLM（不支持传图）且处于独立 APK -> 自动走本机 ML Kit 离线识别 + 大模型 LaTeX 精修！
 */
export async function captureProblemForIngest(
  source: OcrSource,
  existingCroppedUri?: string,
): Promise<OcrCaptureResult | null> {
  const vlmEnabled = hasConfiguredVlmEndpoint();
  if (IS_EXPO_GO && !vlmEnabled) {
    throw new Error('Expo Go 不包含设备端离线 OCR 模块。' + PAGE);
  }

  const uri = existingCroppedUri ?? (await pickCroppedImageUri(source));
  if (!uri) return null;

  if (vlmEnabled) {
    return { uri, mode: 'vlm_only' };
  }

  const mlkitText = await recognizeRawTextWithMlKit(uri);
  return { uri, mlkitText, mode: 'mlkit_only' };
}

export async function recognizeQuestion(source: OcrSource): Promise<string | null> {
  if (IS_EXPO_GO) throw new Error('Expo Go 不包含设备端识别模块。' + PAGE);
  const uri = await pickCroppedImageUri(source);
  if (!uri) return null;
  return recognizeRawTextWithMlKit(uri);
}
