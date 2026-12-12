import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Image,
  PanResponder,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { latexToReadableMath, parseMathSegments } from '../utils/mathFormat';
import { MathRichText } from './MathFormulaText';

type SizeTier = 'sm' | 'md' | 'lg';
type ViewTab = 'photo' | 'formula';

interface Props {
  visible: boolean;
  question: string;
  imageUri: string | null;
  canvasWidth: number;
  canvasHeight: number;
  onEdit: () => void;
  onClose: () => void;
}

const SIZE_LABELS: Record<SizeTier, string> = {
  sm: '小',
  md: '中',
  lg: '大',
};

function resolveCardDimensions(
  tier: SizeTier,
  canvasWidth: number,
  canvasHeight: number,
  collapsed: boolean,
): { width: number; height: number } {
  const safeW = Math.max(260, canvasWidth);
  const safeH = Math.max(220, canvasHeight);
  if (collapsed) {
    return { width: Math.min(206, safeW - 20), height: 42 };
  }
  const tablet = safeW >= 640;
  const presets: Record<SizeTier, { w: number; h: number }> = tablet
    ? {
        sm: { w: 300, h: 196 },
        md: { w: 420, h: 272 },
        lg: { w: 560, h: 372 },
      }
    : {
        sm: { w: safeW - 24, h: 170 },
        md: { w: safeW - 20, h: 240 },
        lg: { w: safeW - 16, h: Math.min(340, safeH - 72) },
      };

  const chosen = presets[tier];
  return {
    width: Math.min(chosen.w, safeW - 16),
    height: Math.min(chosen.h, Math.max(150, safeH - 68)),
  };
}

function clamp(val: number, min: number, max: number): number {
  if (max < min) return min;
  return Math.max(min, Math.min(max, val));
}

export function FloatingProblemWindow({
  visible,
  question,
  imageUri,
  canvasWidth,
  canvasHeight,
  onEdit,
  onClose,
}: Props) {
  const hasPhoto = Boolean(imageUri);
  const hasQuestion = Boolean(question.trim());

  const [tab, setTab] = useState<ViewTab>(hasPhoto ? 'photo' : 'formula');
  const [sizeTier, setSizeTier] = useState<SizeTier>('md');
  const [collapsed, setCollapsed] = useState(false);
  const [translucent, setTranslucent] = useState(false);
  const [imageRatio, setImageRatio] = useState<number | null>(null);

  const dims = resolveCardDimensions(sizeTier, canvasWidth, canvasHeight, collapsed);
  const dimsRef = useRef(dims);
  dimsRef.current = dims;
  const boundsRef = useRef({ w: canvasWidth, h: canvasHeight });
  boundsRef.current = { w: canvasWidth, h: canvasHeight };

  // 默认停靠右上角（位于 AnnotationCapsule 下方），把整块中央/左侧区域留给书写
  const [pos, setPos] = useState(() => ({
    x: Math.max(10, canvasWidth - dims.width - 12),
    y: 54,
  }));
  const posRef = useRef(pos);
  posRef.current = pos;
  const dragOriginRef = useRef({ x: 0, y: 0 });
  const hasPositionedRef = useRef(false);

  // 有新照片时自动切到“原题照片”页签；若无照片则切到“精准公式”
  useEffect(() => {
    if (imageUri) {
      setTab('photo');
      setCollapsed(false);
      Image.getSize(
        imageUri,
        (w, h) => {
          if (w > 0 && h > 0) setImageRatio(w / h);
        },
        () => setImageRatio(null),
      );
    } else {
      setTab('formula');
      setImageRatio(null);
    }
  }, [imageUri]);

  // 尺寸变化或横竖屏切换时保持浮窗始终在画布可视范围内
  useEffect(() => {
    if (canvasWidth <= 0 || canvasHeight <= 0) return;
    setPos((prev) => {
      if (!hasPositionedRef.current) {
        hasPositionedRef.current = true;
        return {
          x: clamp(canvasWidth - dims.width - 12, 8, Math.max(8, canvasWidth - dims.width - 8)),
          y: clamp(54, 8, Math.max(8, canvasHeight - dims.height - 8)),
        };
      }
      return {
        x: clamp(prev.x, 8, Math.max(8, canvasWidth - dims.width - 8)),
        y: clamp(prev.y, 8, Math.max(8, canvasHeight - dims.height - 8)),
      };
    });
  }, [canvasWidth, canvasHeight, dims.width, dims.height]);

  const panResponder = useMemo(
    () =>
      PanResponder.create({
        onStartShouldSetPanResponder: () => true,
        onMoveShouldSetPanResponder: (_, g) => Math.abs(g.dx) > 2 || Math.abs(g.dy) > 2,
        onPanResponderGrant: () => {
          dragOriginRef.current = { x: posRef.current.x, y: posRef.current.y };
        },
        onPanResponderMove: (_, g) => {
          const maxX = Math.max(8, boundsRef.current.w - dimsRef.current.width - 8);
          const maxY = Math.max(8, boundsRef.current.h - dimsRef.current.height - 8);
          setPos({
            x: clamp(dragOriginRef.current.x + g.dx, 8, maxX),
            y: clamp(dragOriginRef.current.y + g.dy, 8, maxY),
          });
        },
      }),
    [],
  );

  if (!visible || (!hasPhoto && !hasQuestion)) return null;

  const cycleSize = () => {
    setSizeTier((prev) => (prev === 'sm' ? 'md' : prev === 'md' ? 'lg' : 'sm'));
  };

  const formulaDisplayText = parseMathSegments(question).some((s) => s.type !== 'text')
    ? question
    : latexToReadableMath(question);

  if (collapsed) {
    return (
      <View
        style={[
          styles.collapsedPill,
          {
            left: pos.x,
            top: pos.y,
            width: dims.width,
            opacity: translucent ? 0.76 : 0.96,
          },
        ]}
      >
        <View style={styles.collapsedDrag} {...panResponder.panHandlers}>
          <Text style={styles.dragDots}>⋮⋮</Text>
          <Text numberOfLines={1} style={styles.collapsedTitle}>
            {hasPhoto ? '原题照片浮窗' : '原题公式浮窗'}
          </Text>
        </View>
        <Pressable
          accessibilityRole="button"
          accessibilityLabel="展开原题浮窗"
          onPress={() => setCollapsed(false)}
          style={styles.miniBtn}
        >
          <Text style={styles.miniBtnText}>展开</Text>
        </Pressable>
        <Pressable
          accessibilityRole="button"
          accessibilityLabel="关闭原题浮窗"
          onPress={onClose}
          style={styles.miniBtn}
        >
          <Text style={styles.miniBtnText}>✕</Text>
        </Pressable>
      </View>
    );
  }

  return (
    <View
      style={[
        styles.window,
        {
          left: pos.x,
          top: pos.y,
          width: dims.width,
          height: dims.height,
          opacity: translucent ? 0.74 : 0.98,
        },
      ]}
    >
      {/* 顶部拖拽条 + 模式与控制按钮 */}
      <View style={styles.header}>
        <View style={styles.dragHandle} {...panResponder.panHandlers}>
          <Text style={styles.dragDots}>⋮⋮</Text>
          <Text numberOfLines={1} style={styles.headerTitle}>
            {tab === 'photo' && hasPhoto ? '原题照片' : '原题公式'}
          </Text>
        </View>
        <View style={styles.headerActions}>
          {hasPhoto && hasQuestion && (
            <Pressable
              accessibilityRole="button"
              onPress={() => setTab((prev) => (prev === 'photo' ? 'formula' : 'photo'))}
              style={({ pressed }) => [styles.chipBtn, pressed && styles.pressed]}
            >
              <Text style={styles.chipText}>{tab === 'photo' ? '看公式' : '看原图'}</Text>
            </Pressable>
          )}
          <Pressable
            accessibilityRole="button"
            onPress={() => setTranslucent((v) => !v)}
            style={({ pressed }) => [
              styles.chipBtn,
              translucent && styles.chipActive,
              pressed && styles.pressed,
            ]}
          >
            <Text style={[styles.chipText, translucent && styles.chipActiveText]}>
              {translucent ? '实底' : '半透'}
            </Text>
          </Pressable>
          <Pressable
            accessibilityRole="button"
            onPress={cycleSize}
            style={({ pressed }) => [styles.chipBtn, pressed && styles.pressed]}
          >
            <Text style={styles.chipText}>尺寸·{SIZE_LABELS[sizeTier]}</Text>
          </Pressable>
          <Pressable
            accessibilityRole="button"
            accessibilityLabel="折叠原题浮窗"
            onPress={() => setCollapsed(true)}
            style={({ pressed }) => [styles.iconBtn, pressed && styles.pressed]}
          >
            <Text style={styles.iconBtnText}>—</Text>
          </Pressable>
          <Pressable
            accessibilityRole="button"
            accessibilityLabel="关闭原题浮窗"
            onPress={onClose}
            style={({ pressed }) => [styles.iconBtn, pressed && styles.pressed]}
          >
            <Text style={styles.iconBtnText}>✕</Text>
          </Pressable>
        </View>
      </View>

      {/* 主体展示区：原题照片或 LaTeX 精准公式 */}
      {tab === 'photo' && imageUri ? (
        <View style={styles.photoBody}>
          <ScrollView
            style={styles.photoScroll}
            contentContainerStyle={styles.photoScrollContent}
            maximumZoomScale={3}
            minimumZoomScale={1}
          >
            <Image
              source={{ uri: imageUri }}
              style={[
                styles.photo,
                imageRatio
                  ? { width: dims.width - 18, height: Math.max(108, (dims.width - 18) / imageRatio) }
                  : { width: dims.width - 18, height: Math.max(120, dims.height - 86) },
              ]}
              resizeMode="contain"
            />
          </ScrollView>
          <View style={styles.footerBar}>
            <Text numberOfLines={1} style={styles.footerTip}>
              按住顶部标题栏可任意拖动到画布角落
            </Text>
            <Pressable accessibilityRole="button" onPress={onEdit} style={styles.footerLinkBtn}>
              <Text style={styles.footerLinkText}>换题 / 校对</Text>
            </Pressable>
          </View>
        </View>
      ) : (
        <View style={styles.formulaBody}>
          <ScrollView style={styles.formulaScroll} contentContainerStyle={styles.formulaContent}>
            <MathRichText
              text={formulaDisplayText}
              fontSize={sizeTier === 'lg' ? 16.5 : 15}
              color="#1c342b"
            />
          </ScrollView>
          <View style={styles.footerBar}>
            <Text numberOfLines={1} style={styles.footerTip}>
              按住顶部标题栏可自由拖动
            </Text>
            <Pressable accessibilityRole="button" onPress={onEdit} style={styles.footerLinkBtn}>
              <Text style={styles.footerLinkText}>编辑 / 重拍</Text>
            </Pressable>
          </View>
        </View>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  window: {
    position: 'absolute',
    backgroundColor: '#fdfcf9',
    borderRadius: 12,
    borderWidth: 1.2,
    borderColor: '#b9d1c6',
    shadowColor: '#132720',
    shadowOpacity: 0.16,
    shadowRadius: 10,
    shadowOffset: { width: 0, height: 4 },
    elevation: 6,
    overflow: 'hidden',
    zIndex: 20,
  },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    backgroundColor: '#ebf3ef',
    borderBottomWidth: StyleSheet.hairlineWidth,
    borderBottomColor: '#c9dcd2',
    paddingLeft: 8,
    paddingRight: 6,
    minHeight: 38,
    gap: 4,
  },
  dragHandle: {
    flex: 1,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
    paddingVertical: 7,
    paddingRight: 4,
  },
  dragDots: { color: '#5f7d71', fontSize: 13, fontWeight: '700' },
  headerTitle: { color: '#1e3a30', fontSize: 13, fontWeight: '700', flexShrink: 1 },
  headerActions: { flexDirection: 'row', alignItems: 'center', gap: 4 },
  chipBtn: {
    paddingHorizontal: 7,
    paddingVertical: 4,
    borderRadius: 6,
    backgroundColor: '#ffffff',
    borderWidth: 1,
    borderColor: '#c4d8ce',
  },
  chipActive: { backgroundColor: '#254a3d', borderColor: '#254a3d' },
  chipText: { fontSize: 11.5, fontWeight: '600', color: '#244538' },
  chipActiveText: { color: '#ffffff' },
  iconBtn: {
    width: 26,
    height: 26,
    borderRadius: 6,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: '#ffffff',
    borderWidth: 1,
    borderColor: '#c4d8ce',
  },
  iconBtnText: { fontSize: 12, fontWeight: '700', color: '#2a493d' },
  pressed: { opacity: 0.65 },
  photoBody: { flex: 1, backgroundColor: '#f6f8f7' },
  photoScroll: { flex: 1 },
  photoScrollContent: {
    flexGrow: 1,
    alignItems: 'center',
    justifyContent: 'center',
    padding: 8,
  },
  photo: {
    borderRadius: 6,
    backgroundColor: '#ffffff',
  },
  formulaBody: { flex: 1, backgroundColor: '#ffffff' },
  formulaScroll: { flex: 1 },
  formulaContent: { paddingHorizontal: 12, paddingVertical: 10 },
  footerBar: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderTopWidth: StyleSheet.hairlineWidth,
    borderTopColor: '#d9e5de',
    backgroundColor: '#f4f8f6',
    gap: 8,
  },
  footerTip: { flex: 1, fontSize: 11, color: '#617a70' },
  footerLinkBtn: { paddingHorizontal: 6, paddingVertical: 2 },
  footerLinkText: { fontSize: 11.5, fontWeight: '700', color: '#245242' },
  collapsedPill: {
    position: 'absolute',
    height: 42,
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: '#ebf3ef',
    borderRadius: 21,
    borderWidth: 1.2,
    borderColor: '#b3cec1',
    paddingLeft: 10,
    paddingRight: 6,
    gap: 4,
    elevation: 5,
    shadowColor: '#132720',
    shadowOpacity: 0.14,
    shadowRadius: 6,
    shadowOffset: { width: 0, height: 2 },
    zIndex: 20,
  },
  collapsedDrag: {
    flex: 1,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
    height: '100%',
  },
  collapsedTitle: { fontSize: 12.5, fontWeight: '700', color: '#1f3d32', flexShrink: 1 },
  miniBtn: {
    paddingHorizontal: 8,
    paddingVertical: 5,
    borderRadius: 12,
    backgroundColor: '#ffffff',
    borderWidth: 1,
    borderColor: '#c3d8ce',
  },
  miniBtnText: { fontSize: 11.5, fontWeight: '700', color: '#244538' },
});
