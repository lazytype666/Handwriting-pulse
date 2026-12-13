import { memo } from 'react';
import { ScrollView, StyleSheet, Text, View } from 'react-native';
import { HINT_STYLE_LABELS } from '../engine';
import type { useHints } from '../hints';
import { ActionButton } from './Controls';
import { STALL_LABEL } from './HistoryView';
import { MathRichText } from './MathFormulaText';

type Props = Pick<
  ReturnType<typeof useHints>,
  'current' | 'advance' | 'dismiss' | 'dismissWithThinking'
>;

export const HintCard = memo(function HintCard({
  current,
  advance,
  dismiss,
  dismissWithThinking,
}: Props) {
  if (!current) return null;
  if (current.nudge) {
    return <View style={styles.nudgeRow}>
      <View style={{flex:1}}>
        <Text style={styles.title}>{current.text}</Text>
        {!!current.reason && <Text numberOfLines={1} style={styles.source}>{current.reason}</Text>}
      </View>
      <ActionButton label="我在想" onPress={dismissWithThinking} />
      <ActionButton label="提示" primary onPress={advance} />
      <ActionButton label="×" accessibilityLabel="收起提示" onPress={dismiss} />
    </View>;
  }
  const styleTag = current.style ? ` · ${HINT_STYLE_LABELS[current.style]}` : '';
  const stepBadge = current.stepTag ? ` · ${current.stepTag}` : '';
  const sourceLabel = current.upgrading
    ? '正在结合笔迹深化…'
    : current.source === 'offline'
      ? '离线步骤引导'
      : current.source === 'cache'
        ? '步骤图谱定位'
        : current.source === 'online'
          ? '针对当前笔迹'
          : '正在分析草稿…';

  return (
    <View style={[styles.card, current.level === 0 && styles.nudgeCard]}>
      <View style={styles.header}>
        <Text style={styles.title}>
          {current.level === 0 ? '微轻推 L0' : `L${current.level}`} · {STALL_LABEL[current.type]}
          {stepBadge}
          {styleTag}
        </Text>
        <Text style={styles.source}>{sourceLabel}</Text>
      </View>
      <ScrollView style={styles.scroll} contentContainerStyle={styles.copy}>
        {current.reason && <Text style={styles.source}>提示原因 · {current.reason}</Text>}
        <View accessibilityLiveRegion="polite">
          <MathRichText
            text={current.text}
            fontSize={15.5}
            color="#22392b"
            textStyle={styles.text}
          />
        </View>
      </ScrollView>
      <View style={styles.footerRow}>
        <Text style={styles.resumeHint}>开始写字自动收起</Text>
        <View style={styles.actions}>
          <ActionButton label="我在想，别打扰" onPress={dismissWithThinking} />
          <ActionButton label="收起" onPress={dismiss} />
          {current.level < 3 && (
            <ActionButton
              label={
                current.upgrading
                  ? '生成中…'
                  : current.level === 0
                    ? '展开 L1 思路'
                    : `再提示一点 (L${current.level + 1})`
              }
              primary
              onPress={advance}
              disabled={current.source === 'loading' || Boolean(current.upgrading)}
            />
          )}
        </View>
      </View>
    </View>
  );
});

const styles = StyleSheet.create({
  nudgeRow: {width:'100%',maxWidth:490, flexDirection:'row',alignItems:'center',paddingLeft:10,
    paddingVertical:4,backgroundColor:'#f1f6f3',borderWidth:1,borderColor:'#b4c8bb',borderRadius:10},
  card: {
    alignSelf: 'center',
    width: '100%',
    maxWidth: 560,
    maxHeight: '94%',
    padding: 12,
    gap: 5,
    backgroundColor: '#f1f6f3',
    borderColor: '#b4c8bb',
    borderWidth: 1,
    borderRadius: 10,
    elevation: 3,
  },
  nudgeCard: {
    paddingVertical: 8,
    paddingHorizontal: 11,
    backgroundColor: '#f6faf8',
    borderColor: '#cde0d6',
  },
  header: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 4,
  },
  title: { fontWeight: '700', fontSize: 14.5, color: '#244636' },
  source: { color: '#53705d', fontSize: 12 },
  scroll: { flexGrow: 0, flexShrink: 1 },
  copy: { paddingVertical: 3 },
  text: { fontSize: 15.5, color: '#22392b', lineHeight: 23 },
  footerRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    flexWrap: 'wrap',
    gap: 6,
  },
  resumeHint: { fontSize: 11.5, color: '#6b8274' },
  actions: { flexDirection: 'row', justifyContent: 'flex-end', gap: 6, flexWrap: 'wrap' },
});
