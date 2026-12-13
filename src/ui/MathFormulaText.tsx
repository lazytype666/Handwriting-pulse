import { memo, useState } from 'react';
import { displaySegments } from '../utils/displayMath';
import { ScrollView, StyleSheet, Text, View, type TextStyle } from 'react-native';
import { parseFormulaNodes, type MathNode } from '../utils/mathFormat';

type FormulaProps = {
  latex: string;
  fontSize?: number;
  color?: string;
  display?: boolean;
};

type RichTextProps = {
  text: string;
  fontSize?: number;
  color?: string;
  textStyle?: TextStyle;
};

function renderNodes(nodes: MathNode[], fontSize: number, color: string, keyPrefix: string): React.ReactNode[] {
  const subSize = Math.max(10, Math.round(fontSize * 0.68));
  return nodes.map((node, idx) => {
    const key = `${keyPrefix}_${idx}`;
    if (node.kind === 'text') {
      return (
        <Text key={key} style={[styles.mathText, { fontSize, color }]}>
          {node.value}
        </Text>
      );
    }

    if (node.kind === 'stack') {
      return (
        <View key={key} style={{ alignItems: 'center' }}>
          {node.above && <View style={styles.inlineRow}>{renderNodes(node.above, subSize, color, key + '_a')}</View>}
          <View style={styles.inlineRow}>{renderNodes(node.body, fontSize, color, key + '_b')}</View>
          {node.below && <View style={styles.inlineRow}>{renderNodes(node.below, subSize, color, key + '_d')}</View>}
        </View>
      );
    }

    if (node.kind === 'frac') {
      return (
        <View key={key} style={styles.fracCol}>
          <View style={styles.fracRow}>{renderNodes(node.num, Math.max(11, fontSize - 2), color, `${key}_n`)}</View>
          <View style={[styles.fracBar, { backgroundColor: color }]} />
          <View style={styles.fracRow}>{renderNodes(node.den, Math.max(11, fontSize - 2), color, `${key}_d`)}</View>
        </View>
      );
    }

    if (node.kind === 'sqrt') {
      return (
        <View key={key} style={styles.sqrtWrap}>
          {node.degree && (
            <View style={[styles.inlineRow, { marginBottom: fontSize * 0.55 }]}>
              {renderNodes(node.degree, subSize, color, key + '_degree')}
            </View>
          )}
          <Text style={[styles.mathText, { fontSize: fontSize + 1, color }]}>√</Text>
          <View style={[styles.sqrtBody, { borderTopColor: color }]}>
            {renderNodes(node.body, fontSize, color, `${key}_r`)}
          </View>
        </View>
      );
    }

    if (node.kind === 'sup') {
      return (
        <View key={key} style={styles.scriptGroup}>
          {renderNodes(node.base, fontSize, color, `${key}_b`)}
          <View style={[styles.supBox, { marginBottom: Math.round(fontSize * 0.42) }]}>
            {renderNodes(node.sup, subSize, color, `${key}_u`)}
          </View>
        </View>
      );
    }

    if (node.kind === 'sub') {
      return (
        <View key={key} style={styles.scriptGroup}>
          {renderNodes(node.base, fontSize, color, `${key}_b`)}
          <View style={[styles.subBox, { marginTop: Math.round(fontSize * 0.38) }]}>
            {renderNodes(node.sub, subSize, color, `${key}_l`)}
          </View>
        </View>
      );
    }

    if (node.kind === 'subsup') {
      return (
        <View key={key} style={styles.scriptGroup}>
          {renderNodes(node.base, fontSize, color, `${key}_b`)}
          <View style={styles.subsupCol}>
            <View style={styles.inlineRow}>{renderNodes(node.sup, subSize, color, `${key}_u`)}</View>
            <View style={styles.inlineRow}>{renderNodes(node.sub, subSize, color, `${key}_l`)}</View>
          </View>
        </View>
      );
    }

    if (node.kind === 'bigop') {
      const isLim = node.op === 'lim';
      if (isLim) {
        return (
          <View key={key} style={styles.limCol}>
            <Text style={[styles.mathText, { fontSize, color, fontWeight: '600' }]}>lim</Text>
            {node.sub && <View style={styles.inlineRow}>{renderNodes(node.sub, subSize, color, `${key}_limsub`)}</View>}
          </View>
        );
      }
      return (
        <View key={key} style={styles.scriptGroup}>
          <Text style={[styles.bigOp, { fontSize: Math.round(fontSize * 1.45), color }]}>{node.op}</Text>
          {(node.sup || node.sub) && (
            <View style={styles.subsupCol}>
              <View style={styles.inlineRow}>
                {node.sup ? (
                  renderNodes(node.sup, subSize, color, `${key}_bu`)
                ) : (
                  <Text style={{ fontSize: subSize }}> </Text>
                )}
              </View>
              <View style={styles.inlineRow}>
                {node.sub ? (
                  renderNodes(node.sub, subSize, color, `${key}_bl`)
                ) : (
                  <Text style={{ fontSize: subSize }}> </Text>
                )}
              </View>
            </View>
          )}
        </View>
      );
    }

    if (node.kind === 'matrix') {
      return <FormulaTable key={key} node={node} size={fontSize} color={color} />;
    }

    return null;
  });
}

function FormulaTable({
  node,
  size,
  color,
}: {
  node: Extract<MathNode, { kind: 'matrix' }>;
  size: number;
  color: string;
}) {
  const [widths, setWidths] = useState<number[]>([]);
  const bracket = (symbol: string) => {
    if (!symbol) return null;
    const height = Math.max(size * 1.6, node.rows.length * (size + 5));
    return (
      <Text style={{ color, fontSize: height * 0.9, lineHeight: height, transform: [{ scaleX: 0.65 }] }}>{symbol}</Text>
    );
  };
  return (
    <View style={[styles.matrixWrap, { alignItems: 'center' }]}>
      {bracket(node.left)}
      <View style={styles.matrixGrid}>
        {node.rows.map((row, r) => (
          <View key={r} style={styles.matrixRow}>
            {row.map((cell, c) => (
              <View
                key={c}
                style={[
                  styles.matrixCell,
                  {
                    minWidth: widths[c] ?? 18,
                    justifyContent:
                      node.left === '{' ? 'flex-start' : node.left ? 'center' : c % 2 ? 'flex-start' : 'flex-end',
                    flexDirection: 'row',
                  },
                ]}
              >
                <View
                  style={styles.inlineRow}
                  onLayout={(e) => {
                    const width = Math.ceil(e.nativeEvent.layout.width);
                    if (width > (widths[c] ?? 18))
                      setWidths((old) => {
                        if (width <= (old[c] ?? 18)) return old;
                        const next = old.slice();
                        next[c] = width;
                        return next;
                      });
                  }}
                >
                  {renderNodes(cell, Math.max(11, size - 1), color, r + '_' + c)}
                </View>
              </View>
            ))}
          </View>
        ))}
      </View>
      {bracket(node.right)}
    </View>
  );
}

/** 渲染单个纯 LaTeX 公式块（支持分式横线、积分上下限、极限下方、矩阵对齐） */
export function MathFormulaView({ latex, fontSize = 15, color = '#1b3a2e', display = false }: FormulaProps) {
  const nodes = parseFormulaNodes(latex);
  return (
    <ScrollView
      horizontal
      nestedScrollEnabled
      style={{ maxWidth: '100%', flexGrow: 0 }}
      contentContainerStyle={{ flexGrow: 1, justifyContent: display ? 'center' : 'flex-start' }}
    >
      <View style={[styles.formulaRow, display && styles.displayRow]}>{renderNodes(nodes, fontSize, color, 'f')}</View>
    </ScrollView>
  );
}

/** 将含任意 $...$ / $$...$$ / \(...\) 混排的中英文数学文本渲染为易读排版视图 */
export const MathRichText = memo(function MathRichText({
  text,
  fontSize = 15.5,
  color = '#22392b',
  textStyle,
}: RichTextProps) {
  const segments = displaySegments(text);
  if (segments.length === 0 || !segments.some((s) => s.type !== 'text')) {
    return <Text style={[{ fontSize, color, lineHeight: Math.round(fontSize * 1.45) }, textStyle]}>{text}</Text>;
  }

  return (
    <View style={styles.richContainer}>
      {segments.map((seg, idx) => {
        if (seg.type === 'text') {
          return (
            <Text key={`seg_${idx}`} style={[{ fontSize, color, lineHeight: Math.round(fontSize * 1.45) }, textStyle]}>
              {seg.raw}
            </Text>
          );
        }
        if (seg.type === 'display_math') {
          return (
            <View key={`seg_${idx}`} style={styles.displayPill}>
              <MathFormulaView latex={seg.raw} fontSize={fontSize + 1} color="#173a2c" display />
            </View>
          );
        }
        return (
          <View key={`seg_${idx}`} style={styles.inlinePill}>
            <MathFormulaView latex={seg.raw} fontSize={fontSize} color="#173a2c" />
          </View>
        );
      })}
    </View>
  );
});

const styles = StyleSheet.create({
  richContainer: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    alignItems: 'center',
    gap: 3,
  },
  inlinePill: {
    maxWidth: '100%',
    paddingHorizontal: 4,
    paddingVertical: 1,
    borderRadius: 4,
    backgroundColor: '#e5efe9',
  },
  displayPill: {
    width: '100%',
    paddingVertical: 8,
    paddingHorizontal: 10,
    marginVertical: 3,
    borderRadius: 7,
    backgroundColor: '#eef5f1',
    borderWidth: 1,
    borderColor: '#cfe0d6',
    alignItems: 'center',
  },
  formulaRow: {
    flexDirection: 'row',
    alignItems: 'center',
  },
  displayRow: {
    justifyContent: 'center',
  },
  inlineRow: {
    flexDirection: 'row',
    alignItems: 'center',
  },
  mathText: {
    fontWeight: '500',
  },
  fracCol: {
    alignItems: 'center',
    justifyContent: 'center',
    marginHorizontal: 3,
  },
  fracRow: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 3,
  },
  fracBar: {
    height: 1.3,
    alignSelf: 'stretch',
    marginVertical: 2,
  },
  sqrtWrap: {
    flexDirection: 'row',
    alignItems: 'center',
    marginHorizontal: 2,
  },
  sqrtBody: {
    flexDirection: 'row',
    alignItems: 'center',
    borderTopWidth: 1.3,
    paddingTop: 1,
    paddingHorizontal: 2,
  },
  scriptGroup: {
    flexDirection: 'row',
    alignItems: 'center',
  },
  supBox: {
    flexDirection: 'row',
    alignItems: 'center',
    marginLeft: 1,
  },
  subBox: {
    flexDirection: 'row',
    alignItems: 'center',
    marginLeft: 1,
  },
  subsupCol: {
    justifyContent: 'space-between',
    marginLeft: 1,
    marginRight: 2,
  },
  limCol: {
    alignItems: 'center',
    justifyContent: 'center',
    marginRight: 4,
  },
  bigOp: {
    fontWeight: '400',
    lineHeight: 28,
  },
  matrixWrap: {
    flexDirection: 'row',
    alignItems: 'stretch',
    marginHorizontal: 3,
    paddingVertical: 2,
  },
  matrixGrid: {
    justifyContent: 'center',
    gap: 3,
  },
  matrixRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
  },
  matrixCell: {
    minWidth: 18,
    alignItems: 'center',
  },
});
