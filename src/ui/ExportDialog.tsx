import { useState } from 'react';
import { Modal, Platform, Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import type { ExportReceipt } from '../export';

export type ExportResult =
  | {
      kind: 'saved';
      receipt: ExportReceipt;
      copyUri?: string;
      copyError?: string;
      contributionStatus?: { ok: boolean; message: string };
    }
  | { kind: 'error'; message: string };

type Props = {
  result: ExportResult;
  copying: boolean;
  contributing?: boolean;
  onCopy: () => void;
  onContributeAnnotated?: () => void;
  onClose: () => void;
};

export function ExportDialog({
  result,
  copying,
  contributing = false,
  onCopy,
  onContributeAnnotated,
  onClose,
}: Props) {
  const [consentChecked, setConsentChecked] = useState(false);

  return (
    <Modal transparent animationType="fade" onRequestClose={onClose} statusBarTranslucent>
      <View style={styles.backdrop}>
        <View style={styles.dialog} accessibilityViewIsModal>
          <ScrollView contentContainerStyle={styles.body} bounces={false}>
            <Text accessibilityRole="header" style={styles.title}>
              {result.kind === 'saved' ? '笔迹已导出' : '导出失败'}
            </Text>
            {result.kind === 'saved' ? (
              <>
                <Text style={styles.summary}>
                  {result.receipt.strokeCount} 笔 · {result.receipt.pointCount} 个采样点 ·{' '}
                  {result.receipt.stallCount} 次卡壳
                  {result.receipt.annotationCount !== undefined
                    ? ` · ${result.receipt.annotationCount} 条标注`
                    : ''}
                </Text>
                <Text style={styles.caption}>应用文档目录</Text>
                <Text selectable style={styles.path}>
                  {result.receipt.uri}
                </Text>
                {result.copyUri && (
                  <>
                    <Text style={styles.caption}>已另存到所选目录</Text>
                    <Text selectable style={styles.path}>
                      {result.copyUri}
                    </Text>
                  </>
                )}
                {result.copyError && (
                  <Text selectable style={styles.error}>
                    {result.copyError}
                  </Text>
                )}

                {/* FR-05：脱敏标注样本显式授权贡献开关 */}
                {onContributeAnnotated && (
                  <View style={styles.consentBox}>
                    <Pressable
                      accessibilityRole="checkbox"
                      accessibilityState={{ checked: consentChecked }}
                      disabled={contributing || Boolean(result.contributionStatus?.ok)}
                      onPress={() => setConsentChecked((v) => !v)}
                      style={styles.consentRow}
                    >
                      <View style={[styles.checkbox, consentChecked && styles.checkboxChecked]}>
                        <Text style={styles.checkboxMark}>{consentChecked ? '✓' : ''}</Text>
                      </View>
                      <Text style={styles.consentText}>
                        同步匿名化过程标注至研究服务器（不含个人身份，用于改进停顿与公式识别模型）
                      </Text>
                    </Pressable>
                    {consentChecked && !result.contributionStatus?.ok && (
                      <Pressable
                        accessibilityRole="button"
                        disabled={contributing}
                        onPress={onContributeAnnotated}
                        style={[styles.contributeBtn, contributing && styles.disabled]}
                      >
                        <Text style={styles.contributeBtnText}>
                          {contributing ? '正在匿名上传…' : '确认匿名同步至研究服务器'}
                        </Text>
                      </Pressable>
                    )}
                    {result.contributionStatus && (
                      <Text
                        style={[
                          styles.contribStatus,
                          !result.contributionStatus.ok && styles.errorInline,
                        ]}
                      >
                        {result.contributionStatus.message}
                      </Text>
                    )}
                  </View>
                )}

                {Platform.OS === 'android' && (
                  <Pressable
                    accessibilityRole="button"
                    disabled={copying || contributing}
                    onPress={onCopy}
                    style={styles.secondary}
                  >
                    <Text style={styles.secondaryText}>
                      {copying ? '正在另存…' : '另存到手机文件夹'}
                    </Text>
                  </Pressable>
                )}
              </>
            ) : (
              <Text selectable style={styles.error}>
                {result.message}
              </Text>
            )}
            <Pressable
              accessibilityRole="button"
              disabled={copying || contributing}
              onPress={onClose}
              style={styles.primary}
            >
              <Text style={styles.primaryText}>返回画布</Text>
            </Pressable>
          </ScrollView>
        </View>
      </View>
    </Modal>
  );
}

const styles = StyleSheet.create({
  backdrop: {
    flex: 1,
    padding: 20,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: 'rgba(13,24,26,0.32)',
  },
  dialog: {
    width: '100%',
    maxWidth: 450,
    maxHeight: '88%',
    borderRadius: 12,
    backgroundColor: '#ffffff',
    overflow: 'hidden',
  },
  body: { padding: 22 },
  title: { fontSize: 21, fontWeight: '700', color: '#18282b' },
  summary: { marginTop: 5, color: '#49595a' },
  caption: { marginTop: 16, marginBottom: 6, color: '#425859', fontSize: 13, fontWeight: '600' },
  path: { color: '#152325', backgroundColor: '#f2f4f4', padding: 10, fontSize: 13 },
  error: { marginVertical: 14, color: '#822e21' },
  errorInline: { color: '#822e21' },
  consentBox: {
    marginTop: 14,
    padding: 10,
    borderRadius: 8,
    backgroundColor: '#f5f9f7',
    borderWidth: 1,
    borderColor: '#d5e3dd',
    gap: 8,
  },
  consentRow: { flexDirection: 'row', alignItems: 'flex-start', gap: 8 },
  checkbox: {
    width: 18,
    height: 18,
    borderRadius: 4,
    borderWidth: 1.5,
    borderColor: '#2d574c',
    alignItems: 'center',
    justifyContent: 'center',
    marginTop: 1,
  },
  checkboxChecked: { backgroundColor: '#255c4a', borderColor: '#255c4a' },
  checkboxMark: { color: '#ffffff', fontSize: 11, fontWeight: '700' },
  consentText: { flex: 1, fontSize: 12.5, color: '#274038', lineHeight: 18 },
  contributeBtn: {
    minHeight: 38,
    borderRadius: 6,
    backgroundColor: '#2e6553',
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: 12,
  },
  contributeBtnText: { color: '#ffffff', fontSize: 13, fontWeight: '600' },
  contribStatus: { fontSize: 12, color: '#215743', lineHeight: 17 },
  disabled: { opacity: 0.65 },
  secondary: {
    minHeight: 44,
    marginTop: 14,
    alignItems: 'center',
    justifyContent: 'center',
    borderWidth: 1,
    borderColor: '#b6c7c7',
    borderRadius: 6,
  },
  secondaryText: { color: '#203a3b', fontWeight: '600' },
  primary: {
    minHeight: 44,
    marginTop: 10,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: '#263f41',
    borderRadius: 6,
  },
  primaryText: { color: '#ffffff', fontWeight: '600' },
});
