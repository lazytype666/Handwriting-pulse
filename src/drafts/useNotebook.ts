import { useCallback, useEffect, useRef, useState } from 'react';
import { AppState } from 'react-native';
import { blank, DraftStore, type Book, type Page } from './storage';

export function useNotebook(capture: () => Promise<Page>, restore: (page: Page) => Promise<void>) {
  const callbacks = useRef({ capture, restore });
  callbacks.current = { capture, restore };
  const [store] = useState(() => new DraftStore());
  const book = useRef<Book>({ pages: [blank()], index: 0, penOnly: false });
  const [meta, setMeta] = useState({ index: 0, count: 1, penOnly: false });
  const [status, setStatus] = useState('正在读取');
  const [busy, setBusy] = useState(true);
  const [failed, setFailed] = useState(false);
  const locked = useRef(true);
  const queue = useRef(Promise.resolve());
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const dirty = useRef(0);
  const firstChange = useRef(0);
  const [reload, setReload] = useState(0);
  function publish(b: Book) {
    book.current = b;
    setMeta({ index: b.index, count: b.pages.length, penOnly: b.penOnly });
  }
  useEffect(() => {
    let live = true;
    setFailed(false);
    void (async () => {
      const b = await store.load();
      if (!live) return;
      if (b) {
        await callbacks.current.restore(b.pages[b.index]);
        if (!live) return;
        publish(b);
      }
      setStatus(b ? '已恢复' : '空白草稿');
      locked.current = false;
      setBusy(false);
    })().catch(() => {
      if (live) setFailed(true);
    });
    return () => {
      live = false;
      clearTimeout(timer.current);
    };
  }, [store, reload]);

  const flush = useCallback(() => {
    clearTimeout(timer.current);
    timer.current = undefined;
    firstChange.current = 0;
    if (locked.current) return;
    const version = dirty.current;
    queue.current = queue.current
      .then(async () => {
        if (version !== dirty.current && timer.current) return;
        const b = book.current;
        const page = await callbacks.current.capture();
        b.pages[b.index] = page;
        await store.save(b);
        if (version === dirty.current) setStatus('已保存');
      })
      .catch(() => setStatus('保存失败 · 重试'));
  }, [store]);

  const changed = useCallback(() => {
    if (locked.current) return;
    dirty.current++;
    setStatus('待保存');
    // Coalesce rapid writing, but do not defer a continuous session indefinitely.
    const now = Date.now();
    if (!firstChange.current) firstChange.current = now;
    clearTimeout(timer.current);
    timer.current = setTimeout(flush, Math.max(0, Math.min(950, 4000 - (now - firstChange.current))));
  }, [flush]);

  useEffect(() => {
    const sub = AppState.addEventListener('change', (state) => {
      if (state !== 'active') flush();
    });
    return () => sub.remove();
  }, [flush]);

  async function turn(target: number | 'add' | 'continue' | 'remove') {
    if (locked.current) return;
    const old = book.current;
    if (target === 'remove' && old.pages.length === 1) return;
    if (typeof target === 'number' && (!old.pages[target] || target === old.index)) return;
    locked.current = true;
    setBusy(true);
    clearTimeout(timer.current);
    timer.current = undefined;
    firstChange.current = 0;
    await queue.current;
    let transitioning = false;
    try {
      const pages = old.pages.slice();
      pages[old.index] = await callbacks.current.capture();
      let index = old.index;
      if (target === 'continue') {
        const { question, image } = pages[index];
        pages.splice(++index, 0, { ...blank(), question, image });
      } else if (target === 'add') index = pages.push(blank()) - 1;
      else if (target === 'remove') {
        pages.splice(index, 1);
        index = Math.min(index, pages.length - 1);
      } else index = target;
      const next = { ...old, pages, index };
      await store.save(next);
      transitioning = true;
      await callbacks.current.restore(pages[index]);
      publish(next);
      setStatus('已保存');
    } catch {
      if (transitioning) {
        setFailed(true);
        return;
      }
      setStatus('保存失败 · 重试');
    }
    locked.current = false;
    setBusy(false);
  }
  function togglePen() {
    if (locked.current) return;
    publish({ ...book.current, penOnly: !book.current.penOnly });
    changed();
  }
  return { ...meta, busy, failed, status, turn, togglePen, changed, flush, retry: () => setReload((v) => v + 1) };
}
