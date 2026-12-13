import * as FileSystem from 'expo-file-system/legacy';
import type { Paper } from '../capture/InkCanvas';
import type { StallEvent } from '../stalls';

export type Page = Paper & { question: string; image: string | null; events: StallEvent[] };
export type Book = { pages: Page[]; index: number; penOnly: boolean };
export function blank(): Page {
  return { strokes: [], stallEvents: [], viewport: { x: 0, y: 0, scale: 1 }, question: '', image: null, events: [] };
}

function validPage(page: Page) {
  const v = page.viewport;
  const ids = new Set<number>();
  return (
    typeof page.question === 'string' &&
    (page.image === null || typeof page.image === 'string') &&
    [v.x, v.y, v.scale].every(Number.isFinite) &&
    v.scale >= 0.5 &&
    v.scale <= 4 &&
    [page.events, page.stallEvents].every(
      (events) => Array.isArray(events) && events.every((e) => e && Number.isFinite(e.startedAt)),
    ) &&
    Array.isArray(page.strokes) &&
    page.strokes.every((s) => {
      if (!Number.isSafeInteger(s.id) || ids.has(s.id)) return false;
      ids.add(s.id);
      return (
        (!s.tool || s.tool === 'eraser') &&
        (s.width === undefined || (Number.isFinite(s.width) && s.width > 0)) &&
        Array.isArray(s.points) &&
        s.points.length > 0 &&
        s.points.every((p) => [p.x, p.y, p.t].every(Number.isFinite))
      );
    })
  );
}

// Alternate slots: interruption of a write cannot destroy the previous complete revision.
export class DraftStore {
  private revision = 0;
  private encoded = new WeakMap<Page,string>();
  private uri(slot: number) {
    if (!FileSystem.documentDirectory) throw Error('本机存储不可用');
    return FileSystem.documentDirectory + 'penpulse-notebook-v1-' + slot + '.json';
  }
  async load(): Promise<Book | null> {
    let best: Book | null = null;
    let exists = false;
    this.revision = 0;
    for (const slot of [0, 1]) {
      const uri = this.uri(slot);
      if (!(await FileSystem.getInfoAsync(uri)).exists) continue;
      exists = true;
      const raw = await FileSystem.readAsStringAsync(uri);
      try {
        const data = JSON.parse(raw);
        const book: Book = data.book;
        if (
          Number.isSafeInteger(data.revision) &&
          data.revision % 2 === slot &&
          data.revision > this.revision &&
          Array.isArray(book.pages) &&
          Number.isInteger(book.index) &&
          book.index >= 0 &&
          book.index < book.pages.length &&
          typeof book.penOnly === 'boolean' &&
          book.pages.every(validPage)
        ) {
          best = book;
          this.revision = data.revision;
        }
      } catch {
        /* try the other revision */
      }
    }
    if (exists && !best) throw Error('未发现可读取的草稿版本');
    return best;
  }
  async save(book: Book) {
    const revision = this.revision + 1;
    // The notebook replaces a page on edit. Reuse unchanged pages during autosave.
    const pages = book.pages.map((page, i) => {
      const raw = (i !== book.index && this.encoded.get(page)) || JSON.stringify(page);
      this.encoded.set(page, raw);
      return raw;
    });
    const json = '{"revision":'+revision+',"book":{"index":'+book.index+',"penOnly":'+book.penOnly+',"pages":['+pages.join(',')+']}}';
    await FileSystem.writeAsStringAsync(this.uri(revision % 2), json);
    this.revision = revision;
  }
}
