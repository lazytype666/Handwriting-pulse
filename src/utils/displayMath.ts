import { parseMathSegments, type RichSegment } from './mathFormat';

function normalizeOperators(raw: string) {
  return raw
    .replace(/∫/g, '\\int ')
    .replace(/∑/g, '\\sum ')
    .replace(/√(?=\s*\{)/g, '\\sqrt');
}

function splitBlocks(text: string) {
  const parts: string[] = [];
  const plain = (s: string) => parts.push(...s.split(/([\u3400-\u9fff，。；：！？、]+|\n+)/));
  let start = 0,
    depth = 0,
    block = 0;
  const tags = /\\(begin|end)\{[^}]+\}/g;
  for (const tag of text.matchAll(tags)) {
    if (tag[1] === 'begin') {
      if (depth++ === 0) block = tag.index!;
    } else if (depth > 0 && --depth === 0) {
      plain(text.slice(start, block));
      start = tag.index! + tag[0].length;
      parts.push(text.slice(block, start));
    }
  }
  plain(text.slice(start));
  return parts;
}

// Display-only recovery for OCR output. Never rewrite the source sent to the solver.
export function displaySegments(source: string): RichSegment[] {
  const normalized = source
    .replace(/^\s*\x60\x60\x60(?:latex|math|tex)?\s*$/gim, '\n')
    .replace(
      /(^|[^\\])\\\\(?=(?:[()[\]]|(?:[dt]?frac|sqrt|lim|int|sum|prod|infty|to|pi|alpha|beta|theta|begin|end)\b))/g,
      '$1\\',
    )
    .replace(/\\begin\{(equation\*?|displaymath)\}([\s\S]*?)\\end\{\1\}/g, (_, _env, body) => '$$' + body + '$$');
  const out: RichSegment[] = [];
  for (const segment of parseMathSegments(normalized)) {
    if (segment.type !== 'text') {
      out.push({ ...segment, raw: normalizeOperators(segment.raw) });
      continue;
    }
    // Preserve matrix rows and separate Chinese instructions from unwrapped formulas.
    const parts = splitBlocks(segment.raw);
    for (const part of parts) {
      if (!part) continue;
      const raw = part.trim();
      if (/\\[A-Za-z]+|[a-zA-Z0-9)]\s*[\^_]\s*[\w{+-]|[∫∑√]/.test(raw)) {
        out.push({ type: raw.startsWith('\\begin') ? 'display_math' : 'inline_math', raw: normalizeOperators(raw) });
      } else {
        const last = out[out.length - 1];
        if (last?.type === 'text') last.raw += part;
        else out.push({ type: 'text', raw: part });
      }
    }
  }
  return out;
}
