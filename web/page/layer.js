/** Probability below which a language is shown with a question mark. */
const UNSURE = 0.5;

/** Blocks of the layer in their order: their content as text, and their element. */
let blocks = [];

function markOf({ tag, probability }, text) {
  const mark = document.createElement("mark");
  mark.textContent = text;
  if (tag) {
    mark.dataset.language = tag;
    mark.dataset.label = probability < UNSURE ? `${tag}?` : tag;
    mark.style.setProperty("--probability", probability);
  }
  return mark;
}

/** Give the element of the block of `text` from `start` to `end`, with a mark around each of its `parts`. */
function elementOf({ text, start, end, parts }) {
  const created = document.createElement("div");
  let position = start;
  for (const part of parts) {
    created.append(text.slice(position, part.start), markOf(part, text.slice(part.start, part.end)));
    position = part.end;
  }
  created.append(text.slice(position, end));
  return created;
}

/** Cut `text` into blocks that end after a line break between two of `parts`, or at the end of the text. */
function cut(text, parts) {
  const found = [];
  let block = { text, start: 0, parts: [] };
  const close = (end) => {
    const languages = block.parts.map(({ start, tag, probability }) => [start - block.start, tag, probability]);
    found.push({ ...block, end, content: JSON.stringify([text.slice(block.start, end), languages]) });
    block = { text, start: end, parts: [] };
  };
  parts.forEach((part, index) => {
    block.parts.push(part);
    const next = parts[index + 1]?.start ?? part.end;
    const lineBreak = text.slice(part.end, next).lastIndexOf("\n");
    if (lineBreak >= 0) close(part.end + lineBreak + 1);
  });
  close(text.length);
  return found;
}

/** Give how many blocks at the start of `left` and `right` have the same content. */
function commonStart(left, right) {
  const different = left.findIndex(({ content }, index) => content !== right[index]?.content);
  return different < 0 ? left.length : different;
}

/**
 * Make `layer` show `text` with a mark around each of `parts`, and give the marks in the order of the parts.
 *
 * Only the blocks that changed since the last call are replaced.
 */
export function showMarks(layer, text, parts) {
  const next = cut(`${text}\n`, parts);
  const start = commonStart(blocks, next);
  const end = commonStart(blocks.slice(start).reverse(), next.slice(start).reverse());
  const kept = blocks.length - end;
  for (const { element } of blocks.slice(start, kept)) element.remove();
  const added = next.slice(start, next.length - end).map((block) => ({ ...block, element: elementOf(block) }));
  const content = new DocumentFragment();
  for (const { element } of added) content.append(element);
  layer.insertBefore(content, layer.children[start] ?? null);
  blocks = [...blocks.slice(0, start), ...added, ...blocks.slice(kept)];
  return [...layer.querySelectorAll("mark")];
}
