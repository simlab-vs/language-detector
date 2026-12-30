/** True iff the browser can colour ranges of a text, and its user has not chosen the colours of all pages. */
export const canColour =
  "highlights" in CSS &&
  CSS.supports("color", "light-dark(black, white)") &&
  !matchMedia("(forced-colors: active)").matches;

/** Give the CSS colour of the language `tag`, paler the less probable it is. */
export function colourOf(tag, probability = 1) {
  return `color-mix(in srgb, var(--${tag}) ${Math.round((0.4 + 0.6 * probability) * 62)}%, transparent)`;
}

/** Give the ranges with the CSS `declaration`, which `name` stands for. */
function highlight(name, declaration) {
  if (!CSS.highlights.has(name)) {
    const style = new CSSStyleSheet();
    style.insertRule(`::highlight(${name}) { ${declaration} }`);
    document.adoptedStyleSheets.push(style);
    CSS.highlights.set(name, new Highlight());
  }
  return CSS.highlights.get(name);
}

function highlightOf({ tag, probability }) {
  if (!tag) return highlight("unknown", "text-decoration: underline 1px dashed var(--quiet)");
  const tenths = Math.round(probability * 10);
  return highlight(`${tag}-${tenths}`, `background-color: ${colourOf(tag, tenths / 10)}`);
}

/** Give how many items at the start of `left` and `right` are the same. */
function commonStart(left, right) {
  const different = left.findIndex((item, index) => item !== right[index]);
  return different < 0 ? left.length : different;
}

/** Make `layer` show each of `lines` in an element of its own, and replace only the elements that differ. */
function showLines(layer, lines) {
  const elements = [...layer.children];
  const shown = elements.map((element) => element.textContent);
  const start = commonStart(shown, lines);
  const end = commonStart(shown.slice(start).reverse(), lines.slice(start).reverse());
  const added = new DocumentFragment();
  for (const line of lines.slice(start, lines.length - end)) {
    added.append(document.createElement("div"));
    added.lastChild.textContent = line;
  }
  for (const element of elements.slice(start, elements.length - end)) element.remove();
  layer.insertBefore(added, elements[elements.length - end] ?? null);
}

/**
 * Give the ranges of `parts` in `layer`, in their order.
 *
 * Precondition: `parts` are in the order of the text, and each is in one line.
 */
function rangesOf(layer, parts) {
  let line = layer.firstChild?.firstChild;
  let start = 0;
  return parts.map((part) => {
    while (start + line.length <= part.start) {
      start += line.length;
      line = line.parentElement.nextSibling.firstChild;
    }
    const range = new Range();
    range.setStart(line, part.start - start);
    range.setEnd(line, part.end - start);
    return range;
  });
}

/** Make `layer` show `text` with each of `parts` in the colour of its language, and give their ranges. */
export function showParts(layer, text, parts) {
  showLines(
    layer,
    text.split("\n").map((line) => `${line}\n`),
  );
  const ranges = rangesOf(layer, parts);
  if (!canColour) return ranges;
  for (const highlight of CSS.highlights.values()) highlight.clear();
  parts.forEach((part, index) => highlightOf(part).add(ranges[index]));
  return ranges;
}

/** Underline `range`, and no other. */
export function showChosen(range) {
  if (!canColour) return;
  const chosen = highlight("chosen", "text-decoration: underline 2px var(--ink)");
  chosen.clear();
  if (range) chosen.add(range);
}
