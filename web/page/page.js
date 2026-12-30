import initialise, { Analyser, Split } from "./detector/language_detector_web.js";
import { examples } from "./examples.js";
import { showMarks } from "./layer.js";

/** Pause in typing, in milliseconds, before a screen reader is told the languages. */
const ANNOUNCEMENT_DELAY = 1000;

const field = document.querySelector("#text");
const layer = document.querySelector(".layer");
const current = document.querySelector(".current");
const details = document.querySelector("details");
const status = document.querySelector("[role=status]");
const languageNames = new Intl.DisplayNames(["en"], { type: "language" });
const percent = new Intl.NumberFormat("en", { style: "percent" });

/** Parts of the text in the field, in its order, and the elements of the layer that mark them. */
let parts = [];
let marks = [];
let announcement;
let analyser;

/** State of the current frame: whether it shows an update, and whether the text changed after it. */
const frame = { updated: false, outdated: false };

/** Give a new element with `properties` and `children`. */
function element(name, properties = {}, ...children) {
  const created = Object.assign(document.createElement(name), properties);
  created.append(...children);
  return created;
}

function languageName(tag) {
  return tag === "other" ? "Another language" : languageNames.of(tag);
}

function describe({ tag, probability }) {
  if (!tag) return "Too little text to detect the language";
  return `${languageName(tag)}, ${probability > 0.99 ? "over 99%" : percent.format(probability)} sure`;
}

function selectedSplit() {
  return Split[document.querySelector("[name=split]:checked").value];
}

function showShares(shares) {
  const swatch = (tag) => {
    const created = element("span", { className: "swatch", ariaHidden: "true" }, tag === "other" ? "…" : (tag ?? ""));
    if (tag) created.dataset.language = tag;
    return created;
  };
  const items = shares.map(({ tag, fraction }) =>
    element(
      "li",
      {},
      swatch(tag),
      element("span", {}, languageName(tag)),
      " ",
      element("b", {}, percent.format(fraction)),
    ),
  );
  const undetected = parts.filter((part) => !part.tag).length;
  if (undetected > 0) {
    const label = `Too little text: ${undetected} ${undetected === 1 ? "part" : "parts"}`;
    items.push(element("li", {}, swatch(), element("span", {}, label)));
  }
  document.querySelector(".shares").replaceChildren(...items);
  const segments = shares.map(({ tag, fraction }) => {
    const segment = element("span");
    segment.dataset.language = tag;
    segment.style.flexGrow = fraction;
    return segment;
  });
  document.querySelector(".bar").replaceChildren(...segments);
}

/** Show the language of the part at `index`, by default the one at the cursor. */
function showCurrent(index = partAtCursor()) {
  layer.querySelector(".chosen")?.classList.remove("chosen");
  marks[index]?.classList.add("chosen");
  current.textContent = parts[index]
    ? describe(parts[index])
    : "Put the cursor in a part or point at it to see how sure the model is.";
}

function partAtCursor() {
  return parts.findIndex(({ start, end }) => start <= field.selectionStart && field.selectionStart <= end);
}

/** Give the index of the part at the pointer, `undefined` iff there is none. */
function partAtPointer({ clientX, clientY }) {
  const mark = document.elementsFromPoint(clientX, clientY).find((found) => found.matches("mark"));
  return mark && marks.indexOf(mark);
}

/** List the parts with their languages, iff the list is open. */
function showList() {
  if (!details.open) return;
  const items = parts.map((part) => {
    const text = element("span", { lang: part.tag && part.tag !== "other" ? part.tag : "" });
    text.textContent = field.value.slice(part.start, part.end);
    return element("li", {}, element("b", {}, describe(part)), " ", text);
  });
  document.querySelector(".parts").replaceChildren(...items);
}

/** Tell a screen reader the languages once the typing pauses. */
function announce(shares) {
  const message = shares.map(({ tag, fraction }) => `${languageName(tag)} ${percent.format(fraction)}`).join(", ");
  clearTimeout(announcement);
  announcement = setTimeout(() => (status.textContent = message), ANNOUNCEMENT_DELAY);
}

function update() {
  const { parts: found, shares: fractions } = analyser.analyse(field.value, selectedSplit());
  parts = found.map(({ start, end, tag, probability }) => ({ start, end, tag, probability }));
  const shares = fractions.map(({ tag, fraction }) => ({ tag, fraction }));
  marks = showMarks(layer, field.value, parts);
  showShares(shares);
  showCurrent();
  showList();
  announce(shares);
}

/** Update the page now, or in the next frame iff this one already shows an update and nothing was pasted. */
function updateOncePerFrame({ inputType } = {}) {
  if (frame.updated && inputType !== "insertFromPaste") {
    frame.outdated = true;
    return;
  }
  update();
  frame.updated = true;
  requestAnimationFrame(() => {
    const { outdated } = frame;
    Object.assign(frame, { updated: false, outdated: false });
    if (outdated) updateOncePerFrame();
  });
}

/** Replace the text of the field as typing does, so that the browser can undo it. */
function replaceText(text) {
  const focused = document.activeElement;
  field.focus({ preventScroll: true });
  field.select();
  document.execCommand("insertText", false, text);
  field.setSelectionRange(0, 0);
  focused?.focus({ preventScroll: true });
  field.parentElement.scrollTop = 0;
}

function addExamples() {
  const buttons = examples.map(({ label, text }) =>
    element("button", { type: "button", onclick: () => replaceText(text) }, label),
  );
  document.querySelector(".examples").append(...buttons);
}

function listen() {
  field.addEventListener("input", updateOncePerFrame);
  field.addEventListener("pointermove", (event) => showCurrent(partAtPointer(event)));
  field.addEventListener("pointerleave", () => showCurrent());
  document.addEventListener("selectionchange", () => showCurrent());
  details.addEventListener("toggle", showList);
  document.querySelector(".switch").addEventListener("change", update);
}

async function start() {
  addExamples();
  field.value ||= examples[0].text;
  try {
    await initialise();
  } catch (error) {
    current.textContent = `The language detection model could not be loaded. ${error}`;
    return;
  }
  analyser = new Analyser();
  listen();
  update();
}

start();
