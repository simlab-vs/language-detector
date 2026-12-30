import { examples } from "./examples.js";
import { canColour, colourOf, showChosen, showParts } from "./layer.js";

/** Pause in typing, in milliseconds, before a screen reader is told the languages. */
const ANNOUNCEMENT_DELAY = 1000;

/** Number of UTF-16 code units at the start of the text whose languages are shown. */
const MAXIMUM_LENGTH = 100_000;

/** Number of languages named for a part whose language is not sure. */
const MAXIMUM_CANDIDATES = 3;

const field = document.querySelector("#text");
const editor = document.querySelector(".editor");
const layer = document.querySelector(".layer");
const current = document.querySelector(".current");
const details = document.querySelector("details");
const note = document.querySelector(".note");
const status = document.querySelector("[role=status]");
const languageNames = new Intl.DisplayNames(["en"], { type: "language" });
const alternatives = new Intl.ListFormat("en-GB", { type: "disjunction" });
const percent = new Intl.NumberFormat("en", { style: "percent" });

/** Parts of the text in the field, in its order, and their ranges in the layer. */
let parts = [];
let ranges = [];
let announcement;

/** Module of the detector and its analyser, `undefined` until they are loaded. */
let detector;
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

function describe({ start, end, tag, probability }) {
  if (!tag) return describeCandidates(detector.candidates(field.value.slice(start, end)));
  return `${languageName(tag)}, ${probability > 0.99 ? "over 99%" : percent.format(probability)} sure`;
}

function describeCandidates(tags) {
  const languages = tags.filter((tag) => tag !== "other").slice(0, MAXIMUM_CANDIDATES);
  if (languages.length === 0) return "Not sure about the language";
  const others = languages.length < tags.length ? ["another language"] : [];
  return `Not sure: ${alternatives.format([...languages.map(languageName), ...others])}`;
}

function selectedSplit() {
  return detector.Split[document.querySelector("[name=split]:checked").value];
}

function paint(target, tag) {
  target.classList.add("painted");
  target.style.backgroundColor = colourOf(tag);
}

function showShares(shares) {
  const swatch = (tag) => {
    const created = element("span", { className: "swatch", ariaHidden: "true" }, tag === "other" ? "…" : (tag ?? ""));
    if (tag) paint(created, tag);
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
    const label = `Not sure: ${undetected} ${undetected === 1 ? "part" : "parts"}`;
    items.push(element("li", {}, swatch(), element("span", {}, label)));
  }
  document.querySelector(".shares").replaceChildren(...items);
  const segments = shares.map(({ tag, fraction }) => {
    const segment = element("span");
    paint(segment, tag);
    segment.style.flexGrow = fraction;
    return segment;
  });
  document.querySelector(".bar").replaceChildren(...segments);
}

/** Show the language of the part at `index`, by default the one at the cursor. */
function showCurrent(index = partAtCursor()) {
  showChosen(ranges[index]);
  current.textContent = parts[index]
    ? describe(parts[index])
    : "Put the cursor in a part or point at it to see how sure the model is.";
}

function partAtCursor() {
  return parts.findIndex(({ start, end }) => start <= field.selectionStart && field.selectionStart <= end);
}

/** Give the index of the part at the pointer, `undefined` iff there is none. */
function partAtPointer({ clientX, clientY }) {
  const isAtPointer = ({ left, right, top, bottom }) =>
    left <= clientX && clientX <= right && top <= clientY && clientY <= bottom;
  const line = document.elementsFromPoint(clientX, clientY).find(({ parentElement }) => parentElement === layer);
  const index = ranges.findIndex(
    (range) => line?.contains(range.startContainer) && [...range.getClientRects()].some(isAtPointer),
  );
  return index < 0 ? undefined : index;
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

function showNote() {
  note.textContent = canColour
    ? "A paler colour means that the model is less sure."
    : "This browser shows the text without colours. The list of the parts names their languages.";
  if (field.value.length > MAXIMUM_LENGTH) {
    note.textContent += ` Only the first ${MAXIMUM_LENGTH.toLocaleString("en")} characters are read.`;
  }
}

function update() {
  if (!analyser) {
    showParts(layer, field.value, []);
    return;
  }
  const text = field.value.slice(0, MAXIMUM_LENGTH);
  const { parts: found, shares: fractions } = analyser.analyse(text, selectedSplit());
  parts = found.map(({ start, end, tag, probability }) => ({ start, end, tag, probability }));
  const shares = fractions.map(({ tag, fraction }) => ({ tag, fraction }));
  ranges = showParts(layer, field.value, parts);
  showShares(shares);
  showNote();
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
  editor.scrollTop = 0;
}

function addExamples() {
  const buttons = examples.map(({ label, text }) =>
    element("button", { type: "button", onclick: () => replaceText(text) }, label),
  );
  document.querySelector(".examples").append(...buttons);
}

/** Scroll the editor by the keys that some browsers apply to the field, which is as high as its text. */
function scrollByKey(event) {
  const modifiers = event.shiftKey || event.altKey || event.metaKey;
  if (modifiers) return;
  const page = 0.9 * editor.clientHeight;
  if (event.ctrlKey) {
    if (event.key === "Home") editor.scrollTop = 0;
    if (event.key === "End") editor.scrollTop = editor.scrollHeight;
  } else if (event.key === "PageUp" || event.key === "PageDown") {
    event.preventDefault();
    editor.scrollBy(0, event.key === "PageUp" ? -page : page);
  }
}

function listen() {
  field.addEventListener("input", updateOncePerFrame);
  document.querySelector(".switch").addEventListener("change", update);
  field.addEventListener("keydown", scrollByKey);
}

/** Listen to what needs the languages of the parts. */
function listenForParts() {
  field.addEventListener("pointermove", (event) => showCurrent(partAtPointer(event)));
  field.addEventListener("pointerleave", () => showCurrent());
  document.addEventListener("selectionchange", () => showCurrent());
  details.addEventListener("toggle", showList);
}

async function start() {
  addExamples();
  field.value ||= examples[0].text;
  listen();
  update();
  try {
    detector = await import("./detector/language_detector_web.js");
    await detector.default();
  } catch (error) {
    current.textContent =
      "The languages can't be shown, because the detector could not be loaded. Reload the page or try another browser.";
    throw error;
  }
  analyser = new detector.Analyser();
  details.open ||= !canColour;
  listenForParts();
  update();
}

start();
