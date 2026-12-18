/**
 * content_script.js
 * Extracts visible text from webpage, sends to Flask backend,
 * highlights flagged text directly on the page.
 *
 * YouTube-aware: targets yt-formatted-string and ytd-comment-renderer
 * in addition to generic page elements.
 */

// Guard against re-injection — executeScript can run this file more than once
// on the same page (e.g. user clicks Scan twice). const declarations throw on
// re-declaration, so we bail out early if already loaded.
if (typeof window._hatelensLoaded === "undefined") {
window._hatelensLoaded = true;

// Color per category
const LABEL_STYLES = {
  hate_speech:    { bg: "rgba(239,68,68,0.3)",    border: "#ef4444", title: "Hate Speech" },
  abusive:        { bg: "rgba(249,115,22,0.3)",    border: "#f97316", title: "Abusive" },
  threatening:    { bg: "rgba(234,179,8,0.35)",    border: "#eab308", title: "Threatening" },
  sarcastic_hate: { bg: "rgba(168,85,247,0.3)",    border: "#a855f7", title: "Sarcastic Hate" },
  neutral:        { bg: "rgba(34,197,94,0.1)",      border: "#22c55e", title: "Neutral" }
};

// Tags that likely contain user-generated content (comments, posts, text)
const CONTENT_TAGS = ["p", "span", "div", "li", "blockquote", "article", "td", "h3", "h4"];

// Tags to never enter
const SKIP_TAGS = new Set([
  "script", "style", "noscript", "meta", "link", "head",
  "svg", "canvas", "code", "pre", "input", "textarea",
  "select", "button", "nav", "footer", "header"
]);

// Detect YouTube
function isYouTube() {
  return window.location.hostname.includes("youtube.com");
}

// Skip text that looks like UI chrome — timestamps, counts, single words, URLs
function isUIText(text) {
  if (text.length < 15) return true;                          // too short to be a comment
  if (/^https?:\/\//.test(text)) return true;                 // URL
  if (/^\d[\d,.\s]*[KMBkmb]?$/.test(text)) return true;      // pure number
  if (/^\d+\s*(min|hour|day|week|month|year)s?\s*ago$/i.test(text)) return true; // timestamp
  if (/^(like|reply|share|report|follow|subscribe|save|edit|delete|more|see more|load more|home|about|menu|close|cancel|ok|sign in|log in|sign up)$/i.test(text)) return true;
  if (/^\d+\s*(likes?|comments?|views?|shares?|replies?|retweets?)$/i.test(text)) return true;
  return false;
}


/**
 * Extract YouTube comments specifically.
 * YouTube uses custom elements: ytd-comment-renderer contains
 * #content-text which is a yt-formatted-string.
 */
function extractYouTubeComments() {
  const results = [];
  const seen = new Set();

  // Primary: ytd-comment-renderer > #content > #content-text
  const commentRenderers = document.querySelectorAll("ytd-comment-renderer, ytd-comment-thread-renderer");

  for (const renderer of commentRenderers) {
    // The comment text lives in #content-text inside the renderer
    const contentText = renderer.querySelector("#content-text, yt-formatted-string#content-text");
    if (!contentText) continue;

    const text = (contentText.innerText || contentText.textContent || "").trim();
    if (!text || text.length < 15 || seen.has(text)) continue;
    if (isUIText(text)) continue;

    seen.add(text);
    results.push({ text, element: contentText });

    if (results.length >= 50) break;
  }

  // Fallback: grab any yt-formatted-string that looks like comment text
  if (results.length === 0) {
    const ytStrings = document.querySelectorAll("yt-formatted-string#content-text, yt-formatted-string.ytd-comment-renderer");
    for (const el of ytStrings) {
      const text = (el.innerText || el.textContent || "").trim();
      if (!text || text.length < 15 || seen.has(text)) continue;
      if (isUIText(text)) continue;
      seen.add(text);
      results.push({ text, element: el });
      if (results.length >= 50) break;
    }
  }

  // Second fallback: any yt-formatted-string on the page
  if (results.length === 0) {
    const allYt = document.querySelectorAll("yt-formatted-string");
    for (const el of allYt) {
      const text = (el.innerText || el.textContent || "").trim();
      if (!text || text.length < 15 || seen.has(text)) continue;
      if (isUIText(text)) continue;

      // Skip video title/description area heuristically
      const parentId = el.id || "";
      const parentClass = el.className || "";
      if (parentId === "title" || parentClass.includes("title")) continue;

      seen.add(text);
      results.push({ text, element: el });
      if (results.length >= 50) break;
    }
  }

  return results;
}


/**
 * Extract all meaningful text elements from the page (generic, non-YouTube).
 * Returns array of { text, element } — element is the DOM node to highlight.
 */
function extractTextElements() {
  // Use YouTube-specific extraction if on YouTube
  if (isYouTube()) {
    const ytResults = extractYouTubeComments();
    if (ytResults.length > 0) return ytResults;
    // If no comments found (page not scrolled to comments), fall through
    // to generic extraction so we at least try
  }

  const results = [];
  const seen = new Set();

  const allElements = document.body.querySelectorAll(CONTENT_TAGS.join(","));

  for (const el of allElements) {
    // Skip hidden
    const style = window.getComputedStyle(el);
    if (style.display === "none" || style.visibility === "hidden") continue;

    // Skip if inside a skip tag
    let parent = el.parentElement;
    let skipIt = false;
    while (parent && parent !== document.body) {
      if (SKIP_TAGS.has(parent.tagName.toLowerCase())) { skipIt = true; break; }
      parent = parent.parentElement;
    }
    if (skipIt) continue;

    // Get direct text content (not nested children's text)
    const directText = Array.from(el.childNodes)
      .filter(n => n.nodeType === Node.TEXT_NODE)
      .map(n => n.textContent.trim())
      .join(" ")
      .trim();

    if (directText.length < 15) continue;
    if (isUIText(directText)) continue;
    if (seen.has(directText)) continue;

    seen.add(directText);
    results.push({ text: directText, element: el });

    if (results.length >= 50) break;
  }

  // If direct text extraction found nothing useful, fall back to full innerText
  if (results.length === 0) {
    for (const el of allElements) {
      const text = el.innerText?.trim() || "";
      if (text.length < 15 || isUIText(text) || seen.has(text)) continue;
      seen.add(text);
      results.push({ text, element: el });
      if (results.length >= 50) break;
    }
  }

  return results;
}


/**
 * Apply color highlight to a DOM element based on its label.
 */
function highlightElement(el, label, reason, confidence) {
  const style = LABEL_STYLES[label];
  if (!style || label === "neutral") return;  // never highlight neutral

  el.style.backgroundColor = style.bg;
  el.style.outline = `2px solid ${style.border}`;
  el.style.borderRadius = "4px";
  el.style.cursor = "help";
  el.dataset.hatelensLabel = label;
  el.title = `HateLens: ${style.title} (${Math.round(confidence * 100)}%)\n${reason}`;
}


/**
 * Remove all highlights.
 */
function clearHighlights() {
  document.querySelectorAll("[data-hatelens-label]").forEach(el => {
    el.style.backgroundColor = "";
    el.style.outline = "";
    el.style.borderRadius = "";
    el.style.cursor = "";
    el.title = "";
    delete el.dataset.hatelensLabel;
  });
}


/**
 * Main scan: extract text elements and return them to the popup.
 * The popup handles the backend call and sends results back via "highlight".
 */
function extractForPopup() {
  const items = extractTextElements();

  if (items.length === 0) {
    const hint = isYouTube()
      ? "No YouTube comments found. Scroll down past the video to load the comments section, then scan again."
      : "No text found on this page. Try scrolling down to load content first.";
    return { error: hint };
  }

  const texts = items.map(i => i.text);
  console.log(`HateLens: extracted ${texts.length} items (YouTube=${isYouTube()})`, texts);

  // Store items so we can highlight them when results come back
  window._hatelensItems = items;

  return { texts };
}


// Message listener
chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.action === "extract") {
    sendResponse(extractForPopup());
  }

  if (message.action === "highlight") {
    const results = message.results || [];
    const items   = window._hatelensItems || [];
    results.forEach((result, i) => {
      if (items[i]) {
        highlightElement(items[i].element, result.label, result.reason, result.confidence);
      }
    });
    sendResponse({ done: true });
  }

  if (message.action === "clear") {
    clearHighlights();
    sendResponse({ done: true });
  }
});

} // end of _hatelensLoaded guard
