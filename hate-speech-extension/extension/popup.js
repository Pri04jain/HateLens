/**
 * popup.js
 * Flow:
 *   1. Inject content_script.js into the active tab
 *   2. Send "extract" message → content script returns raw text array
 *   3. Popup fetches http://localhost:5001/analyze directly (no background worker needed)
 *   4. Send "highlight" message with results → content script highlights the page
 */

const BACKEND = "http://localhost:5001/analyze";

const scanBtn    = document.getElementById("scan-btn");
const statusEl   = document.getElementById("status");
const errorEl    = document.getElementById("error-msg");
const summaryEl  = document.getElementById("summary");
const clearBtn   = document.getElementById("clear-btn");
const totalLine  = document.getElementById("total-line");
const degradedEl = document.getElementById("degraded-notice");

const COUNTS = ["hate_speech", "abusive", "threatening", "sarcastic_hate", "neutral"];

function setStatus(msg)  { statusEl.textContent  = msg; }
function setError(msg)   { errorEl.textContent   = msg; }
function clearError()    { errorEl.textContent   = "";  }

function showSummary(summary, degraded) {
  summaryEl.style.display  = "block";
  degradedEl.style.display = degraded ? "block" : "none";

  COUNTS.forEach(key => {
    const el = document.getElementById(`count-${key}`);
    if (el) el.textContent = summary[key] ?? 0;
  });

  const flagged = (summary.hate_speech   || 0)
                + (summary.abusive       || 0)
                + (summary.threatening   || 0)
                + (summary.sarcastic_hate|| 0);

  totalLine.textContent = `${flagged} flagged out of ${summary.total || 0} scanned`;
}

async function injectContentScript(tabId) {
  try {
    await chrome.scripting.executeScript({
      target: { tabId },
      files:  ["content_script.js"]
    });
  } catch (e) {
    // Already injected — fine to ignore
  }
}

function sendMessage(tabId, msg) {
  return new Promise((resolve) => {
    chrome.tabs.sendMessage(tabId, msg, (response) => {
      if (chrome.runtime.lastError) resolve(null);
      else resolve(response);
    });
  });
}

// ── Scan ─────────────────────────────────────────────────────────────────────

scanBtn.addEventListener("click", async () => {
  clearError();
  scanBtn.disabled    = true;
  scanBtn.textContent = "Scanning…";
  setStatus("Extracting text from page…");

  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });

  // 1. Inject content script
  await injectContentScript(tab.id);

  // 2. Ask content script to extract text (no backend call from content script)
  const extracted = await sendMessage(tab.id, { action: "extract" });

  if (!extracted) {
    setError("Could not connect to page. Try refreshing.");
    setStatus("");
    scanBtn.disabled    = false;
    scanBtn.textContent = "Scan This Page";
    return;
  }

  if (extracted.error) {
    setError(extracted.error);
    setStatus("");
    scanBtn.disabled    = false;
    scanBtn.textContent = "Scan This Page";
    return;
  }

  const texts = extracted.texts || [];
  if (texts.length === 0) {
    setError("No text found on this page.");
    setStatus("");
    scanBtn.disabled    = false;
    scanBtn.textContent = "Scan This Page";
    return;
  }

  setStatus(`Analyzing ${texts.length} items…`);

  // 3. Popup calls backend directly — no background worker, no mixed-content issue
  //    (popup pages are not subject to the HTTPS mixed-content restriction)
  let data;
  try {
    const res = await fetch(BACKEND, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ texts }),
    });
    if (!res.ok) throw new Error(`Backend error ${res.status}`);
    data = await res.json();
  } catch (e) {
    setError("Cannot reach backend at localhost:5001 — is Flask running?");
    setStatus("");
    scanBtn.disabled    = false;
    scanBtn.textContent = "Scan This Page";
    return;
  }

  // 4. Send results back to content script to highlight the page
  await sendMessage(tab.id, { action: "highlight", results: data.results });

  scanBtn.disabled    = false;
  scanBtn.textContent = "Scan This Page";
  setStatus("Done.");
  showSummary(data.summary, data.degraded_mode);
});

// ── Clear ─────────────────────────────────────────────────────────────────────

clearBtn.addEventListener("click", async () => {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  await injectContentScript(tab.id);
  await sendMessage(tab.id, { action: "clear" });
  summaryEl.style.display  = "none";
  degradedEl.style.display = "none";
  setStatus("");
  clearError();
  scanBtn.textContent = "Scan This Page";
});
