/**
 * background.js — Service Worker
 *
 * The backend fetch is now done directly from popup.js, which is not
 * subject to the HTTPS mixed-content restriction that affects content scripts.
 * This file is kept because Manifest V3 requires a service_worker entry,
 * but it has no active role in the scan flow.
 */
