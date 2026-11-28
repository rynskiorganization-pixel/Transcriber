// Google Drive upload for Meeting Transcriber.
// Uses Google Identity Services (sign-in popup) with the drive.file scope:
// the app can only see and change the files and folders it creates itself.

const SCOPE = 'https://www.googleapis.com/auth/drive.file';
const ROOT_NAME = 'Meeting Transcriber';
const API = 'https://www.googleapis.com/drive/v3/files';
const UPLOAD = 'https://www.googleapis.com/upload/drive/v3/files';
const FOLDER = 'application/vnd.google-apps.folder';

function lsGet(k) { try { return localStorage.getItem(k); } catch { return null; } }
function lsSet(k, v) { try { v == null ? localStorage.removeItem(k) : localStorage.setItem(k, v); } catch {} }

// ---------- sign-in ----------
let gisP = null;
export function gisReady() { return !!globalThis.google?.accounts?.oauth2; }
export function loadGIS() {
  if (gisReady()) return Promise.resolve();
  gisP ??= new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = 'https://accounts.google.com/gsi/client';
    s.async = true;
    s.onload = () => resolve();
    s.onerror = () => { gisP = null; s.remove(); reject(new Error('Could not load Google sign-in (are you offline?)')); };
    document.head.appendChild(s);
  });
  return gisP;
}

function getTok() { try { return JSON.parse(lsGet('mt.gtoken')) || null; } catch { return null; } }
export function clearToken() { lsSet('mt.gtoken', null); }
export function tokenValid(minSeconds = 0) {
  const t = getTok();
  return !!(t && t.access_token && t.exp - Date.now() > minSeconds * 1000);
}
export function currentToken() { return tokenValid(30) ? getTok().access_token : null; }

// Must be called directly from a tap (browsers block sign-in popups otherwise).
export function requestToken(clientId, { consent = false } = {}) {
  if (!gisReady()) return Promise.reject(new Error('Google sign-in is still loading — tap again in a moment.'));
  return new Promise((resolve, reject) => {
    const tc = google.accounts.oauth2.initTokenClient({
      client_id: clientId,
      scope: SCOPE,
      callback: (r) => {
        if (r.error) return reject(new Error(r.error_description || r.error));
        if (google.accounts.oauth2.hasGrantedAllScopes && !google.accounts.oauth2.hasGrantedAllScopes(r, SCOPE)) {
          return reject(new Error('Drive access was not ticked. Connect again and allow access to Google Drive.'));
        }
        const exp = Date.now() + (Number(r.expires_in) || 3600) * 1000 - 60000;
        lsSet('mt.gtoken', JSON.stringify({ access_token: r.access_token, exp }));
        resolve(r.access_token);
      },
      error_callback: (e) => reject(new Error(
        e?.type === 'popup_closed' ? 'Google sign-in window was closed.'
          : e?.type === 'popup_failed_to_open' ? 'The sign-in window was blocked. Tap Connect again.'
          : (e?.message || e?.type || 'Google sign-in failed.'))),
    });
    tc.requestAccessToken({ prompt: consent ? 'consent' : '' });
  });
}

// ---------- Drive API ----------
async function api(token, url, opts = {}) {
  const r = await fetch(url, { ...opts, headers: { Authorization: 'Bearer ' + token, ...(opts.headers || {}) } });
  if (r.status === 401) { clearToken(); throw Object.assign(new Error('Google sign-in expired.'), { auth: true }); }
  if (!r.ok) {
    let m = r.status + ' ' + r.statusText;
    try { m = (await r.json()).error.message || m; } catch {}
    throw Object.assign(new Error('Google Drive: ' + m), { status: r.status });
  }
  return r;
}

async function isLiveFolder(token, id) {
  try {
    const j = await (await api(token, `${API}/${id}?fields=id,trashed`)).json();
    return !j.trashed;
  } catch (e) {
    if (e.auth) throw e;
    return false;
  }
}

async function createFolder(token, name, parent) {
  const body = { name, mimeType: FOLDER, ...(parent ? { parents: [parent] } : {}) };
  const r = await api(token, `${API}?fields=id`, {
    method: 'POST', headers: { 'content-type': 'application/json; charset=UTF-8' }, body: JSON.stringify(body),
  });
  return (await r.json()).id;
}

async function ensureRoot(token) {
  const saved = lsGet('mt.driveRoot');
  if (saved && (await isLiveFolder(token, saved))) return saved;
  const q = encodeURIComponent(`name='${ROOT_NAME}' and mimeType='${FOLDER}' and trashed=false`);
  const j = await (await api(token, `${API}?q=${q}&fields=files(id)&spaces=drive`)).json();
  const id = j.files?.[0]?.id || (await createFolder(token, ROOT_NAME, null));
  lsSet('mt.driveRoot', id);
  return id;
}

async function uploadMultipart(token, meta, blob) {
  const boundary = 'mt' + Math.random().toString(36).slice(2);
  const type = blob.type || 'application/octet-stream';
  const body = new Blob([
    `--${boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n${JSON.stringify(meta)}\r\n`,
    `--${boundary}\r\nContent-Type: ${type}\r\n\r\n`, blob, `\r\n--${boundary}--`,
  ]);
  const r = await api(token, `${UPLOAD}?uploadType=multipart&fields=id`, {
    method: 'POST', headers: { 'content-type': `multipart/related; boundary=${boundary}` }, body,
  });
  return (await r.json()).id;
}

async function uploadNew(token, name, blob, parent) {
  const meta = { name, parents: [parent] };
  if (blob.size <= 4 * 1024 * 1024) return uploadMultipart(token, meta, blob);
  // Large files (audio): resumable upload, so a big recording isn't sent in one fragile request.
  const type = blob.type || 'application/octet-stream';
  const r = await api(token, `${UPLOAD}?uploadType=resumable&fields=id`, {
    method: 'POST',
    headers: { 'content-type': 'application/json; charset=UTF-8', 'X-Upload-Content-Type': type, 'X-Upload-Content-Length': String(blob.size) },
    body: JSON.stringify(meta),
  });
  const loc = r.headers.get('Location');
  if (!loc) return uploadMultipart(token, meta, blob);
  const up = await fetch(loc, { method: 'PUT', headers: { 'content-type': type }, body: blob });
  if (!up.ok) throw new Error('Google Drive upload failed (' + up.status + ')');
  return (await up.json()).id;
}

async function updateContent(token, id, blob) {
  await api(token, `${UPLOAD}/${id}?uploadType=media&fields=id`, {
    method: 'PATCH', headers: { 'content-type': blob.type || 'application/octet-stream' }, body: blob,
  });
  return id;
}

// Upload or update one meeting's files in "Meeting Transcriber/<folderName>/".
// files: [{ key, name, blob }]. ids: what was uploaded before ({ folder, <key>: fileId }).
// Returns the updated ids. Files whose ids exist are overwritten in place.
export async function syncFiles(token, folderName, files, ids = {}) {
  const out = { ...ids };
  if (!out.folder || !(await isLiveFolder(token, out.folder))) {
    const root = await ensureRoot(token);
    out.folder = await createFolder(token, folderName, root);
    for (const f of files) delete out[f.key]; // folder is new: re-create every file
  }
  for (const f of files) {
    if (out[f.key]) {
      try { await updateContent(token, out[f.key], f.blob); continue; }
      catch (e) { if (e.auth || (e.status !== 404 && e.status !== 403)) throw e; }
    }
    out[f.key] = await uploadNew(token, f.name, f.blob, out.folder);
  }
  return out;
}

export function folderLink(id) { return id ? `https://drive.google.com/drive/folders/${id}` : ''; }
