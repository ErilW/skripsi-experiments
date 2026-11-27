"""Transcribe audio with Gemini File API (gemini-3.8-flash).
Usage: python3 gemini_transcribe.py <audio.m4a> <output.txt> [label]
Reads API key from ~/.secure/gemini_api_key. Never prints the key.
Steps: upload file (multipart) -> wait ACTIVE -> generateContent transcript -> save.
"""
import sys, os, json, time, urllib.request, urllib.error, uuid, mimetypes

KEY = open(os.path.expanduser('~/.secure/gemini_api_key')).read().strip()
MODEL = 'gemini-3.8-flash'
BASE = 'https://generativelanguage.googleapis.com/v1beta'

def post_json(url, payload, tries=4):
    last = None
    for i in range(tries):
        req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            last = e
            body = e.read().decode()[:300]
            print(f'  attempt {i+1}/{tries} HTTP {e.code}: {body}', flush=True)
            if e.code in (500, 502, 503, 504):
                time.sleep(20 * (i + 1))
                continue
            raise
    raise RuntimeError(f'post_json failed after {tries} tries: {last}')

def upload_file(path):
    """Resumable upload to File API (reliable for large files). Returns file dict."""
    mime, _ = mimetypes.guess_type(path)
    mime = mime or 'audio/mpeg'
    name = os.path.basename(path)
    size = os.path.getsize(path)
    meta = json.dumps({'file': {'displayName': name}}).encode()
    # Step 1: start session (upload endpoint has /upload/ prefix)
    url = 'https://generativelanguage.googleapis.com/upload/v1beta/files?key=' + KEY
    req = urllib.request.Request(url, data=meta, method='POST', headers={
        'X-Goog-Upload-Protocol': 'resumable',
        'X-Goog-Upload-Command': 'start',
        'X-Goog-Upload-Header-Content-Length': str(size),
        'X-Goog-Upload-Header-Content-Type': mime,
        'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            upload_url = r.headers.get('X-Goog-Upload-URL')
    except urllib.error.HTTPError as e:
        raise RuntimeError('upload start failed: ' + e.read().decode()[:500])
    if not upload_url:
        raise RuntimeError('no X-Goog-Upload-URL in start response')
    # Step 2: upload bytes + finalize
    with open(path, 'rb') as f:
        data = f.read()
    req2 = urllib.request.Request(upload_url, data=data, method='PUT', headers={
        'Content-Length': str(size),
        'X-Goog-Upload-Offset': '0',
        'X-Goog-Upload-Command': 'upload, finalize'})
    try:
        with urllib.request.urlopen(req2, timeout=900) as r:
            resp = json.loads(r.read())
            if 'name' not in resp:
                print('finalize resp keys:', list(resp.keys()), flush=True)
                print(json.dumps(resp)[:1000], flush=True)
            return resp
    except urllib.error.HTTPError as e:
        raise RuntimeError('upload finalize failed: ' + e.read().decode()[:500])

def wait_active(file_name, tries=60):
    for i in range(tries):
        url = BASE + '/' + file_name + '?key=' + KEY
        with urllib.request.urlopen(url, timeout=60) as r:
            info = json.loads(r.read())
        st = info.get('state')
        if st == 'ACTIVE':
            return info
        if st == 'FAILED':
            raise RuntimeError('file processing FAILED: ' + json.dumps(info))
        time.sleep(5)
    raise RuntimeError('file never became ACTIVE: ' + file_name)

def transcribe(file_uri, mime):
    prompt = ("Transkrip rekaman ini kata-per-kata dalam Bahasa Indonesia. "
              "Ini rekaman bimbingan skripsi antara mahasiswa (Eril) dan dosen pembimbing. "
              "Tulis transkrip lengkap apa adanya, jangan diringkas, jangan ditambah penjelasan. "
              "Pisahkan pembicara bila jelas (Eril / Dosen). "
              "Tandai bagian yang tidak jelas dengan [?].")
    payload = {"contents": [{"parts": [
        {"fileData": {"mimeType": mime, "fileUri": file_uri}},
        {"text": prompt}]}]}
    url = BASE + '/models/' + MODEL + ':generateContent?key=' + KEY
    return post_json(url, payload)

def main():
    audio = sys.argv[1]
    out = sys.argv[2]
    label = sys.argv[3] if len(sys.argv) > 3 else os.path.basename(audio)
    # 4th arg (optional): reuse an already-uploaded file, "name|uri|mime"
    if len(sys.argv) > 4 and sys.argv[4]:
        fname, uri, mime = sys.argv[4].split('|')
        print(f"[{label}] reusing uploaded file {fname}", flush=True)
    else:
        print(f"[{label}] uploading {audio} ({os.path.getsize(audio)/1e6:.1f} MB)...", flush=True)
        resp = upload_file(audio)
        f = resp.get('file', resp)
        fname = f['name']
        uri = f['uri']
        mime = f.get('mimeType', 'audio/mpeg')
        print(f"[{label}] uploaded {fname}, waiting ACTIVE...", flush=True)
        wait_active(fname)
    print(f"[{label}] ACTIVE, transcribing...", flush=True)
    res = transcribe(uri, mime)
    try:
        text = res['candidates'][0]['content']['parts'][0]['text']
    except (KeyError, IndexError):
        print(json.dumps(res)[:2000])
        raise RuntimeError('no transcript text in response')
    with open(out, 'w') as fh:
        fh.write(text)
    print(f"[{label}] DONE, {len(text)} chars -> {out}", flush=True)

if __name__ == '__main__':
    main()
