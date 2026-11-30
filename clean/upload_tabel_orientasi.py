"""Upload tabel_per_foto_orientasi.xlsx ke Google Sheets (online).
Membaca .xlsx lalu membuat spreadsheet baru dan menulis isinya per batch.
"""
import json
import subprocess
import sys

import openpyxl

XLSX = "/home/hatch/workspace/your_files/tabel_per_foto_orientasi.xlsx"
CLI = "/opt/hatch/bin/hatch_gws_cli"
TITLE = "Tabel per foto - orientasi"
BATCH = 200


def run(args):
    r = subprocess.run([CLI] + args, capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        print("GAGAL:", " ".join(args[:4]), r.stderr[:500], file=sys.stderr)
        sys.exit(1)
    try:
        return json.loads(r.stdout)
    except json.JSONDecodeError:
        print("Output bukan JSON:", r.stdout[:300], file=sys.stderr)
        sys.exit(1)


wb = openpyxl.load_workbook(XLSX, read_only=True, data_only=True)
ws = wb.active
rows = []
for row in ws.iter_rows(values_only=True):
    rows.append(["" if v is None else v for v in row])
print("baris dibaca:", len(rows), "kolom:", len(rows[0]))

created = run(["sheets", "spreadsheets", "create", "--json",
               json.dumps({"properties": {"title": TITLE}})])
sid = created["spreadsheetId"]
url = created.get("spreadsheetUrl", "")
tab = created["sheets"][0]["properties"]["title"]
print("spreadsheetId:", sid)
print("tab:", tab)
print("url:", url)

# tulis per batch
for start in range(0, len(rows), BATCH):
    chunk = rows[start:start + BATCH]
    end = start + len(chunk)
    rng = f"{tab}!A{start + 1}:I{end}"
    run(["sheets", "spreadsheets", "values", "update", "--params",
         json.dumps({"spreadsheetId": sid, "range": rng,
                     "valueInputOption": "USER_ENTERED"}),
         "--json", json.dumps({"values": chunk})])
    print(f"tertulis baris {start + 1}-{end}")

# format: freeze di bawah header Tabel 1 (baris 6) + tebalkan baris judul/header
sheet_id = created["sheets"][0]["properties"]["sheetId"]
fmt = {
    "requests": [
        {"updateSheetProperties": {
            "properties": {"sheetId": sheet_id,
                           "gridProperties": {"frozenRowCount": 6}},
            "fields": "gridProperties.frozenRowCount"}},
        {"repeatCell": {
            "range": {"sheetId": sheet_id, "startRowIndex": 0, "endRowIndex": 1},
            "cell": {"userEnteredFormat": {"textFormat": {"bold": True}}},
            "fields": "userEnteredFormat.textFormat.bold"}},
        {"repeatCell": {
            "range": {"sheetId": sheet_id, "startRowIndex": 4, "endRowIndex": 6},
            "cell": {"userEnteredFormat": {"textFormat": {"bold": True}}},
            "fields": "userEnteredFormat.textFormat.bold"}},
        {"repeatCell": {
            "range": {"sheetId": sheet_id, "startRowIndex": 1152, "endRowIndex": 1155},
            "cell": {"userEnteredFormat": {"textFormat": {"bold": True}}},
            "fields": "userEnteredFormat.textFormat.bold"}},
        {"repeatCell": {
            "range": {"sheetId": sheet_id, "startRowIndex": 1206, "endRowIndex": 1207},
            "cell": {"userEnteredFormat": {"textFormat": {"bold": True}}},
            "fields": "userEnteredFormat.textFormat.bold"}},
    ]
}
run(["sheets", "spreadsheets", "batchUpdate", "--params",
     json.dumps({"spreadsheetId": sid}), "--json", json.dumps(fmt)])
print("format diterapkan")

# verifikasi baca balik
check = run(["sheets", "spreadsheets", "values", "get", "--params",
             json.dumps({"spreadsheetId": sid, "range": f"{tab}!A1:I7"})])
print("verifikasi A1:I7 baris:", len(check.get("values", [])))
check2 = run(["sheets", "spreadsheets", "values", "get", "--params",
              json.dumps({"spreadsheetId": sid, "range": f"{tab}!A1153:I1156"})])
print("verifikasi A1153:I1156 baris:", len(check2.get("values", [])))
print("SELESAI")
print("URL:", url)
print("ID:", sid)
