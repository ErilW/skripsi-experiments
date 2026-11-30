"""Lanjutan upload: perluas grid ke 1300 baris, tulis sisa baris 1001-1213, format, verifikasi."""
import json
import subprocess
import sys

import openpyxl

XLSX = "/home/hatch/workspace/your_files/tabel_per_foto_orientasi.xlsx"
CLI = "/opt/hatch/bin/hatch_gws_cli"
SID = "1Stam_K0AsIdsClvcrfzRSsABkt1vWssCepzBzW2fssU"
URL = "https://docs.google.com/spreadsheets/d/1Stam_K0AsIdsClvcrfzRSsABkt1vWssCepzBzW2fssU/edit"
TAB = "Sheet1"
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
rows = [["" if v is None else v for v in row] for row in ws.iter_rows(values_only=True)]
print("baris dibaca:", len(rows))

# perluas grid
info = run(["sheets", "spreadsheets", "get", "--params",
            json.dumps({"spreadsheetId": SID})])
sheet_id = info["sheets"][0]["properties"]["sheetId"]
run(["sheets", "spreadsheets", "batchUpdate", "--params",
     json.dumps({"spreadsheetId": SID}),
     "--json", json.dumps({"requests": [
         {"updateSheetProperties": {
             "properties": {"sheetId": sheet_id,
                            "gridProperties": {"rowCount": 1300, "columnCount": 9}},
             "fields": "gridProperties.rowCount,gridProperties.columnCount"}}]})])
print("grid diperluas ke 1300 baris")

# tulis sisa
for start in range(1000, len(rows), BATCH):
    chunk = rows[start:start + BATCH]
    end = start + len(chunk)
    rng = f"{TAB}!A{start + 1}:I{end}"
    run(["sheets", "spreadsheets", "values", "update", "--params",
         json.dumps({"spreadsheetId": SID, "range": rng,
                     "valueInputOption": "USER_ENTERED"}),
         "--json", json.dumps({"values": chunk})])
    print(f"tertulis baris {start + 1}-{end}")

# format: freeze + tebal judul/header
fmt = {"requests": [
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
]}
run(["sheets", "spreadsheets", "batchUpdate", "--params",
     json.dumps({"spreadsheetId": SID}), "--json", json.dumps(fmt)])
print("format diterapkan")

# verifikasi
for rng in ["A1:I7", "A1153:I1156", "A1207:I1213"]:
    chk = run(["sheets", "spreadsheets", "values", "get", "--params",
               json.dumps({"spreadsheetId": SID, "range": f"{TAB}!{rng}"})])
    print(f"verifikasi {rng}: {len(chk.get('values', []))} baris")
print("SELESAI")
print("URL:", URL)
