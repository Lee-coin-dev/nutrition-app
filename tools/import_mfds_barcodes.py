"""식약처 바코드연계제품정보(C005) CSV → data/mfds_barcodes.sqlite

실행: python tools/import_mfds_barcodes.py [CSV 경로]
원본 CSV(57MB)는 저장소에 넣지 않는다. 새 CSV를 받으면 이 스크립트를 다시 실행한다.
한 바코드에 여러 제품이 있으면 생산·영업 중인 것, 그다음 최근에 보고된 것을 고른다.
"""
from __future__ import annotations

import csv
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = ROOT.parent / "MFDS_Korea_Barcode_DB.csv"
OUT = ROOT / "data" / "mfds_barcodes.sqlite"


def convert(src: Path, out: Path) -> int:
    best: dict[int, tuple] = {}
    with open(src, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            code = r["BAR_CD"].strip()
            if not (code.isascii() and code.isdigit() and 8 <= len(code) <= 14 and int(code)):
                continue
            rank = (not r["END_DT"].strip() and not r["CLSBIZ_DT"].strip(), r["PRMS_DT"].strip())
            row = (rank, r["PRDLST_NM"].strip(), r["BSSH_NM"].strip(), r["PRDLST_DCNM"].strip(), r["PRDLST_REPORT_NO"].strip())
            if int(code) not in best or rank > best[int(code)][0]:
                best[int(code)] = row
    tmp = out.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    # 숫자로 저장하면 UPC-A 12자리와 앞에 0이 붙은 EAN-13이 같은 번호가 된다
    con.execute("CREATE TABLE product (barcode INTEGER PRIMARY KEY, name TEXT, maker TEXT, category TEXT, report_no TEXT)")
    con.executemany("INSERT INTO product VALUES (?,?,?,?,?)", ((k, *v[1:]) for k, v in sorted(best.items())))
    con.commit()
    con.execute("VACUUM")
    con.close()
    tmp.replace(out)
    return len(best)


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    print(f"{convert(src, OUT):,}개 바코드 → {OUT} ({OUT.stat().st_size / 1e6:.1f}MB)")
