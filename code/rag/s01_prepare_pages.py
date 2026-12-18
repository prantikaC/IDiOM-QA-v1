"""Step 1: render every OM PDF page to PNG and write work/pages.jsonl.

Each page record: pid ("<om>#p<n>"), om, institute, pdf, page (1-based), issue_date, png (path relative to WORK).
Issue dates come from the v7 annotation tool's data (the authoritative OM dates), except that OMs with no
printed or stamped date of issue on the PDF (listed with reasons in om_date_blank.json: dates taken from an
announced event, a file-name upload stamp or a website posting date) get a blank issue date. Blank-dated OMs
are always retrievable under the date filter.
"""
import json
import re
import sys

import fitz  # PyMuPDF

import config as C


def om_dates():
    h = C.TOOL_HTML.read_text(encoding="utf-8")
    D = json.loads(re.search(r"const D=(\[.*?\]);\n", h, re.S).group(1))
    dates, pdfs = {}, {}
    for d in D:
        for name, pdf, date in d["oms"]:
            dates[name] = date or ""
            pdfs[name] = pdf
    return dates, pdfs


def main():
    dates, pdfs = om_dates()
    blank = json.load(open(C.ROOT / "om_date_blank.json"))
    for om in blank:
        dates[om] = ""
    C.PAGE_IMG_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for om in sorted(pdfs):
        path = C.PDF_ROOT / pdfs[om]
        if not path.exists():
            sys.exit(f"missing PDF: {path}")
        inst = pdfs[om].split("/")[1]
        doc = fitz.open(path)
        for i, pg in enumerate(doc, 1):
            rel = f"page_images/{inst}/{om}__p{i:02d}.png"
            out = C.WORK / rel
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                pg.get_pixmap(dpi=C.RENDER_DPI).save(out)
            rows.append(dict(pid=f"{om}#p{i}", om=om, institute=inst, pdf=pdfs[om], page=i,
                             issue_date=dates[om], png=rel))
    with open(C.PAGES, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(pdfs)} OMs, {len(rows)} pages -> {C.PAGES}")


if __name__ == "__main__":
    main()
