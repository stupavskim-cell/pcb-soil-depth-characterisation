from pathlib import Path
import os
from openpyxl import load_workbook
WORK = Path(os.environ.get("PCB_WORKDIR", "run")).resolve()
WORK.mkdir(parents=True, exist_ok=True)
def load_input():
    source=Path(os.environ["PCB_INPUT"]).resolve()
    sheet=load_workbook(source,read_only=True,data_only=True).worksheets[0]
    return [list(row) for row in sheet.iter_rows(min_row=1,max_row=192,min_col=1,max_col=14,values_only=True)]
def load_book():
    return load_workbook(Path(os.environ["PCB_INPUT"]).resolve(),read_only=True,data_only=True)
