"""Indian city events and public satellite coverage checks."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys

import ee

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "india_e_urban_hydrology"
sys.path.insert(0, str(PREVIOUS))
from urban_sources import PROJECT, SATELLITES, scene_search

SOURCE = HERE / "source"
SAMPLES = HERE / "samples"
EVENTS = {
    "chennai_2023_checked": ("Chennai", (80.10, 12.93, 80.32, 13.19), "2023-12-04", "2023-12-10"),
    "delhi_2023_checked": ("Delhi", (77.11, 28.48, 77.32, 28.79), "2023-07-12", "2023-07-17"),
    "patna_2019_checked": ("Patna", (85.04, 25.54, 85.26, 25.66), "2019-09-29", "2019-10-05"),
    "ahmedabad_2024_checked": ("Ahmedabad", (72.46, 22.91, 72.72, 23.16), "2024-08-27", "2024-09-01"),
    "nagpur_2023_checked": ("Nagpur", (79.00, 21.08, 79.16, 21.21), "2023-09-23", "2023-09-27"),
}
PEAK_DAYS = {"delhi_2023_checked": "2023-07-13", "patna_2019_checked": "2019-09-30",
             "ahmedabad_2024_checked": "2024-08-28", "nagpur_2023_checked": "2023-09-23"}
REPORTS = {
    "chennai_2023_checked": "https://ndem.nrsc.gov.in/documents/Disaster_Document/2023/TN/tncyclone50dsc07122023_0600hrs/tncyclone50dsc07122023_0600hrs_map.pdf",
    "delhi_2023_checked": "https://ndrf.nrsc.gov.in/documents/Disaster_Document/2023/DL/dlflood50dsc13072023_0600hrs/dlflood50dsc13072023_0600hrs_map.pdf",
    "patna_2019_checked": "https://www.iirs.gov.in/iirs/sites/default/files/upload/document/flds_bihar_sep_oct_2019.pdf",
    "ahmedabad_2024_checked": "https://ndem.nrsc.gov.in/documents/Disaster_Document/2024/GJ/gjflood50dsc28082024/gjflood50dsc28082024_vap1.pdf#page=3",
    "nagpur_2023_checked": "https://www.nature.com/articles/s41598-025-86801-6",
}


if __name__ == "__main__":
    ee.Initialize(project=PROJECT)
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = [pool.submit(scene_search, event, spec, kind, definition)
                for event, spec in EVENTS.items() for kind, definition in SATELLITES.items()]
        records = [job.result() for job in jobs]
    (SOURCE / "available_scenes.json").write_text(json.dumps(records, indent=2) + "\n")
