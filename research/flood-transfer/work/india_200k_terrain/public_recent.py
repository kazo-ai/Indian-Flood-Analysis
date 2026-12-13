"""Retrieve public Sentinel-1 imagery for additional documented flood reaches."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys

import ee

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
OUT = HERE / "source"
sys.path.insert(0, str(WORK / "india_events_round4"))
from sar_labels import basin_background, labels

# Search documented flood dates and map windows.
EVENTS = {
    "imphal_2024": (("Imphal–Thoubal, Manipur", "2024-06-03", (93.73, 24.45, 94.18, 24.98), (93.96, 24.72)),
                    ("2024-06-02", "2024-06-05"),
                    "https://ndem.nrsc.gov.in/documents/Disaster_Document/2024/MN/mnflood50dsc03062024_0600hrs/mnflood50dsc03062024_0600hrs_report.pdf"),
    "manu_2024": (("Manu–Dhalai, Tripura", "2024-08-23", (91.75, 23.66, 92.18, 24.34), (91.97, 24.03)),
                  ("2024-08-21", "2024-08-26"),
                  "https://ndem.nrsc.gov.in/documents/Disaster_Document/2024/TR/trflood50dsc23082024_1800hrs/trflood50dsc23082024_1800hrs_map.pdf"),
    "mahad_2021": (("Savitri–Mahad, Maharashtra", "2021-07-22", (73.21, 17.85, 73.64, 18.29), (73.42, 18.08)),
                   ("2021-07-22", "2021-07-24"), "https://eartharxiv.org/repository/view/15872/"),
    "krishnai_2024": (("Krishnai–Goalpara, Assam", "2024-06-20", (90.43, 25.81, 90.92, 26.21), (90.70, 26.02)),
                      ("2024-06-19", "2024-06-23"),
                      "https://sandrp.in/2024/10/16/sw-monsoon-2024-rivers-crossing-highest-flood-levels/"),
}


def main():
    OUT.mkdir(exist_ok=True)
    ee.Initialize(project="flood-20-25-india")
    ee.data.setDeadline(120_000)
    boundaries = basin_background()
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {pool.submit(labels, name, spec, boundaries, directory=OUT, window=window): name
                for name, (spec, window, _) in EVENTS.items()}
        for job in as_completed(jobs):
            try:
                job.result()
            except (ee.EEException, OSError) as exc:
                print(jobs[job], type(exc).__name__, str(exc).splitlines()[0][:300], flush=True)


if __name__ == "__main__":
    main()
