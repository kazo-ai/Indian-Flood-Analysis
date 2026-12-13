"""Get same-track flood and dry evidence for documented Yangon flood dates."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys

import ee

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
SOURCE = HERE / "source"
sys.path.insert(0, str(WORK / "india_events_round4"))
from sar_labels import labels

EVENTS = {
    "hlegu_2023": ("Hlegu, Yangon Region", "2023-10-08", (96.00, 16.85, 96.54, 17.40), (96.258, 17.086),
                   ("2023-10-07", "2023-10-15")),
    "taikkyi_2024": ("Taikkyi, Yangon Region", "2024-07-27", (95.67, 17.04, 96.24, 17.57), (95.972, 17.298),
                     ("2024-07-24", "2024-08-02")),
    "htantabin_2026": ("Htantabin, Yangon Region", "2026-08-20", (95.63, 16.72, 96.12, 17.19), (95.855, 16.970),
                       ("2026-08-20", "2026-08-21")),
    "hlegu_sep_2026": ("Eastern Hlegu, Yangon Region", "2026-09-05", (96.22, 16.96, 96.64, 17.39), (96.442, 17.187),
                        ("2026-09-03", "2026-09-07")),
}


def boundaries():
    region = (ee.FeatureCollection("FAO/GAUL/2015/level1")
              .filter(ee.Filter.eq("ADM0_NAME", "Myanmar")).filter(ee.Filter.eq("ADM1_NAME", "Yangon")))
    assert region.size().getInfo() == 1
    basins = ee.FeatureCollection("WWF/HydroSHEDS/v1/Basins/hybas_5")
    return (ee.Image.constant(1).clip(region.geometry()).rename("in_yangon")
            .addBands(basins.reduceToImage(["HYBAS_ID"], ee.Reducer.first()).rename("subbasin"))
            .addBands(basins.reduceToImage(["MAIN_BAS"], ee.Reducer.first()).rename("main_basin")))


if __name__ == "__main__":
    SOURCE.mkdir(exist_ok=True)
    ee.Initialize(project="flood-20-25-india")
    ee.data.setDeadline(180_000)
    background = boundaries()
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = {pool.submit(labels, event, spec[:4], background, directory=SOURCE, window=spec[4],
                             boundary_band="in_yangon"): event for event, spec in EVENTS.items()}
        for future in as_completed(tasks):
            try:
                future.result()
            except ee.EEException as error:
                print(f"{tasks[future]}: {error}", flush=True)
