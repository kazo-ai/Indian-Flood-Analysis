"""Prepare the 10 February São Paulo event from dated Civil Defense reports."""
import json

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt

from run_external import POINTS, SOURCE, digest


def prepare():
    reports = SOURCE / "sao_paulo_civil_defense.csv"
    archive = SOURCE / "sao_paulo_2020.npz"
    receipt = json.loads(archive.with_suffix(".json").read_text())
    source = pd.read_csv(reports)
    hits = source.loc[source.data.str.replace("/", "-", regex=False).eq("2020-02-10")].copy()
    assert len(hits) == 215 and hits.ocorrencia.isin(["INUNDACAO", "ALAGAMENTO"]).all()
    hits["lon"], hits["lat"] = Transformer.from_crs(31983, 4326, always_xy=True).transform(hits.X, hits.Y)
    dx, _, west, _, dy, north = receipt["transform"]
    hits["source_col"] = np.floor((hits.lon - west) / dx).astype(int)
    hits["source_row"] = np.floor((hits.lat - north) / dy).astype(int)
    height, width = receipt["shape"]
    hits = hits.loc[hits.source_row.between(0, height - 1) & hits.source_col.between(0, width - 1)]
    hits = hits.drop_duplicates(["source_row", "source_col"]).reset_index(drop=True)
    with np.load(archive) as grid:
        dry = (grid["in_study_country"] == 1) & (grid["valid_fraction"] >= .8) & (grid["dry_fraction"] >= .8)
        flood_or_uncertain = grid["new_water_fraction"] >= .25

    # Class 1 retains the reported coordinates. Match class 0 to nearby radar-stable land.
    ix = hits.source_row.to_numpy(), hits.source_col.to_numpy()
    reported = np.zeros((height, width), dtype=bool)
    reported[ix] = True
    distance = distance_transform_edt(~reported)
    safe = dry & ~flood_or_uncertain & (distance >= 5) & (distance <= 40)
    candidates = np.flatnonzero(safe)
    assert len(hits) >= 100 and len(candidates) >= len(hits)
    rng = np.random.default_rng(42)
    row, col = np.unravel_index(rng.choice(candidates, len(hits), replace=False), safe.shape)
    controls = pd.DataFrame(dict(lon=west + (col + .5) * dx, lat=north + (row + .5) * dy,
                                 source_row=row, source_col=col, flood=0, report_id=""))
    points = pd.concat([controls, hits.assign(flood=1, report_id=hits["name"])[controls.columns]], ignore_index=True)
    points = points.sort_values(["source_row", "source_col"]).reset_index(drop=True)
    points.index.name = "rid"
    assert not points.duplicated(["source_row", "source_col"]).any()
    out = POINTS / "sao_paulo_labels.csv"
    points.to_csv(out)
    result = dict(site="sao_paulo", reference="São Paulo Civil Defense, 10 February 2020 flood",
                  observation_date="2020-02-10", dataset="GeoSampa Civil Defense reports and Sentinel-1 controls",
                  coordinate_file_sha256=digest(out), source_file=reports.name, source_sha256=digest(reports),
                  dry_source_file=archive.name, dry_source_sha256=digest(archive),
                  flood=len(hits), non_flood=len(controls), available_controls=len(candidates),
                  nominal_scale_m=100, control_distance_m_nominal=[500, 4000], seed=42,
                  notes="New event sample in the study's metro region. Dated municipal field reports plus nearby stable-land SAR observations from the same day.")
    out.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"São Paulo: {len(hits)} distinct dated reports and {len(controls)} nearby dry controls.", flush=True)


if __name__ == "__main__":
    prepare()
