"""Shrink the Kerala district map so the website loads fast.

Input: geojsons/district.geojson from github.com/geohacker/kerala, which comes from
DataMeet's Census 2011 district map (CC BY 2.5 India). Needs ``pip install shapely``.
"""

from __future__ import annotations

import argparse
import json

import shapely
from shapely.geometry import mapping, shape
from shapely.geometry.polygon import orient


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--geojson", required=True)
    parser.add_argument("--out", default="app/kerala_districts.geojson")
    args = parser.parse_args()
    with open(args.geojson, encoding="utf-8") as fh:
        raw = json.load(fh)["features"]
    shapes = [shape(f["geometry"]) for f in raw]
    # Simplifies shared borders together, so neighbours don't pull apart.
    small = shapely.coverage_simplify(shapes, 0.008)
    features = []
    for f, s in zip(raw, small):
        spot = s.representative_point()
        rings = mapping(orient(s, -1))["coordinates"]  # Vega wants outer rings clockwise
        features.append({
            "type": "Feature",
            "properties": {"district": f["properties"]["DISTRICT"],
                           "lon": round(spot.x, 3), "lat": round(spot.y, 3)},
            "geometry": {"type": "Polygon",
                         "coordinates": [[[round(x, 3), round(y, 3)] for x, y in r] for r in rings]},
        })
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"type": "FeatureCollection", "features": features}, fh, separators=(",", ":"))


if __name__ == "__main__":
    main()
