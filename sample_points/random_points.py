import argparse

import numpy as np
from shapely import contains_xy
from shapely.geometry import Point
import geopandas as gpd


def sample_random_points(
    input_shp: str,
    output_shp: str,
    num_points: int,
    seed: int,
    target_inside: bool = True,
):
    rng = np.random.default_rng(seed)

    gdf_poly = gpd.read_file(input_shp)
    crs = gdf_poly.crs

    combined_geom = gdf_poly.geometry.union_all()
    xmin, ymin, xmax, ymax = combined_geom.bounds

    valid_xs, valid_ys = [], []

    if crs.is_geographic:
        sin_ymin = np.sin(np.radians(ymin))
        sin_ymax = np.sin(np.radians(ymax))

    if target_inside:
        batch_size = max(num_points * 2, 10000)

        while len(valid_xs) < num_points:
            cand_xs = rng.uniform(xmin, xmax, size=batch_size)

            if crs.is_geographic:
                rand_sin = rng.uniform(sin_ymin, sin_ymax, size=batch_size)
                cand_ys = np.degrees(np.arcsin(rand_sin))
            else:
                cand_ys = rng.uniform(ymin, ymax, size=batch_size)

            inside_mask = contains_xy(combined_geom, cand_xs, cand_ys)

            valid_xs.extend(cand_xs[inside_mask])
            valid_ys.extend(cand_ys[inside_mask])

        final_xs = np.array(valid_xs[:num_points])
        final_ys = np.array(valid_ys[:num_points])
    else:
        cand_xs = rng.uniform(xmin, xmax, size=num_points)

        if crs.is_geographic:
            rand_sin = rng.uniform(sin_ymin, sin_ymax, size=num_points)
            cand_ys = np.degrees(np.arcsin(rand_sin))
        else:
            cand_ys = rng.uniform(ymin, ymax, size=num_points)

        inside_mask = contains_xy(combined_geom, cand_xs, cand_ys)

        final_xs = cand_xs[inside_mask]
        final_ys = cand_ys[inside_mask]

    geometry = [Point(x, y) for x, y in zip(final_xs, final_ys)]
    gdf_pts = gpd.GeoDataFrame(
        {"CID": 1, "PtID": np.arange(1, len(final_xs) + 1)},
        geometry=geometry,
        crs=crs,
    )

    gdf_pts.to_file(output_shp, driver="ESRI Shapefile", encoding="utf-8")

    print(f"CRS: {crs.name}")
    print(f"{len(final_xs)} Points")
    print(f"Saved: {output_shp}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-input_shp")
    parser.add_argument("-output_shp")
    parser.add_argument("-num_points", type=int)
    parser.add_argument("-seed", type=int)

    args = parser.parse_args()

    input_shp = args.input_shp
    output_shp = args.output_shp
    num_points = args.num_points
    seed = args.seed

    sample_random_points(input_shp, output_shp, num_points, seed)
