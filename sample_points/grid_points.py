import argparse
import geopandas as gpd
import numpy as np
from shapely import contains_xy
from shapely.geometry import Point


def sample_grid_points(
    input_shp,
    output_shp_prefix,
    spacing,
    angle,
    subdivisions=5,
    target_epsg=6676,
):
    gdf_poly = gpd.read_file(input_shp)
    gdf_poly = gdf_poly.to_crs(epsg=target_epsg)
    crs = gdf_poly.crs
    combined_geom = gdf_poly.geometry.union_all()
    xmin, ymin, xmax, ymax = combined_geom.bounds

    rad = np.radians(angle)
    cos_a, sin_a = np.cos(rad), np.sin(rad)

    diagonal = np.sqrt((xmax - xmin) ** 2 + (ymax - ymin) ** 2)
    max_dist = diagonal + spacing * 2.0

    i_vals = np.arange(
        int(np.floor(-max_dist / spacing)), int(np.ceil(max_dist / spacing)) + 1
    )
    j_vals = np.arange(
        int(np.floor(-max_dist / spacing)), int(np.ceil(max_dist / spacing)) + 1
    )
    I, J = np.meshgrid(i_vals, j_vals)
    u_base = I.flatten() * spacing
    v_base = J.flatten() * spacing

    step = spacing / subdivisions
    pattern_count = 0

    for i in range(subdivisions):
        for j in range(subdivisions):
            du = i * step
            dv = j * step

            ox = xmin + (du * cos_a - dv * sin_a)
            oy = ymin + (du * sin_a + dv * cos_a)

            grid_xs = ox + (u_base * cos_a - v_base * sin_a)
            grid_ys = oy + (u_base * sin_a + v_base * cos_a)

            extent_mask = (
                (grid_xs >= xmin - spacing)
                & (grid_xs <= xmax + spacing)
                & (grid_ys >= ymin - spacing)
                & (grid_ys <= ymax + spacing)
            )
            cand_xs, cand_ys = grid_xs[extent_mask], grid_ys[extent_mask]

            inside_mask = contains_xy(combined_geom, cand_xs, cand_ys)
            final_xs, final_ys = cand_xs[inside_mask], cand_ys[inside_mask]

            geometry = [Point(x, y) for x, y in zip(final_xs, final_ys)]
            gdf_pts = gpd.GeoDataFrame(
                {
                    "CID": 1,
                    "PtID": np.arange(1, len(final_xs) + 1),
                    "Phase_u": du,
                    "Phase_v": dv,
                },
                geometry=geometry,
                crs=crs,
            )

            out_path = f"{output_shp_prefix}_phase_{pattern_count:03d}"
            gdf_pts.to_file(out_path, driver="ESRI Shapefile", encoding="utf-8")
            pattern_count += 1

    print(f"Saved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-input_shp")
    parser.add_argument("-output_shp_prefix")
    parser.add_argument("-spacing", type=float)
    parser.add_argument("-angle", type=int)

    args = parser.parse_args()

    input_shp = args.input_shp
    output_shp_prefix = args.output_shp_prefix
    spacing = args.spacing
    angle = args.angle

    sample_grid_points(input_shp, output_shp_prefix, spacing, angle)
