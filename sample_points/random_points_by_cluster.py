import argparse
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject
from shapely.geometry import Point


def sample_random_points_by_cluster(
    input_raster_tif, output_shp, num_points, seed, target_epsg: int = 6676
):
    rng = np.random.default_rng(seed)

    with rasterio.open(input_raster_tif) as src:
        src_crs = src.crs
        target_crs = rasterio.crs.CRS.from_epsg(target_epsg)

        if src_crs != target_crs:
            transform, width, height = calculate_default_transform(
                src_crs, target_crs, src.width, src.height, *src.bounds
            )
            kwargs = src.meta.copy()
            kwargs.update(
                {
                    "crs": target_crs,
                    "transform": transform,
                    "width": width,
                    "height": height,
                }
            )

            raster_data = np.empty((height, width), dtype=src.dtypes[0])
            reproject(
                source=rasterio.band(src, 1),
                destination=raster_data,
                src_transform=src.transform,
                src_crs=src_crs,
                dst_transform=transform,
                dst_crs=target_crs,
                resampling=Resampling.nearest,
            )
            nodata = src.nodata
        else:
            raster_data = src.read(1)
            transform = src.transform
            nodata = src.nodata

    if nodata is not None:
        valid_mask = raster_data != nodata
    else:
        valid_mask = np.ones_like(raster_data, dtype=bool)

    unique_clusters = np.unique(raster_data[valid_mask])
    total_valid_pixels = np.sum(valid_mask)

    cluster_counts = {}
    for cid in unique_clusters:
        count = np.sum((raster_data == cid) & valid_mask)
        cluster_counts[cid] = count

    num_clusters = len(unique_clusters)

    if num_points < num_clusters:
        num_points = num_clusters

    allocated_n = {cid: 1 for cid in unique_clusters}
    remaining_points = num_points - num_clusters

    if remaining_points > 0:
        raw_allocations = {}
        floor_allocations = {}

        for cid, count in cluster_counts.items():
            ratio = count / total_valid_pixels
            raw_n = remaining_points * ratio
            raw_allocations[cid] = raw_n
            floor_allocations[cid] = int(np.floor(raw_n))

            allocated_n[cid] += floor_allocations[cid]

        current_total = sum(allocated_n.values())
        remainder = num_points - current_total

        if remainder > 0:
            sorted_by_remainder = sorted(
                unique_clusters,
                key=lambda cid: raw_allocations[cid] - floor_allocations[cid],
                reverse=True,
            )
            for i in range(remainder):
                allocated_n[sorted_by_remainder[i]] += 1

    for cid in unique_clusters:
        p_count = cluster_counts[cid]
        p_ratio = (p_count / total_valid_pixels) * 100
        print(
            f"  └ Cluster {cid}: {p_ratio:5.1f}% ({p_count:,} px) -> {allocated_n[cid]} points"
        )

    all_points = []
    all_cluster_ids = []

    for cid in unique_clusters:
        n_samples = allocated_n[cid]
        if n_samples == 0:
            continue

        rows, cols = np.where((raster_data == cid) & valid_mask)
        num_pixels = len(rows)

        replace_flag = n_samples > num_pixels
        chosen_indices = rng.choice(num_pixels, size=n_samples, replace=replace_flag)
        chosen_rows = rows[chosen_indices]
        chosen_cols = cols[chosen_indices]

        row_offsets = rng.uniform(0.0, 1.0, size=n_samples)
        col_offsets = rng.uniform(0.0, 1.0, size=n_samples)

        exact_cols = chosen_cols + col_offsets
        exact_rows = chosen_rows + row_offsets

        xs, ys = rasterio.transform.xy(
            transform, exact_rows, exact_cols, offset="center"
        )

        for x, y in zip(xs, ys):
            all_points.append(Point(x, y))
            all_cluster_ids.append(cid)

        gdf_pts = gpd.GeoDataFrame(
            {
                "CID": 1,
                "PtID": np.arange(1, len(all_points) + 1),
                "RASTERVALU": all_cluster_ids,
            },
            geometry=all_points,
            crs=target_crs,
        )

    gdf_pts.to_file(output_shp, driver="ESRI Shapefile", encoding="utf-8")
    print(f"Saved: {output_shp} ( {len(gdf_pts)} points)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-input_raster_tif")
    parser.add_argument("-output_shp")
    parser.add_argument("-num_points", type=int)
    parser.add_argument("-seed", type=int)

    args = parser.parse_args()

    input_raster_tif = args.input_raster_tif
    output_shp = args.output_shp
    num_points = args.num_points
    seed = args.seed

    sample_random_points_by_cluster(input_raster_tif, output_shp, num_points, seed)
