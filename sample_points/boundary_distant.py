import argparse
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
import rasterio
from rasterio.transform import xy
from scipy import ndimage
from scipy.ndimage import distance_transform_edt
from skimage.feature import peak_local_max
from shapely.geometry import Point


def find_local_distance_maxima(array, min_area, min_distance=300, nodata=None):
    results = []
    cluster_ids = np.unique(array)
    if nodata is not None:
        cluster_ids = cluster_ids[cluster_ids != nodata]

    for cid in cluster_ids:
        print(f"cluster: {cid}")
        mask = array == cid
        if not np.any(mask):
            continue

        labeled, n = ndimage.label(mask)
        if n == 0:
            continue

        counts = np.bincount(labeled.ravel())

        labels_all = np.arange(1, n + 1)
        areas_all = counts[1:]

        sorted_indices = np.argsort(areas_all)[::-1]
        sorted_labels = labels_all[sorted_indices]
        sorted_areas = areas_all[sorted_indices]

        valid_mask_filter = sorted_areas >= min_area
        if not np.any(valid_mask_filter):
            selected_labels = [sorted_labels[0]]
        else:
            selected_labels = sorted_labels[valid_mask_filter]

        slices = ndimage.find_objects(labeled)

        for label_id in selected_labels:
            sl = slices[label_id - 1]
            if sl is None:
                continue

            comp_local = labeled[sl] == label_id

            comp_padded = np.pad(
                comp_local, pad_width=1, mode="constant", constant_values=False
            )

            dist_padded = distance_transform_edt(comp_padded)

            dist_local = dist_padded[1:-1, 1:-1]

            coords_local = peak_local_max(
                dist_local,
                min_distance=min_distance,
                threshold_rel=0.2,
                exclude_border=False,
                labels=comp_local,
            )

            r_offset, c_offset = sl[0].start, sl[1].start
            for r, c in coords_local:
                results.append(
                    {
                        "cluster": int(cid),
                        "blob": int(label_id),
                        "x": int(c + c_offset),  # col (x)
                        "y": int(r + r_offset),  # row (y)
                    }
                )

    return results


def preview_points(array, points):
    if not points:
        print("No points to show")
        return

    unique_vals = np.unique(array)
    n_classes = len(unique_vals)

    base_cmap = plt.colormaps.get_cmap("prism")
    colors = base_cmap(np.linspace(0, 1, n_classes))
    cmap = ListedColormap(colors)

    bounds = np.concatenate([unique_vals.astype(float), [float(unique_vals[-1]) + 1.0]])
    norm = BoundaryNorm(bounds, cmap.N)

    _, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(array, cmap=cmap, norm=norm, interpolation="none")
    ax.set_title("Clusters with representative points")
    ax.set_axis_off()

    for p in points:
        col, row = p["x"], p["y"]
        ax.plot(col, row, "ro", markersize=6, markeredgecolor="k")
        ax.text(
            col + 2,
            row,
            str(p["cluster"]),
            color="white",
            fontsize=12,
            weight="bold",
        )

    plt.show()


def save_points_to_shp(points, transform, crs, output_path):
    if not points:
        print("No points to save")
        return

    cols_arr = np.array([p["x"] for p in points])
    rows_arr = np.array([p["y"] for p in points])
    geo_xs, geo_ys = xy(transform, rows_arr, cols_arr, offset="center")

    geometries = [Point(x, y) for x, y in zip(geo_xs, geo_ys)]

    gdf = gpd.GeoDataFrame(points, geometry=geometries, crs=crs)

    gdf["Id"] = np.arange(len(gdf))
    gdf["PtID"] = np.arange(len(gdf))
    gdf = gdf.rename(
        columns={
            "cluster": "RASTERVALU",
            "blob": "region_id",
        }
    )

    cols_export = ["Id", "PtID", "RASTERVALU", "region_id", "geometry"]
    gdf = gdf[cols_export]

    gdf.to_file(output_path, driver="ESRI Shapefile", encoding="utf-8")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-input_raster_path", required=True)
    parser.add_argument("-output_shp_path", required=True)
    parser.add_argument("--min_area_ratio", type=float, default=0.01)
    parser.add_argument("--min_distance", type=int, default=300)
    parser.add_argument("--no_preview", action="store_true")

    args = parser.parse_args()

    with rasterio.open(args.input_raster_path) as src:
        arr = src.read(1)
        transform = src.transform
        nodata = src.nodata
        crs = src.crs

    if nodata is not None:
        valid_mask = arr != nodata
    else:
        valid_mask = ~np.isnan(arr)

    valid_pixels = np.count_nonzero(valid_mask)
    min_area = valid_pixels * args.min_area_ratio

    points = find_local_distance_maxima(
        arr, min_area=min_area, min_distance=args.min_distance, nodata=nodata
    )

    print(f"point count: {len(points)}")

    if not args.no_preview:
        preview_points(arr, points)

    save_points_to_shp(points, transform, crs, args.output_shp_path)
