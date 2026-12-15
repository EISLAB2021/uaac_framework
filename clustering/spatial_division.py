import argparse

from matplotlib import pyplot as plt
import numpy as np
import rasterio
from scipy import ndimage


def merge_by_center(labeled, n, threshold):
    if n <= 0:
        return labeled.copy()

    sizes = ndimage.sum(np.ones_like(labeled, dtype=np.int64), labeled, range(n + 1))

    is_large = sizes >= threshold
    is_large[0] = True

    max_label = int(np.argmax(sizes[1:])) + 1
    is_large[max_label] = True

    large_labeled = np.where(is_large[labeled], labeled, 0)
    _, indices = ndimage.distance_transform_edt(large_labeled == 0, return_indices=True)
    territory_map = large_labeled[tuple(indices)]

    weights = np.ones_like(labeled, dtype=np.float64)
    centers = ndimage.center_of_mass(weights, labeled, range(1, n + 1))

    map_array = np.arange(n + 1)
    h, w = labeled.shape

    for i, center in enumerate(centers):
        label_id = i + 1
        if is_large[label_id]:
            continue
        if np.any(np.isnan(center)):
            continue

        cy, cx = map(int, np.round(center))
        if 0 <= cy < h and 0 <= cx < w:
            target = territory_map[cy, cx]
            if target > 0:
                map_array[label_id] = target
    return map_array[labeled]


def geo_to_image_coords(points, transform):
    inv = ~transform
    xs, ys = points[:, 0], points[:, 1]

    cols, rows = inv * (xs, ys)
    pts_img = np.vstack([cols, rows]).T
    return pts_img


def divide_clusters_spatial(array, merge_threshold, nodata=None, transform=None):
    results = []
    cluster_ids = np.unique(array)
    if nodata is not None:
        cluster_ids = cluster_ids[cluster_ids != nodata]

    for cid in cluster_ids:
        print(f"cluster: {str(cid)}")
        mask = array == cid
        if not np.any(mask):
            continue

        labeled, n = ndimage.label(mask)
        new_labeled = merge_by_center(labeled, n, merge_threshold)

        unique_labels = np.unique(new_labeled)
        unique_labels = unique_labels[unique_labels != 0]

        for label_id in unique_labels:
            current_mask = new_labeled == label_id
            area = np.sum(current_mask)
            print(f"Label {label_id}: Area {area} px")

            results.append(current_mask)

    return results


def merge_channels_with_unique_ids(masks, nodata):
    masks = np.asarray(masks)
    if masks.size == 0:
        raise ValueError("no valid cluster mask")

    C, H, W = masks.shape
    temp_merged = np.zeros((H, W), dtype=np.int64)
    offset_base = int(masks.max()) + 1

    for ch in range(C):
        current_mask = masks[ch]
        active_pixels = current_mask > 0
        temp_merged[active_pixels] = current_mask[active_pixels].astype(np.int64) + (
            ch * offset_base
        )

    _, indices = np.unique(temp_merged, return_inverse=True)
    sequential_mask = indices.reshape((H, W))

    fill_value = 0 if nodata is None else nodata
    final_dtype = (
        np.float32 if isinstance(fill_value, (float, np.floating)) else np.int32
    )

    final_result = np.full((H, W), fill_value, dtype=final_dtype)
    valid_pixels = sequential_mask > 0
    final_result[valid_pixels] = sequential_mask[valid_pixels].astype(final_dtype)

    return final_result


def preview(mask, vor_array, title):
    plot_data = np.where(mask, vor_array, np.nan)

    plt.figure(figsize=(8, 6))
    plt.imshow(plot_data, cmap="hsv", interpolation="nearest")
    plt.colorbar(label="Divided cluster index")

    plt.title(title)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-input_raster_path")
    parser.add_argument("--output_raster_path", default="")
    parser.add_argument("--min_area_ratio", type=float, default=0.01)
    parser.add_argument("--disable_preview", action="store_true")

    args = parser.parse_args()

    input_raster_path = args.input_raster_path
    output_raster_path = args.output_raster_path
    min_area_ratio = args.min_area_ratio
    disable_preview = args.disable_preview

    with rasterio.open(input_raster_path) as src:
        arr = src.read(1)
        transform = src.transform
        nodata = src.nodata
        crs = src.crs
        profile = src.profile

    if nodata is not None:
        valid_mask = arr != nodata
    else:
        valid_mask = ~np.isnan(arr)

    valid_pixels = np.count_nonzero(valid_mask)
    merge_threshold = valid_pixels * min_area_ratio

    results = divide_clusters_spatial(
        arr,
        merge_threshold,
        nodata,
        transform,
    )
    merged_mask = merge_channels_with_unique_ids(np.array(results), nodata)

    if not disable_preview:
        preview(valid_mask, merged_mask, title=f"Divided clusters")

    if output_raster_path != "":
        profile.update(
            {"count": 1, "dtype": "uint8", "compress": "lzw", "nodata": nodata}
        )

        with rasterio.open(output_raster_path, "w", **profile) as dst:
            dst.write(merged_mask, 1)
