import argparse
import rasterio
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from skimage.filters import gaussian
from skimage.util import img_as_float
from skimage import exposure
from PIL import Image
import matplotlib.patches as mpatches


def reduce_image(im, resize_ratio):
    image_pil = Image.fromarray(im)
    width, height = image_pil.size

    resized_image = image_pil.resize(
        (width // resize_ratio, height // resize_ratio),
        resample=Image.Resampling.BILINEAR,
    )

    im = np.array(resized_image)
    return im


def kmeans_segmentation(
    image_path: str,
    k: int,
    gaussian_sigma: float,
    clip_limit: float,
    show_preprocessed: int,
    resize_ratio: int,
):
    k = int(k)

    with rasterio.open(image_path) as src:
        image = src.read()  # (C, H, W)
        profile = src.profile
        nodata = src.nodata

    image = np.moveaxis(image, 0, -1)

    if nodata is not None:
        mask = np.all(image != nodata, axis=-1)
    else:
        mask = np.ones(image.shape[:2], dtype=bool)

    mask = image[:, :, 7] != 0

    if image.shape[2] > 3:
        image = image[:, :, :3]
    elif image.shape[2] == 1:
        image = np.repeat(image, 3, axis=2)

    image = reduce_image(image, resize_ratio)
    reduced_mask = reduce_image(mask, resize_ratio)

    # clahe_image = exposure.equalize_adapthist(image, clip_limit=clip_limit)
    # clahe_blurred_image = gaussian(clahe_image, sigma=gaussian_sigma, channel_axis=-1)
    # preprocessed_image = img_as_float(clahe_blurred_image)
    blurred_image = gaussian(image, sigma=gaussian_sigma, channel_axis=-1)
    preprocessed_image = img_as_float(blurred_image)

    if show_preprocessed:
        plt.imshow(preprocessed_image)
        plt.title("Preprocessed Image")
        plt.axis("off")
        plt.show()

    h, w, c = preprocessed_image.shape
    valid_pixels = preprocessed_image[reduced_mask]

    kmeans = KMeans(n_clusters=k, random_state=0, n_init=10)
    valid_labels = kmeans.fit_predict(valid_pixels)

    segmented = np.full((h, w), nodata, dtype=np.uint8)
    segmented[reduced_mask] = valid_labels

    weights = np.array([0.299, 0.587, 0.114])
    brightness_map = np.dot(image[..., :3], weights)
    cluster_avg_brightness = {}

    for i in range(k):
        cluster_mask = segmented == i

        cluster_pixels = brightness_map[cluster_mask]

        if cluster_pixels.size > 0:
            avg_val = np.mean(cluster_pixels)
            cluster_avg_brightness[i] = avg_val
            print(f"Cluster {i}: 平均輝度 = {avg_val:.2f}")
        else:
            print(f"Cluster {i}: 該当ピクセルなし")

    base_cmap = plt.get_cmap("tab10", k)
    cmap = base_cmap.copy()
    cmap.set_over("white")

    plt.imshow(segmented, cmap=cmap, vmin=0, vmax=k - 1)
    plt.title(f"KMeans Clustering Result (k={k})")
    plt.axis("off")
    legend_handles = []
    for i in range(k):
        # base_cmap から各クラスの色を取得
        color = base_cmap(i)
        # 平均輝度の値があればラベルに含める（なければ i だけ表示）
        avg_br = cluster_avg_brightness.get(i, 0)
        label_text = f"Cluster {i} (Bright: {avg_br:.1f})"

        # 四角いパッチを作成
        patch = mpatches.Patch(color=color, label=label_text)
        legend_handles.append(patch)

    # 2. 凡例を表示
    # bbox_to_anchor を使うと画像の外側に配置できて見やすくなります
    plt.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(1, 1),
        title="Clusters",
    )
    plt.show()

    profile.update({"count": 1, "dtype": "uint8", "compress": "lzw"})

    output_path = f"segmented_output_kmeans_k_{k}.tif"
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(segmented, 1)
    print(f"clustering result saved: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("k")
    parser.add_argument("--input")
    parser.add_argument(
        "--gaussian_sigma",
        default=4.0,
        type=float,
    )
    parser.add_argument(
        "--clip_limit",
        default=0.03,
        type=float,
    )
    parser.add_argument(
        "--show_preprocessed", default=0, type=int, help="show_preprocessed flag"
    )
    parser.add_argument(
        "--resize_ratio",
        default=5,
        type=int,
    )

    args = parser.parse_args()

    kmeans_segmentation(
        args.input,
        args.k,
        args.gaussian_sigma,
        args.clip_limit,
        args.show_preprocessed,
        args.resize_ratio,
    )
