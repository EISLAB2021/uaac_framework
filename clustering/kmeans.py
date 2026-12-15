import argparse
from datetime import datetime
import rasterio
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from skimage.filters import gaussian
from skimage.util import img_as_float
from skimage import exposure
from PIL import Image


def reduce_image(im, resize_ratio):
    image_pil = Image.fromarray(im)

    width, height = image_pil.size
    resized_image = image_pil.resize(
        (width // resize_ratio, height // resize_ratio),
        resample=Image.Resampling.BILINEAR,
    )

    im = np.array(resized_image)

    return width, height, im


def kmeans_segmentation(
    image_path: str,
    k: int,
    gaussian_sigma: float,
    clip_limit: float,
    show_blurred: int,
    spatial_weight: float,
    save_raster: int,
    resize_ratio: int,
    use_hist_equalize: int,
    seed: int,
    save_path: str,
    not_show_result: bool,
):
    k = int(k)
    seed = int(seed)

    with rasterio.open(image_path) as src:
        image = src.read()
        profile = src.profile
        transform = src.transform
        crs = src.crs

    image = np.moveaxis(image, 0, -1)

    if image.shape[2] == 4:
        image = image[:, :, :3]
    elif image.shape[2] == 1:
        image = np.repeat(image, 3, axis=2)

    width, height, image = reduce_image(image, resize_ratio)

    clahe = (
        exposure.equalize_adapthist(image, clip_limit=clip_limit)
        if use_hist_equalize
        else image
    )
    blurred = gaussian(clahe, sigma=gaussian_sigma, channel_axis=-1)
    preprocessed_image = img_as_float(blurred)

    if show_blurred:
        plt.imshow(preprocessed_image)
        plt.title("Blurred Image")
        plt.axis("off")
        plt.show()

    h, w, c = preprocessed_image.shape
    pixels = preprocessed_image.reshape(-1, c)

    X, Y = np.meshgrid(np.arange(w), np.arange(h))
    X = X / w
    Y = Y / h
    normalized_locations = np.stack([X.ravel(), Y.ravel()], axis=1)
    weighted_locations = normalized_locations * spatial_weight

    features = np.concatenate([pixels, weighted_locations], axis=1)

    kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = kmeans.fit_predict(features)

    segmented = labels.reshape(h, w).astype(np.uint8)

    if not not_show_result:
        plt.imshow(segmented, cmap="nipy_spectral")
        plt.title(f"KMeans Clustering Result (k={k})")
        plt.axis("off")
        plt.show()

    if save_raster:
        profile.update({"count": 1, "dtype": "uint8", "compress": "lzw"})

        now_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_path = (
            f"segmented_output_kmeans_k_{k}_gaussian_sigma_{gaussian_sigma}_spatial_weight_{spatial_weight}_clip_{clip_limit}_{now_str}.tif"
            if save_path == ""
            else save_path
        )
        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(segmented, 1)
        print(f"saved: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("k")
    parser.add_argument("--input")
    parser.add_argument(
        "--gaussian_sigma",
        default=1.0,
        type=float,
    )
    parser.add_argument(
        "--clip_limit",
        default=0.03,
        type=float,
    )
    parser.add_argument("--use_hist_equalize", type=int, default=1)
    parser.add_argument("--show_blurred", default=0, type=int, help="show_blurred flag")
    parser.add_argument(
        "--spatial_weight",
        default=0.0,
        type=float,
    )
    parser.add_argument("--save_raster", default=0, type=int, help="save_raster flag")
    parser.add_argument("--resize_ratio", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_path", type=str, default="")
    parser.add_argument("--not_show_result", action="store_true", default=False)

    args = parser.parse_args()

    kmeans_segmentation(
        args.input,
        args.k,
        args.gaussian_sigma,
        args.clip_limit,
        args.show_blurred,
        args.spatial_weight,
        args.save_raster,
        args.resize_ratio,
        args.use_hist_equalize,
        args.seed,
        args.save_path,
        args.not_show_result,
    )
