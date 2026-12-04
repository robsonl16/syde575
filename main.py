from lab1.run import run_lab_1
from lab2.run import run_lab_2
from lab3.run import run_lab_3
from lab4.run import run_lab_4
import lab5.lab5template as l5

from pathlib import Path
from skimage import io, transform, util, color
import numpy as np
from skimage.morphology import disk
import matplotlib.pyplot as plt
from skimage import restoration
from selector_ex import Selector
from scipy import signal
from utils.plotting import save_image_grid
from utils.psnr import PSNR
from scipy.ndimage import gaussian_filter
from sklearn import cluster

PROJECT_ROOT = Path(__file__).resolve().parent
ASSETS_DIR = PROJECT_ROOT / "assets"

CAMERAMAN_ASSET_PATH = ASSETS_DIR / "cameraman.tif"
DEGRADED_ASSET_PATH = ASSETS_DIR / "degraded.tif"
PEPPERS_ASSET_PATH = ASSETS_DIR / "peppers.png"
LENA_ASSET_PATH = ASSETS_DIR / "lena.tif"


if __name__ == "__main__":
    # run_lab_1()
    # run_lab_2()
    # run_lab_3()
    # run_lab_4()

    lena = io.imread(LENA_ASSET_PATH)
    lena_gray = color.rgb2gray(lena) * 255.0
    peppers = io.imread(PEPPERS_ASSET_PATH)
    peppers_ycbcr = color.rgb2ycbcr(peppers)
    peppers_y = peppers_ycbcr[:, :, 0]
    peppers_cb = peppers_ycbcr[:, :, 1]
    peppers_cr = peppers_ycbcr[:, :, 2]

    save_image_grid(
        [peppers_y, peppers_cb, peppers_cr],
        ["Y channel", "Cb channel", "Cr channel"],
        columns=3,
        cmap=None,
        vmin=0,
        vmax=255,
    )

    PEPPERS_HEIGHT, PEPPERS_WIDTH = peppers.shape[0], peppers.shape[1]
    peppers_cb_downsampled = transform.resize(
        peppers_cb,
        (PEPPERS_HEIGHT // 2, PEPPERS_WIDTH // 2),
        order=1,
        preserve_range=True,
    )
    peppers_cr_downsampled = transform.resize(
        peppers_cr,
        (PEPPERS_HEIGHT // 2, PEPPERS_WIDTH // 2),
        order=1,
        preserve_range=True,
    )

    peppers_cb_upsampled = transform.resize(
        peppers_cb_downsampled,
        (PEPPERS_HEIGHT, PEPPERS_WIDTH),
        order=1,
        preserve_range=True,
    )
    peppers_cr_upsampled = transform.resize(
        peppers_cr_downsampled,
        (PEPPERS_HEIGHT, PEPPERS_WIDTH),
        order=1,
        preserve_range=True,
    )

    peppers_2_ycbcr = np.stack(
        (peppers_y, peppers_cb_upsampled, peppers_cr_upsampled), axis=-1
    )
    peppers_2_rgb = color.ycbcr2rgb(peppers_2_ycbcr) * 255.0

    save_image_grid(
        [peppers, peppers_2_rgb],
        ["Original", "Downsampled and upsampled Cb and Cr channels"],
        columns=2,
        cmap=None,
        vmin=0,
        vmax=255,
    )

    peppers_y_downsampled = transform.resize(
        peppers_y,
        (PEPPERS_HEIGHT // 2, PEPPERS_WIDTH // 2),
        order=1,
        preserve_range=True,
    )
    peppers_y_upsampled = transform.resize(
        peppers_y_downsampled,
        (PEPPERS_HEIGHT, PEPPERS_WIDTH),
        order=1,
        preserve_range=True,
    )
    peppers_3_ycbcr = np.stack((peppers_y_upsampled, peppers_cb, peppers_cr), axis=-1)
    peppers_3_rgb = color.ycbcr2rgb(peppers_3_ycbcr) * 255.0
    save_image_grid(
        [peppers, peppers_3_rgb],
        ["Original", "Downsampled and upsampled Y channel"],
        columns=2,
        cmap=None,
        vmin=0,
        vmax=255,
    )

    peppers_lab = color.rgb2lab(peppers)

    # K = 2
    # row = np.array([55, 200]) - 1
    # col = np.array([155, 400]) - 1

    K = 4
    row = np.array([55, 130, 200, 280]) - 1
    col = np.array([155, 110, 400, 470]) - 1

    mu = peppers_lab[row, col]

    m, n, ch = peppers_lab.shape
    peppers_lab_reshaped = np.reshape(peppers_lab, (m * n, ch), order="F")

    cluster_idx = cluster.KMeans(n_clusters=K, init=mu, n_init=1).fit_predict(
        peppers_lab_reshaped
    )

    pixel_labels = np.reshape(cluster_idx, (m, n), order="F")
    cluster_1 = np.zeros((m, n, ch))
    cluster_2 = np.zeros((m, n, ch))
    cluster_3 = np.zeros((m, n, ch))
    cluster_4 = np.zeros((m, n, ch))
    for i in range(m):
        for j in range(n):
            if pixel_labels[i, j] == 0:
                cluster_1[i, j, :] = 1
            elif pixel_labels[i, j] == 1:
                cluster_2[i, j, :] = 1
            elif pixel_labels[i, j] == 2:
                cluster_3[i, j, :] = 1
            elif pixel_labels[i, j] == 3:
                cluster_4[i, j, :] = 1

    cluster_1 = np.multiply(peppers_lab, cluster_1)
    cluster_2 = np.multiply(peppers_lab, cluster_2)
    cluster_3 = np.multiply(peppers_lab, cluster_3)
    cluster_4 = np.multiply(peppers_lab, cluster_4)
    save_image_grid(
        [
            color.lab2rgb(cluster_1),
            color.lab2rgb(cluster_2),
            color.lab2rgb(cluster_3),
            color.lab2rgb(cluster_4),
        ],
        [
            "Cluster 1",
            "Cluster 2",
            "Cluster 3",
            "Cluster 4",
        ],
        columns=4,
    )

    # Part 4 Image transfomration using DCT
    dct_mat = l5.dctmtx(8)
    print("DCT Matrix:\n", dct_mat)

    F_trans = np.floor(l5.blockproc(lena_gray - 128, dct_mat, [8, 8], l5.func))

    block1 = F_trans[0:8, 0:8]
    block2 = F_trans[80:88, 296:304]

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, blk, title in zip(
        axes,
        [block2, block1],
        ["Absolute Value of DCT at (80, 296)", "Absolute Value of DCT at (0, 0)"],
    ):
        im = ax.imshow(np.abs(blk), cmap="gray")
        ax.set_title(title)
    plt.show()

    mask = np.zeros((8, 8))
    mask[0, 0] = 1
    mask[0, 1] = 1
    mask[0, 2] = 1
    mask[1, 0] = 1
    mask[1, 1] = 1
    mask[2, 0] = 1

    F_thresh = l5.blockproc(F_trans, mask, [8, 8], l5.func1)
    f_thresh = (
        np.floor(l5.blockproc(F_thresh, dct_mat.transpose(), [8, 8], l5.func)) + 128
    )

    Lena_PSNR = PSNR(lena_gray, f_thresh)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, img, title in zip(
        axes,
        [lena_gray, f_thresh],
        ["Original", f"Reconstructed (thresholded) (PSNR: {Lena_PSNR:.2f} dB)"],
    ):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")
    plt.show()

    # Part 5 Quantization

    Z = np.array(
        [
            [16, 11, 10, 16, 24, 40, 51, 61],
            [12, 12, 14, 19, 26, 58, 60, 55],
            [14, 13, 16, 24, 40, 57, 69, 56],
            [14, 17, 22, 29, 51, 87, 80, 62],
            [18, 22, 37, 56, 68, 109, 103, 77],
            [24, 35, 55, 64, 81, 104, 113, 92],
            [49, 64, 78, 87, 103, 121, 120, 101],
            [72, 92, 95, 98, 112, 100, 103, 99],
        ]
    )

    Z3 = Z * 3
    Z5 = Z * 5
    Z10 = Z * 10

    F_quant = l5.blockproc(F_trans, Z, [8, 8], lambda x, m: np.round(x / m))

    F_dequant = l5.blockproc(F_quant, Z, [8, 8], l5.func1)
    f_quant = np.floor(l5.blockproc(F_dequant, dct_mat.T, [8, 8], l5.func)) + 128

    quant_PSNR = PSNR(lena_gray, f_quant)

    save_image_grid(
        [lena_gray, f_quant],
        ["Original", f"Reconstructed (quantized) (PSNR: {quant_PSNR:.2f} dB)"],
        columns=2,
        cmap="gray",
        vmin=0,
        vmax=255,
    )

    F_quant_3 = l5.blockproc(F_trans, Z3, [8, 8], lambda x, m: np.round(x / m))
    F_quant_5 = l5.blockproc(F_trans, Z5, [8, 8], lambda x, m: np.round(x / m))
    F_quant_10 = l5.blockproc(F_trans, Z10, [8, 8], lambda x, m: np.round(x / m))

    F_dequant_3 = l5.blockproc(F_quant_3, Z3, [8, 8], l5.func1)
    F_dequant_5 = l5.blockproc(F_quant_5, Z5, [8, 8], l5.func1)
    F_dequant_10 = l5.blockproc(F_quant_10, Z10, [8, 8], l5.func1)

    f_quant_3 = np.floor(l5.blockproc(F_dequant_3, dct_mat.T, [8, 8], l5.func)) + 128
    f_quant_5 = np.floor(l5.blockproc(F_dequant_5, dct_mat.T, [8, 8], l5.func)) + 128
    f_quant_10 = np.floor(l5.blockproc(F_dequant_10, dct_mat.T, [8, 8], l5.func)) + 128

    quant_PSNR_3 = PSNR(lena_gray, f_quant_3)
    quant_PSNR_5 = PSNR(lena_gray, f_quant_5)
    quant_PSNR_10 = PSNR(lena_gray, f_quant_10)

    save_image_grid(
        [lena_gray, f_quant, f_quant_3, f_quant_5, f_quant_10],
        [
            "Original",
            f"1Z (PSNR: {quant_PSNR:.2f} dB)",
            f"3Z (PSNR: {quant_PSNR_3:.2f} dB)",
            f"5Z (PSNR: {quant_PSNR_5:.2f} dB)",
            f"10Z (PSNR: {quant_PSNR_10:.2f} dB)",
        ],
        columns=5,
        cmap="gray",
        vmin=0,
        vmax=255,
    )
