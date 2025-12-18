from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from rich.progress import track
from scipy.spatial import KDTree


# ----------------------------
# 配置项（你也可以在 main() 里改）
# ----------------------------
@dataclass
class Config:
    tiles_dir: str = "tiles"
    target_path: str = "target.jpg"
    out_path: str = "output_plus.png"

    # “网格分辨率”：决定你要拼多少块（越大越细腻）
    grid_w: int = 120

    # “每块瓷砖像素尺寸”：决定最终输出有多大（越大越清晰但文件也越大）
    tile_size: int = 64

    # KDTree 查询的候选数量：越大越不容易重复、但更慢
    top_k: int = 24

    # 每张小图最多用多少次（避免刷屏）
    max_use_per_tile: int = 10

    # 距离加权随机：温度越小越偏向最接近，越大越随机
    # 建议 6~20，越小越“像目标”，越大越“丰富”
    softmax_temp: float = 10.0

    # 色偏补偿（把选中的小图整体加一个RGB偏移，让它更贴近目标块颜色）
    enable_color_shift: bool = True
    # 只有当 Lab 距离 > 该阈值时才做补偿（防止过度染色）
    color_shift_lab_dist: float = 18.0
    # 色偏补偿强度：1.0 = 全补偿；0.5 = 补一半更自然
    color_shift_strength: float = 0.75

    # 叠加目标图轮廓增强（0=不叠加，建议 0.12~0.28）
    overlay_alpha: float = 0.18

    # 预处理：把 tile 裁成正方形再缩放（更整齐）
    crop_square: bool = True

    # 缓存（避免每次都重新算 tile 平均色）
    cache_path: str = "tile_cache_plus.npz"

    # 随机种子（保证可复现）
    seed: int = 7


# ----------------------------
# 工具函数
# ----------------------------
def pil_to_rgb_np(img: Image.Image) -> np.ndarray:
    """PIL Image -> RGB uint8 numpy (H,W,3)"""
    if img.mode in ("RGBA", "LA"):
        # 把透明背景合成到白底，避免平均色被透明黑污染
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img.convert("RGBA")).convert("RGB")
    else:
        img = img.convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def rgb_np_to_lab_np(rgb: np.ndarray) -> np.ndarray:
    """RGB uint8 (H,W,3) -> Lab float32 (H,W,3) using OpenCV (D65)"""
    bgr = rgb[:, :, ::-1]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    # OpenCV Lab: L in [0,255], a,b in [0,255] with 128 as zero
    # 对距离度量而言不必还原到标准范围，只要一致即可
    return lab


def center_crop_square(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = min(h, w)
    y0 = (h - s) // 2
    x0 = (w - s) // 2
    return rgb[y0:y0 + s, x0:x0 + s]


def resize_rgb(rgb: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)


def mean_color(rgb: np.ndarray) -> np.ndarray:
    return rgb.reshape(-1, 3).mean(axis=0).astype(np.float32)


def mean_lab(lab: np.ndarray) -> np.ndarray:
    return lab.reshape(-1, 3).mean(axis=0).astype(np.float32)


def softmax_weights(dists: np.ndarray, temp: float) -> np.ndarray:
    # dists 越小越好；用 exp(-d/temp)
    x = -dists / max(temp, 1e-6)
    x = x - x.max()
    w = np.exp(x)
    s = w.sum()
    return w / s if s > 0 else np.ones_like(w) / len(w)


# ----------------------------
# Tile 数据库构建 + 缓存
# ----------------------------
def build_or_load_tile_cache(cfg: Config):
    tiles_dir = Path(cfg.tiles_dir)
    paths = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp"):
        paths.extend(tiles_dir.glob(ext))
    paths = sorted(paths)

    if not paths:
        raise RuntimeError(f"No tiles found in {cfg.tiles_dir}")

    cache_file = Path(cfg.cache_path)
    if cache_file.exists():
        cache = np.load(cache_file, allow_pickle=True)
        cached_paths = cache["paths"].tolist()
        # 简单校验：文件数一致 & 文件名列表一致（更稳可加mtime哈希）
        if cached_paths == [str(p) for p in paths]:
            return (
                paths,
                cache["tile_mean_rgb"].astype(np.float32),
                cache["tile_mean_lab"].astype(np.float32),
            )

    tile_mean_rgb = []
    tile_mean_lab = []

    for p in track(paths, description="Precomputing tile colors (RGB/Lab)"):
        img = Image.open(p)
        rgb = pil_to_rgb_np(img)

        if cfg.crop_square:
            rgb = center_crop_square(rgb)

        # 这里不一定要缩到 tile_size；均值颜色对缩放不敏感，但缩一下更快
        rgb_small = resize_rgb(rgb, (64, 64))
        lab_small = rgb_np_to_lab_np(rgb_small)

        tile_mean_rgb.append(mean_color(rgb_small))
        tile_mean_lab.append(mean_lab(lab_small))

    tile_mean_rgb = np.vstack(tile_mean_rgb)
    tile_mean_lab = np.vstack(tile_mean_lab)

    np.savez_compressed(
        cache_file,
        paths=np.array([str(p) for p in paths], dtype=object),
        tile_mean_rgb=tile_mean_rgb,
        tile_mean_lab=tile_mean_lab,
    )
    return paths, tile_mean_rgb, tile_mean_lab


# ----------------------------
# 主流程
# ----------------------------
def make_mosaic(cfg: Config):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)

    # tiles 代表色 + KDTree（用 Lab）
    paths, tile_rgb_mean, tile_lab_mean = build_or_load_tile_cache(cfg)
    tree = KDTree(tile_lab_mean)

    # 读目标图 & 按 grid_w 缩放到“网格分辨率”
    target_img = Image.open(cfg.target_path)
    target_rgb = pil_to_rgb_np(target_img)

    h0, w0 = target_rgb.shape[:2]
    grid_h = int(round(h0 * cfg.grid_w / w0))
    grid_h = max(1, grid_h)

    target_small_rgb = resize_rgb(target_rgb, (cfg.grid_w, grid_h))
    target_small_lab = rgb_np_to_lab_np(target_small_rgb)

    # 输出画布
    out_w = cfg.grid_w * cfg.tile_size
    out_h = grid_h * cfg.tile_size
    canvas = Image.new("RGB", (out_w, out_h), (0, 0, 0))

    # 统计每张 tile 用了几次
    used = np.zeros(len(paths), dtype=np.int32)

    # 为了加速：对常用 tile 做一个 resize 缓存（懒加载）
    tile_img_cache: dict[int, Image.Image] = {}

    for i in track(range(grid_h), description="Compositing mosaic"):
        for j in range(cfg.grid_w):
            # 目标块的平均颜色（这里就用单像素，因为 target_small 就是“块级分辨率”）
            lab_t = target_small_lab[i, j].astype(np.float32)
            rgb_t = target_small_rgb[i, j].astype(np.float32)

            # 在 Lab 空间找 top_k 候选
            dists, idxs = tree.query(lab_t, k=min(cfg.top_k, len(paths)))
            # scipy：当 k=1 时返回标量，这里统一成数组
            idxs = np.atleast_1d(idxs)
            dists = np.atleast_1d(dists).astype(np.float32)

            # 先过滤掉超过 max_use 的
            ok = [k for k, ind in enumerate(idxs) if used[ind] < cfg.max_use_per_tile]
            if ok:
                idxs_ok = idxs[ok]
                dists_ok = dists[ok]
            else:
                # 如果全满了：选“使用次数最少的那张”来救场
                counts = used[idxs]
                best = np.argmin(counts)
                idxs_ok = np.array([idxs[best]])
                dists_ok = np.array([dists[best]], dtype=np.float32)

            # 距离加权随机（更自然，减少重复但仍偏向最接近）
            w = softmax_weights(dists_ok, cfg.softmax_temp)
            chosen = int(np.random.choice(idxs_ok, p=w))
            chosen_dist = float(dists_ok[np.where(idxs_ok == chosen)[0][0]]) if len(idxs_ok) > 1 else float(dists_ok[0])

            used[chosen] += 1

            # 取 tile 图（懒加载 + 缩放缓存）
            if chosen not in tile_img_cache:
                timg = Image.open(paths[chosen])
                t_rgb = pil_to_rgb_np(timg)
                if cfg.crop_square:
                    t_rgb = center_crop_square(t_rgb)
                t_rgb = resize_rgb(t_rgb, (cfg.tile_size, cfg.tile_size))
                tile_img_cache[chosen] = Image.fromarray(t_rgb)
            tile_img = tile_img_cache[chosen]

            # 可选：色偏补偿（在 RGB 上做，视觉上更直观）
            if cfg.enable_color_shift and chosen_dist > cfg.color_shift_lab_dist:
                # 目标块颜色 - tile 平均 RGB
                offset = (rgb_t - tile_rgb_mean[chosen]) * cfg.color_shift_strength
                m = np.asarray(tile_img, dtype=np.float32)
                m += offset.reshape(1, 1, 3)
                np.clip(m, 0, 255, out=m)
                tile_img_to_paste = Image.fromarray(m.astype(np.uint8))
            else:
                tile_img_to_paste = tile_img

            canvas.paste(tile_img_to_paste, (j * cfg.tile_size, i * cfg.tile_size))

    # 叠加目标图（让远看更像海报轮廓）
    if cfg.overlay_alpha > 0:
        target_fit = Image.fromarray(resize_rgb(target_rgb, (out_w, out_h)))
        canvas = Image.blend(canvas, target_fit, alpha=float(cfg.overlay_alpha))

    canvas.save(cfg.out_path)
    print(f"Saved: {cfg.out_path}")


def main():
    cfg = Config(
        tiles_dir="tiles",
        target_path="1.png",
        out_path="output_plus.png",

        grid_w=120,          # 细腻程度（建议 80~160）
        tile_size=64,        # 输出尺寸（越大越清晰）
        top_k=24,            # 候选池
        max_use_per_tile=10, # 重复限制
        softmax_temp=10.0,   # 随机强度

        enable_color_shift=True,
        color_shift_lab_dist=18.0,
        color_shift_strength=0.75,

        overlay_alpha=0.18,  # 轮廓增强（楚门海报味道的关键之一）
        crop_square=True,
        cache_path="tile_cache_plus.npz",
        seed=7,
    )
    make_mosaic(cfg)


if __name__ == "__main__":
    main()
