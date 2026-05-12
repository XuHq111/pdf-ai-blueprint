"""
网格分割算法独立测试脚本
对PDF工程图进行网格化BFS分割，找出每个独立零件区域

用法：python grid_segment.py <pdf_path> --output-dir ./out_segments
"""

import os
import argparse
from collections import deque

import fitz
import numpy as np
from PIL import Image, ImageDraw

DEFAULT_DPI = 200
DEFAULT_CELL_SIZE = 40  # 网格大小（像素）
DEFAULT_MIN_CELLS = 4    # 最小连通格子数，过滤单格噪点
DEFAULT_MIN_AREA = 500   # 最小区域面积（像素），过滤噪声
DEFAULT_MIN_AREA_RATIO = 0  # 最小区域相对面积比（0=禁用）
DEFAULT_MAX_AREA_RATIO = 0.5  # 最大区域面积占比，超过此比例（整页连线区）丢弃
DEFAULT_PADDING = 20     # 裁剪外扩（像素）
DEFAULT_ERODE_SIZE = 0   # 形态学腐蚀核大小，0=不腐蚀
DEFAULT_BORDER_MARGIN = 50  # 边缘裁剪宽度（像素），用于擦除外围图框线


def pdf_to_image(pdf_path: str, page: int = 0, dpi: int = DEFAULT_DPI) -> Image.Image:
    """PDF → 灰度图"""
    doc = fitz.open(pdf_path)
    page_obj = doc[page]
    matrix = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page_obj.get_pixmap(matrix=matrix)
    doc.close()
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    return img.convert("L")  # 转灰度


def mask_border(img: np.ndarray, margin: int) -> np.ndarray:
    """将图像最外围 margin 像素置为白色（255），用于擦除扫描件的图框线。

    Args:
        img: 灰度图像数组
        margin: 边缘宽度（像素）

    Returns:
        np.ndarray: 处理后的图像（新数组，不修改原图）
    """
    result = img.copy()
    h, w = result.shape
    # 上下边
    if margin > 0:
        result[:margin, :] = 255
    if margin > 0 and h > margin:
        result[h - margin:, :] = 255
    # 左右边（排除已处理的上下区域）
    if margin > 0 and h > 2 * margin:
        result[margin:h - margin, :margin] = 255
    if margin > 0 and h > 2 * margin and w > margin:
        result[margin:h - margin, w - margin:] = 255
    return result


def morph_erode(img: np.ndarray, kernel_size: int = DEFAULT_ERODE_SIZE) -> np.ndarray:
    """形态学腐蚀：让细线变细或断开，保留粗大零件块"""
    from numpy.lib.stride_tricks import sliding_window_view
    binary = (img < 128).astype(np.uint8)
    # 腐蚀：窗口内必须全是前景（1）才保留
    pad = kernel_size // 2
    padded = np.pad(binary, pad, mode='constant', constant_values=1)
    windows = sliding_window_view(padded, (kernel_size, kernel_size))
    # 窗口内求和 == kernel^2 表示全是前景
    eroded = np.sum(windows.reshape(windows.shape[0], windows.shape[1], -1), axis=2) == kernel_size * kernel_size
    return np.where(eroded, 0, 255).astype(np.uint8)


def binary_grid(img: np.ndarray, cell_size: int, black_threshold: int = 128):
    """将图像划分为网格，标记每个格子是否含黑色内容。

    Returns:
        grid: 二维布尔数组 (rows x cols)，True 表示该格含内容
        h, w: 图像尺寸
    """
    h, w = img.shape
    rows, cols = h // cell_size + 1, w // cell_size + 1
    grid = np.zeros((rows, cols), dtype=bool)

    for r in range(rows):
        for c in range(cols):
            y1, y2 = r * cell_size, min((r + 1) * cell_size, h)
            x1, x2 = c * cell_size, min((c + 1) * cell_size, w)
            cell = img[y1:y2, x1:x2]
            # 格内有足够的黑色像素则标记为"有内容"
            black_ratio = (cell < black_threshold).mean()
            grid[r, c] = black_ratio > 0.02  # 2% 以上黑色像素

    return grid, h, w, rows, cols


def bfs_clusters(grid: np.ndarray):
    """BFS 找出所有连通区域，每个区域是一组相邻格子的集合。

    Returns:
        List[List[Tuple[int, int]]]: 每个聚类内的格子坐标列表
    """
    rows, cols = grid.shape
    visited = np.zeros_like(grid, dtype=bool)
    clusters = []

    for r in range(rows):
        for c in range(cols):
            if grid[r, c] and not visited[r, c]:
                # BFS
                cluster = []
                q = deque([(r, c)])
                visited[r, c] = True
                while q:
                    cr, cc = q.popleft()
                    cluster.append((cr, cc))
                    # 8 邻域
                    for dr, dc in [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]:
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < rows and 0 <= nc < cols:
                            if grid[nr, nc] and not visited[nr, nc]:
                                visited[nr, nc] = True
                                q.append((nr, nc))
                clusters.append(cluster)

    return clusters


def cluster_to_bbox(cluster, cell_size: int, img_w: int, img_h: int, padding: int = DEFAULT_PADDING):
    """将格子聚类转换为图像上的绝对像素 bbox（外扩 padding）"""
    min_r = min(r for r, c in cluster)
    max_r = max(r for r, c in cluster)
    min_c = min(c for r, c in cluster)
    max_c = max(c for r, c in cluster)

    x1 = max(0, min_c * cell_size - padding)
    y1 = max(0, min_r * cell_size - padding)
    x2 = min(img_w, (max_c + 1) * cell_size + padding)
    y2 = min(img_h, (max_r + 1) * cell_size + padding)

    return [x1, y1, x2, y2]


def segment(
    pdf_path: str,
    output_dir: str,
    page: int = 0,
    dpi: int = DEFAULT_DPI,
    cell_size: int = DEFAULT_CELL_SIZE,
    min_cells: int = DEFAULT_MIN_CELLS,
    min_area: int = DEFAULT_MIN_AREA,
    min_area_ratio: float = DEFAULT_MIN_AREA_RATIO,
    max_area_ratio: float = DEFAULT_MAX_AREA_RATIO,
    erode_size: int = DEFAULT_ERODE_SIZE,
    border_margin: int = DEFAULT_BORDER_MARGIN,
) -> list[dict]:
    """主函数：对 PDF 页面进行网格分割，保存子图并返回区域列表。

    Returns:
        List[dict]: [{"bbox": [x1,y1,x2,y2], "area": int, "file": "crop_000.png"}, ...]
    """
    os.makedirs(output_dir, exist_ok=True)

    # Step 1: PDF → 灰度图
    gray = pdf_to_image(pdf_path, page=page, dpi=dpi)
    gray.save(os.path.join(output_dir, "page_gray.png"))

    # Step 2: 预处理 —— 擦除外围图框线（仅用于分析，不影响裁剪用原图）
    arr = np.array(gray)
    if border_margin > 0:
        print(f"擦除外围边缘: {border_margin}px")
        analysis_arr = mask_border(arr, margin=border_margin)
    else:
        analysis_arr = arr

    # Step 3: 形态学腐蚀（可选）
    if erode_size > 0:
        print(f"形态学腐蚀: kernel={erode_size}x{erode_size}")
        analysis_arr = morph_erode(analysis_arr, kernel_size=erode_size)

    # 保存分析用的二值图
    binary_pil = Image.fromarray(analysis_arr).point(lambda p: 255 if p > 128 else 0)
    binary_pil.save(os.path.join(output_dir, "page_binary.png"))

    # Step 4: 网格化 + 标记含内容格子
    grid, img_h, img_w, rows, cols = binary_grid(analysis_arr, cell_size)

    # 【可视化】生成网格标注图
    viz = gray.convert("RGB")
    draw = ImageDraw.Draw(viz)
    for r in range(rows):
        for c in range(cols):
            if grid[r, c]:
                x1, y1 = c * cell_size, r * cell_size
                x2, y2 = min((c + 1) * cell_size, img_w), min((r + 1) * cell_size, img_h)
                draw.rectangle([x1, y1, x2, y2], outline="red", width=1)

    # Step 4: BFS 聚类
    clusters = bfs_clusters(grid)
    print(f"找到 {len(clusters)} 个连通区域")

    # Step 5: 聚类 → bbox，初步生成所有候选区域
    candidates = []
    total_area = img_w * img_h
    max_area = total_area * max_area_ratio
    for i, cluster in enumerate(clusters):
        if len(cluster) < min_cells:
            continue
        bbox = cluster_to_bbox(cluster, cell_size, img_w, img_h)
        area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        if area < min_area:
            continue
        if area > max_area:
            print(f"  丢弃区域[{i}]: area={area}px (超过{max_area_ratio*100:.0f}%页面面积)")
            continue
        candidates.append({"index": i, "bbox": bbox, "area": area, "cells": len(cluster)})

    # Step 6: 去重——小区域被大区域完全包含时丢弃
    candidates.sort(key=lambda r: r["area"], reverse=True)
    kept = []
    for r in candidates:
        contained = False
        x1, y1, x2, y2 = r["bbox"]
        for k in kept:
            kx1, ky1, kx2, ky2 = k["bbox"]
            if kx1 <= x1 and ky1 <= y1 and kx2 >= x2 and ky2 >= y2:
                print(f"  丢弃区域[{r['index']}]: 被区域[{k['index']}] 完全包含")
                contained = True
                break
        if not contained:
            kept.append(r)

    # 相对面积过滤
    if kept and min_area_ratio > 0:
        max_kept_area = kept[0]["area"]
        min_rel_area = max_kept_area * min_area_ratio
        before = len(kept)
        kept = [r for r in kept if r["area"] >= min_rel_area]
        print(f"  相对面积过滤: {before - len(kept)}个区域被丢弃 (<{min_area_ratio*100:.1f}% of max)")

    # Step 7: 裁剪最终区域
    regions = []
    full_img = Image.fromarray(np.array(gray)).convert("RGB")
    for seq, r in enumerate(kept):
        bbox = r["bbox"]
        crop = full_img.crop(bbox)
        filename = f"crop_{seq:03d}.png"
        crop.save(os.path.join(output_dir, filename))

        draw.rectangle(bbox, outline="blue", width=3)
        draw.text((bbox[0] + 2, bbox[1] + 2), str(seq), fill="blue")

        regions.append({"index": r["index"], "bbox": bbox, "area": r["area"], "file": filename})
        print(f"  保留区域[{seq}](原索引{r['index']}): bbox={bbox}, area={r['area']}px, cells={r['cells']}")

    viz.save(os.path.join(output_dir, "page_grid_viz.png"))
    print(f"有效区域: {len(regions)} 个")
    print(f"可视化图: {os.path.join(output_dir, 'page_grid_viz.png')}")
    print(f"黑白二值图: {os.path.join(output_dir, 'page_binary.png')}")

    return regions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="网格BFS分割测试")
    parser.add_argument("input", help="PDF文件路径")
    parser.add_argument("--output-dir", default="./out_segments", help="输出目录")
    parser.add_argument("--page", type=int, default=0, help="页码")
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI, help="渲染DPI")
    parser.add_argument("--cell-size", type=int, default=DEFAULT_CELL_SIZE, help="网格大小(px)")
    parser.add_argument("--min-cells", type=int, default=DEFAULT_MIN_CELLS, help="最小连通格子数")
    parser.add_argument("--min-area", type=int, default=DEFAULT_MIN_AREA, help="最小区域面积(px)")
    parser.add_argument("--min-area-ratio", type=float, default=DEFAULT_MIN_AREA_RATIO, help="最小区域相对面积比")
    parser.add_argument("--max-area-ratio", type=float, default=DEFAULT_MAX_AREA_RATIO, help="最大区域面积占比,0~1")
    parser.add_argument("--erode-size", type=int, default=DEFAULT_ERODE_SIZE, help="腐蚀核大小,0=不腐蚀")
    parser.add_argument("--border-margin", type=int, default=DEFAULT_BORDER_MARGIN, help="边缘擦除宽度(px),0=不擦除")
    args = parser.parse_args()

    segment(
        args.input, args.output_dir,
        page=args.page, dpi=args.dpi,
        cell_size=args.cell_size, min_cells=args.min_cells,
        min_area=args.min_area, min_area_ratio=args.min_area_ratio,
        max_area_ratio=args.max_area_ratio,
        erode_size=args.erode_size,
        border_margin=args.border_margin,
    )
