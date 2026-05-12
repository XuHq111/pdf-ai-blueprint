"""基于网格BFS的工程图零件区域分割模块"""
import os
import logging
from collections import deque

import numpy as np
from PIL import Image, ImageDraw

from .config import (
    GRID_CELL_SIZE, GRID_MIN_CELLS, GRID_MIN_AREA, GRID_MIN_AREA_RATIO, GRID_MAX_AREA_RATIO,
    GRID_BORDER_MARGIN, GRID_BLACK_THRESHOLD, GRID_BLACK_RATIO,
)

logger = logging.getLogger(__name__)


def _mask_border(arr: np.ndarray, margin: int) -> np.ndarray:
    """将图像最外围 margin 像素置为白色（255），擦除扫描件图框线"""
    result = arr.copy()
    h, w = result.shape
    if margin > 0:
        result[:margin, :] = 255
    if margin > 0 and h > margin:
        result[h - margin:, :] = 255
    if margin > 0 and h > 2 * margin:
        result[margin:h - margin, :margin] = 255
    if margin > 0 and h > 2 * margin and w > margin:
        result[margin:h - margin, w - margin:] = 255
    return result


def _make_grid(arr: np.ndarray, cell_size: int) -> np.ndarray:
    """将图像划分为网格，标记每个格子是否含黑色内容。"""
    h, w = arr.shape
    rows, cols = h // cell_size + 1, w // cell_size + 1
    grid = np.zeros((rows, cols), dtype=bool)

    for r in range(rows):
        for c in range(cols):
            y1, y2 = r * cell_size, min((r + 1) * cell_size, h)
            x1, x2 = c * cell_size, min((c + 1) * cell_size, w)
            cell = arr[y1:y2, x1:x2]
            grid[r, c] = (cell < GRID_BLACK_THRESHOLD).mean() > GRID_BLACK_RATIO

    return grid, h, w, rows, cols


def _bfs_clusters(grid: np.ndarray) -> list[list[tuple[int, int]]]:
    """8邻域BFS找出所有连通区域。"""
    rows, cols = grid.shape
    visited = np.zeros_like(grid, dtype=bool)
    clusters = []

    for r in range(rows):
        for c in range(cols):
            if grid[r, c] and not visited[r, c]:
                cluster = []
                q = deque([(r, c)])
                visited[r, c] = True
                while q:
                    cr, cc = q.popleft()
                    cluster.append((cr, cc))
                    for dr, dc in [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]:
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < rows and 0 <= nc < cols:
                            if grid[nr, nc] and not visited[nr, nc]:
                                visited[nr, nc] = True
                                q.append((nr, nc))
                clusters.append(cluster)

    return clusters


def _cluster_to_bbox(cluster: list[tuple[int, int]], cell_size: int, img_w: int, img_h: int) -> list[int]:
    """格子聚类 → 绝对像素 bbox（不包含 padding）"""
    min_r = min(r for r, c in cluster)
    max_r = max(r for r, c in cluster)
    min_c = min(c for r, c in cluster)
    max_c = max(c for r, c in cluster)

    x1 = max(0, min_c * cell_size)
    y1 = max(0, min_r * cell_size)
    x2 = min(img_w, (max_c + 1) * cell_size)
    y2 = min(img_h, (max_r + 1) * cell_size)

    return [x1, y1, x2, y2]


def segment_regions(image: Image.Image, output_dir: str) -> list[dict]:
    """对图像进行网格BFS分割，返回归一化坐标区域列表。

    Args:
        image: RGB 或灰度 PIL.Image
        output_dir: 输出目录（调试用中间产物保存于此）

    Returns:
        List[dict]: [{"type": "region", "bbox": [x1,y1,x2,y2](归一化0~1)}, ...]
    """
    os.makedirs(output_dir, exist_ok=True)

    # Step 1: 转灰度
    gray = image.convert("L")
    arr = np.array(gray)
    img_h, img_w = arr.shape

    # Step 2: 预处理 —— 擦除外围图框线
    arr_clean = _mask_border(arr, margin=GRID_BORDER_MARGIN)
    logger.info("边缘擦除: %dpx", GRID_BORDER_MARGIN)

    # 保存分析用二值图
    binary = Image.fromarray(arr_clean).point(lambda p: 255 if p > GRID_BLACK_THRESHOLD else 0)
    binary.save(os.path.join(output_dir, "page_binary.png"))

    # Step 3: 网格化 + BFS聚类
    grid, _, _, rows, cols = _make_grid(arr_clean, GRID_CELL_SIZE)
    clusters = _bfs_clusters(grid)
    logger.info("BFS聚类: %d个连通区域", len(clusters))

    # Step 4: 聚类 → bbox，过滤
    total_area = img_w * img_h
    max_area = total_area * GRID_MAX_AREA_RATIO
    candidates = []

    for i, cluster in enumerate(clusters):
        n_cells = len(cluster)
        if n_cells < GRID_MIN_CELLS:
            continue
        bbox_abs = _cluster_to_bbox(cluster, GRID_CELL_SIZE, img_w, img_h)
        area = (bbox_abs[2] - bbox_abs[0]) * (bbox_abs[3] - bbox_abs[1])
        if area < GRID_MIN_AREA:
            continue
        if area > max_area:
            logger.info("丢弃巨块区域[%d]: area=%d (超过%.0f%%页面)", i, area, GRID_MAX_AREA_RATIO * 100)
            continue
        candidates.append({"index": i, "bbox_abs": bbox_abs, "area": area, "cells": n_cells})

    # Step 5: 去重 —— 小区域被大区域包含则丢弃
    candidates.sort(key=lambda r: r["area"], reverse=True)
    kept = []
    for r in candidates:
        x1, y1, x2, y2 = r["bbox_abs"]
        contained = False
        for k in kept:
            kx1, ky1, kx2, ky2 = k["bbox_abs"]
            if kx1 <= x1 and ky1 <= y1 and kx2 >= x2 and ky2 >= y2:
                logger.debug("丢弃区域[%d]: 被区域[%d]包含", r["index"], k["index"])
                contained = True
                break
        if not contained:
            kept.append(r)

    # Step 5.5: 相对面积过滤
    if kept and GRID_MIN_AREA_RATIO > 0:
        max_kept_area = kept[0]["area"]
        min_rel_area = max_kept_area * GRID_MIN_AREA_RATIO
        before = len(kept)
        kept = [r for r in kept if r["area"] >= min_rel_area]
        logger.info("相对面积过滤: 丢弃%d个区域 (<%.1f%% of max)", before - len(kept), GRID_MIN_AREA_RATIO * 100)

    # Step 6: 生成可视化图 + 归一化坐标
    viz = gray.convert("RGB")
    draw = ImageDraw.Draw(viz)

    # 画网格
    for r_idx in range(rows):
        for c_idx in range(cols):
            if grid[r_idx, c_idx]:
                x1 = c_idx * GRID_CELL_SIZE
                y1 = r_idx * GRID_CELL_SIZE
                draw.rectangle([x1, y1, x1 + GRID_CELL_SIZE, y1 + GRID_CELL_SIZE],
                               outline="red", width=1)

    regions = []
    for r in kept:
        x1, y1, x2, y2 = r["bbox_abs"]
        # 归一化
        bbox_norm = [x1 / img_w, y1 / img_h, x2 / img_w, y2 / img_h]

        draw.rectangle([x1, y1, x2, y2], outline="blue", width=3)
        draw.text((x1 + 2, y1 + 2), str(len(regions)), fill="blue")

        regions.append({"type": "region", "bbox": bbox_norm})

    viz.save(os.path.join(output_dir, "page_grid_viz.png"))
    logger.info("分割完成: %d个有效区域", len(regions))

    return regions
