from __future__ import annotations

import heapq
from os import PathLike
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree


MaskInput = np.ndarray | str | PathLike[str]


def _read_road_mask(predicted_mask: MaskInput) -> np.ndarray:
    """Return True for white road pixels in a black-and-white mask."""
    if isinstance(predicted_mask, (str, PathLike)):
        mask = cv2.imread(str(predicted_mask), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Could not read predicted road mask: {predicted_mask}")
    else:
        mask = np.asarray(predicted_mask)

    if mask.ndim == 3:
        mask = np.max(mask, axis=2)
    if mask.ndim != 2 or mask.size == 0:
        raise ValueError("Predicted road mask must be a non-empty 2D or 3-channel image.")

    threshold = 0.5 if float(np.max(mask)) <= 1.0 else 127.0
    return mask > threshold


def _nearest_white_pixel(
    road_mask: np.ndarray,
    point_xy: tuple[int, int],
    road_tree: cKDTree,
    white_pixels_xy: np.ndarray,
) -> tuple[tuple[int, int], float]:
    height, width = road_mask.shape
    if len(point_xy) != 2:
        raise ValueError("Each point must be an (x, y) coordinate.")

    x = int(np.clip(round(float(point_xy[0])), 0, width - 1))
    y = int(np.clip(round(float(point_xy[1])), 0, height - 1))
    distance, index = road_tree.query((x, y), k=1)
    pixel = white_pixels_xy[int(index)]
    return (int(pixel[0]), int(pixel[1])), float(distance)


def _astar_on_white_pixels(
    road_mask: np.ndarray,
    start_xy: tuple[int, int],
    end_xy: tuple[int, int],
) -> tuple[list[tuple[int, int]], float] | None:
    """Find the shortest 8-neighbor path while stepping only on white pixels."""
    height, width = road_mask.shape
    sx, sy = start_xy
    ex, ey = end_xy

    def heuristic(x: int, y: int) -> float:
        return float(np.hypot(ex - x, ey - y))

    frontier = [(heuristic(sx, sy), 0.0, sx, sy)]
    best_cost = {(sx, sy): 0.0}
    previous: dict[tuple[int, int], tuple[int, int]] = {}
    moves = (
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, np.sqrt(2.0)), (1, -1, np.sqrt(2.0)),
        (-1, 1, np.sqrt(2.0)), (1, 1, np.sqrt(2.0)),
    )

    while frontier:
        _, current_cost, x, y = heapq.heappop(frontier)
        if current_cost > best_cost.get((x, y), np.inf):
            continue
        if (x, y) == (ex, ey):
            path = [(x, y)]
            while path[-1] != (sx, sy):
                path.append(previous[path[-1]])
            path.reverse()
            return path, current_cost

        for dx, dy, step_cost in moves:
            nx_, ny_ = x + dx, y + dy
            if not (0 <= nx_ < width and 0 <= ny_ < height):
                continue
            if not road_mask[ny_, nx_]:
                continue

            new_cost = current_cost + step_cost
            if new_cost < best_cost.get((nx_, ny_), np.inf):
                best_cost[(nx_, ny_)] = new_cost
                previous[(nx_, ny_)] = (x, y)
                heapq.heappush(
                    frontier,
                    (new_cost + heuristic(nx_, ny_), new_cost, nx_, ny_),
                )

    return None


def _astar_with_black_gaps(
    road_mask: np.ndarray,
    start_xy: tuple[int, int],
    end_xy: tuple[int, int],
    black_pixel_penalty: float = 5.0,
) -> tuple[list[tuple[int, int]], float, int]:
    """Fallback search that permits black pixels but strongly prefers white roads."""
    height, width = road_mask.shape
    sx, sy = start_xy
    ex, ey = end_xy

    def heuristic(x: int, y: int) -> float:
        return float(np.hypot(ex - x, ey - y))

    moves = (
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, np.sqrt(2.0)), (1, -1, np.sqrt(2.0)),
        (-1, 1, np.sqrt(2.0)), (1, 1, np.sqrt(2.0)),
    )
    frontier = [(heuristic(sx, sy), 0.0, sx, sy)]
    best_cost = {(sx, sy): 0.0}
    previous: dict[tuple[int, int], tuple[int, int]] = {}

    while frontier:
        _, current_cost, x, y = heapq.heappop(frontier)
        if current_cost > best_cost.get((x, y), np.inf):
            continue
        if (x, y) == (ex, ey):
            path = [(x, y)]
            while path[-1] != (sx, sy):
                path.append(previous[path[-1]])
            path.reverse()
            distance = sum(
                float(np.hypot(b[0] - a[0], b[1] - a[1]))
                for a, b in zip(path, path[1:])
            )
            black_pixels = sum(not road_mask[py, px] for px, py in path[1:])
            return path, distance, int(black_pixels)

        for dx, dy, step_distance in moves:
            nx_, ny_ = x + dx, y + dy
            if not (0 <= nx_ < width and 0 <= ny_ < height):
                continue

            pixel_cost = 1.0 if road_mask[ny_, nx_] else black_pixel_penalty
            new_cost = current_cost + step_distance * pixel_cost
            if new_cost < best_cost.get((nx_, ny_), np.inf):
                best_cost[(nx_, ny_)] = new_cost
                previous[(nx_, ny_)] = (x, y)
                heapq.heappush(
                    frontier,
                    (new_cost + heuristic(nx_, ny_), new_cost, nx_, ny_),
                )

    # The finite image grid is 8-connected, so this is only a defensive fallback.
    return [start_xy, end_xy], float(np.hypot(ex - sx, ey - sy)), 0


def find_shortest_road_path(
    predicted_mask: MaskInput,
    start_xy: tuple[int, int],
    end_xy: tuple[int, int],
    overlay_rgb: np.ndarray | None = None,
    allow_component_jump: bool = False,
) -> tuple[dict[str, Any], np.ndarray]:
    """
    Snap start/end to their nearest white pixels; if white roads are disconnected, use a penalized black-pixel gap.

    The optional overlay_rgb and allow_component_jump arguments are kept for
    compatibility with the current Streamlit call. If no all-white path exists,
    the fallback allows the route to cross black pixels at a higher cost.
    """
    del allow_component_jump

    road_mask = _read_road_mask(predicted_mask)
    yx = np.argwhere(road_mask)
    if len(yx) == 0:
        result = {
            "found": False,
            "path": [],
            "distance_px": 0.0,
            "start_node": None,
            "end_node": None,
            "message": "Predicted mask mein koi white road pixel nahi mila.",
        }
        base = (
            np.asarray(overlay_rgb).copy()
            if overlay_rgb is not None
            else np.zeros((*road_mask.shape, 3), dtype=np.uint8)
        )
        return result, base

    white_pixels_xy = yx[:, ::-1].astype(np.int32)
    road_tree = cKDTree(white_pixels_xy)
    start_node, start_snap_distance = _nearest_white_pixel(
        road_mask, start_xy, road_tree, white_pixels_xy
    )
    end_node, end_snap_distance = _nearest_white_pixel(
        road_mask, end_xy, road_tree, white_pixels_xy
    )

    base_result = {
        "found": False,
        "path": [],
        "distance_px": 0.0,
        "start_node": start_node,
        "end_node": end_node,
        "start_snap_distance_px": round(start_snap_distance, 2),
        "end_snap_distance_px": round(end_snap_distance, 2),
    }
    search_result = _astar_on_white_pixels(road_mask, start_node, end_node)
    if search_result is not None:
        path, distance = search_result
        result = {
            **base_result,
            "found": True,
            "path": path,
            "distance_px": round(distance, 2),
            "used_black_pixels": 0,
            "message": "Shortest path found on connected white road pixels.",
        }
    else:
        path, distance, black_pixels = _astar_with_black_gaps(
            road_mask, start_node, end_node
        )
        result = {
            **base_result,
            "found": True,
            "path": path,
            "distance_px": round(distance, 2),
            "used_black_pixels": black_pixels,
            "message": (
                f"White roads were disconnected; route crossed "
                f"{black_pixels} black pixels to reconnect."
            ),
        }

    if overlay_rgb is None:
        base = np.repeat((road_mask.astype(np.uint8) * 255)[:, :, None], 3, axis=2)
    else:
        base = np.asarray(overlay_rgb).copy()
        if base.shape != (*road_mask.shape, 3):
            raise ValueError("overlay_rgb must match the mask size and have 3 channels.")

    if result["found"] and len(result["path"]) > 1:
        points = np.asarray(result["path"], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(base, [points], isClosed=False, color=(0, 0, 255), thickness=3)
    if result["start_node"] is not None:
        cv2.circle(base, result["start_node"], 5, (0, 255, 0), -1)
    if result["end_node"] is not None:
        cv2.circle(base, result["end_node"], 5, (255, 0, 0), -1)

    return result, base