import cv2
import numpy as np


class OpticalFlowTracker:
    def __init__(self, max_corners=200, min_points=12, blur_threshold=50.0):
        self.max_corners = max_corners
        self.min_points = min_points
        self.blur_threshold = blur_threshold
        self.prev_gray = None
        self.prev_points = None
        self.corners = None

    def initialize(self, frame, corners):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.corners = np.asarray(corners, dtype=np.float32).reshape(4, 2)

        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.fillConvexPoly(mask, self.corners.astype(np.int32), 255)

        points = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.max_corners,
            qualityLevel=0.01,
            minDistance=5,
            blockSize=7,
            mask=mask
        )

        if points is None or len(points) < self.min_points:
            self.reset()
            return False

        if not self._spatially_valid(points.reshape(-1, 2), self.corners):
            self.reset()
            return False

        self.prev_gray = gray
        self.prev_points = points
        return True

    def reset(self):
        self.prev_gray = None
        self.prev_points = None
        self.corners = None

    def _spatially_valid(self, points, corners):
        if len(points) < self.min_points:
            return False

        x, y, w, h = cv2.boundingRect(
            corners.astype(np.float32)
        )

        if w <= 0 or h <= 0:
            return False

        local_x = np.clip(
            ((points[:, 0] - x) / w * 3).astype(int), 0, 2
        )
        local_y = np.clip(
            ((points[:, 1] - y) / h * 3).astype(int), 0, 2
        )

        occupied = len(set(zip(local_x.tolist(), local_y.tolist())))

        hull = cv2.convexHull(points.astype(np.float32))
        coverage = cv2.contourArea(hull) / max(
            cv2.contourArea(corners.astype(np.float32)), 1.0
        )

        return occupied >= 5 and coverage >= 0.08

    def _corners_valid(self, old_corners, new_corners):
        if not np.all(np.isfinite(new_corners)):
            return False

        old_area = abs(cv2.contourArea(old_corners.astype(np.float32)))
        new_area = abs(cv2.contourArea(new_corners.astype(np.float32)))

        if old_area < 1 or new_area < 1:
            return False

        ratio = new_area / old_area

        if ratio < 0.65 or ratio > 1.55:
            return False

        h, w = self.prev_gray.shape[:2]

        if np.any(new_corners[:, 0] < -0.15 * w):
            return False

        if np.any(new_corners[:, 0] > 1.15 * w):
            return False

        if np.any(new_corners[:, 1] < -0.15 * h):
            return False

        if np.any(new_corners[:, 1] > 1.15 * h):
            return False

        return cv2.isContourConvex(
            new_corners.astype(np.float32).reshape(-1, 1, 2)
        )

    def _blur_score(self, gray):
        x, y, w, h = cv2.boundingRect(self.corners.astype(np.float32))
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(gray.shape[1], x + w), min(gray.shape[0], y + h)
        if x2 <= x1 or y2 <= y1:
            return 0.0
        roi = gray[y1:y2, x1:x2]
        mask = np.zeros(roi.shape, dtype=np.uint8)
        local_corners = self.corners - np.array([x1, y1], dtype=np.float32)
        cv2.fillConvexPoly(mask, local_corners.astype(np.int32), 255)
        laplacian = cv2.Laplacian(roi, cv2.CV_64F)
        values = laplacian[mask > 0]
        if values.size == 0:
            return 0.0
        return float(values.var())

    def update(self, frame):
        if self.prev_gray is None or self.prev_points is None:
            return False, None, {'reason': 'tracker_not_initialized'}

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur_score = self._blur_score(gray)
        if not hasattr(self, "_blur_log_count"):
            self._blur_log_count = 0
        self._blur_log_count += 1
        if True:
            print(f"BLUR SCORE: {blur_score:.2f} (threshold={self.blur_threshold})")
        if blur_score < self.blur_threshold:
            return True, self.corners.copy(), {
                "blurred": True,
                "blur_score": blur_score,
                "points": int(len(self.prev_points)),
                "inliers": 0,
                "reprojection_error": 0.0
            }

        new_points, status, errors = cv2.calcOpticalFlowPyrLK(
            self.prev_gray,
            gray,
            self.prev_points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                30,
                0.01
            )
        )

        if new_points is None or status is None:
            return False, None, {'reason': 'optical_flow_failed'}

        status = status.reshape(-1).astype(bool)

        if errors is None:
            errors = np.zeros(len(status))
        else:
            errors = errors.reshape(-1)

        old_all = self.prev_points.reshape(-1, 2)
        new_all = new_points.reshape(-1, 2)

        valid = status & (errors < 20.0)

        old_good = old_all[valid]
        new_good = new_all[valid]

        if len(new_good) < self.min_points:
            return False, None, {
                'points': int(len(new_good)),
                'reason': 'too_few_points'
            }

        H, inlier_mask = cv2.findHomography(
            old_good,
            new_good,
            cv2.RANSAC,
            3.0
        )

        if H is None or inlier_mask is None:
            return False, None, {'reason': 'homography_failed'}

        inliers = inlier_mask.reshape(-1).astype(bool)

        old_inliers = old_good[inliers]
        new_inliers = new_good[inliers]

        inlier_count = int(np.count_nonzero(inliers))

        if inlier_count < self.min_points:
            return False, None, {
                'points': int(len(new_good)),
                'inliers': inlier_count,
                'reason': 'too_few_inliers'
            }

        if not self._spatially_valid(old_inliers, self.corners):
            return False, None, {
                'points': int(len(new_good)),
                'inliers': inlier_count,
                'reason': 'poor_spatial_distribution'
            }

        projected = cv2.perspectiveTransform(
            old_inliers.reshape(-1, 1, 2),
            H
        ).reshape(-1, 2)

        reprojection_error = float(
            np.mean(
                np.linalg.norm(
                    projected - new_inliers,
                    axis=1
                )
            )
        )

        updated_corners = cv2.perspectiveTransform(
            self.corners.reshape(-1, 1, 2),
            H
        ).reshape(4, 2)

        if reprojection_error > 5.0:
            return False, None, {
                'points': int(len(new_good)),
                'inliers': inlier_count,
                'reprojection_error': reprojection_error,
                'reason': 'high_reprojection_error'
            }

        if not self._corners_valid(self.corners, updated_corners):
            return False, None, {
                'points': int(len(new_good)),
                'inliers': inlier_count,
                'reprojection_error': reprojection_error,
                'reason': 'invalid_grid_geometry'
            }

        if not self._spatially_valid(new_inliers, updated_corners):
            return False, None, {
                'points': int(len(new_good)),
                'inliers': inlier_count,
                'reprojection_error': reprojection_error,
                'reason': 'poor_updated_distribution'
            }

        self.corners = updated_corners
        self.prev_gray = gray
        self.prev_points = new_inliers.reshape(
            -1, 1, 2
        ).astype(np.float32)

        if len(self.prev_points) < 50:
            mask = np.zeros(gray.shape, dtype=np.uint8)

            cv2.fillConvexPoly(
                mask,
                updated_corners.astype(np.int32),
                255
            )

            extra = cv2.goodFeaturesToTrack(
                gray,
                maxCorners=self.max_corners,
                qualityLevel=0.01,
                minDistance=5,
                blockSize=7,
                mask=mask
            )

            if extra is not None:
                combined = np.concatenate(
                    [self.prev_points, extra],
                    axis=0
                )
                self.prev_points = combined[:self.max_corners]

        metrics = {
            'points': int(len(new_good)),
            'inliers': inlier_count,
            'reprojection_error': reprojection_error
        }

        return True, updated_corners, metrics