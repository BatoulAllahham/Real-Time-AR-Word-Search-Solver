import cv2
import numpy as np


class OpticalFlowTracker:
    def __init__(self, max_corners=200, min_points=12):
        self.max_corners = max_corners
        self.min_points = min_points
        self.prev_gray = None
        self.prev_points = None
        self.corners = None

    def initialize(self, frame, corners):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.corners = np.asarray(corners, dtype=np.float32).reshape(4, 2)
        mask = np.zeros(gray.shape, dtype=np.uint8)
        polygon = self.corners.astype(np.int32)
        cv2.fillConvexPoly(mask, polygon, 255)
        points = cv2.goodFeaturesToTrack(
            gray, maxCorners=self.max_corners,
            qualityLevel=0.01, minDistance=5,
            blockSize=7, mask=mask
        )
        if points is None or len(points) < self.min_points:
            self.reset()
            return False
        self.prev_gray = gray
        self.prev_points = points
        return True

    def reset(self):
        self.prev_gray = None
        self.prev_points = None
        self.corners = None

    def update(self, frame):
        if self.prev_gray is None or self.prev_points is None:
            return False, None, None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        new_points, status, errors = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.prev_points, None,
            winSize=(21, 21), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        )
        if new_points is None or status is None:
            return False, None, None

        status = status.reshape(-1).astype(bool)
        errors = errors.reshape(-1) if errors is not None else np.zeros(len(status))
        old_good = self.prev_points.reshape(-1, 2)[status]
        new_good = new_points.reshape(-1, 2)[status]
        error_good = errors[status]
        valid = error_good < 20.0
        old_good = old_good[valid]
        new_good = new_good[valid]

        if len(new_good) < self.min_points:
            return False, None, {'points': len(new_good)}

        H, inlier_mask = cv2.findHomography(
            old_good, new_good, cv2.RANSAC, 3.0
        )
        if H is None or inlier_mask is None:
            return False, None, {'points': len(new_good)}

        inliers = inlier_mask.reshape(-1).astype(bool)
        if np.count_nonzero(inliers) < self.min_points:
            return False, None, {'points': int(np.count_nonzero(inliers))}

        projected = cv2.perspectiveTransform(
            old_good[inliers].reshape(-1, 1, 2), H
        ).reshape(-1, 2)
        reprojection_error = float(np.mean(
            np.linalg.norm(projected - new_good[inliers], axis=1)
        ))
        updated_corners = cv2.perspectiveTransform(
            self.corners.reshape(-1, 1, 2), H
        ).reshape(4, 2)

        self.corners = updated_corners
        self.prev_gray = gray
        self.prev_points = new_good[inliers].reshape(-1, 1, 2).astype(np.float32)

        if len(self.prev_points) < 50:
            mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.fillConvexPoly(mask, updated_corners.astype(np.int32), 255)
            extra = cv2.goodFeaturesToTrack(
                gray, maxCorners=self.max_corners,
                qualityLevel=0.01, minDistance=5,
                blockSize=7, mask=mask
            )
            if extra is not None:
                self.prev_points = np.concatenate(
                    [self.prev_points, extra], axis=0
                )[:self.max_corners]

        metrics = {
            'points': int(len(new_good)),
            'inliers': int(np.count_nonzero(inliers)),
            'reprojection_error': reprojection_error
        }
        if reprojection_error > 5.0:
            return False, None, metrics

        return True, updated_corners, metrics
