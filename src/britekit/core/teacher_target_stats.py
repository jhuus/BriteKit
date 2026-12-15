"""Summarize exported teacher scores on the training store's positive labels."""

import logging
from numbers import Integral

import numpy as np


class TeacherTargetStats:
    def __init__(self, codes, labels, row_count):
        if labels is not None and len(labels) != row_count:
            raise ValueError("Training labels must match the number of segments")
        self.codes = codes
        self.labels = labels
        self.count = np.zeros(len(codes), dtype=np.int64)
        self.segment_peak = np.zeros(len(codes))
        self.frame_peak = np.zeros(len(codes))
        self.has_frames = False

    def update(self, rows, segments, frames):
        if self.labels is None:
            return
        batch_rows = []
        columns = []
        for local, row in enumerate(rows):
            for column in set(self.labels[row]):
                if not isinstance(column, Integral) or not 0 <= column < len(
                    self.codes
                ):
                    raise ValueError(
                        f"Invalid training class index {column} in row {row}"
                    )
                batch_rows.append(local)
                columns.append(column)
        if not columns:
            return
        np.add.at(self.count, columns, 1)
        np.maximum.at(self.segment_peak, columns, segments[batch_rows, columns])
        if frames is not None:
            self.has_frames = True
            peaks = frames[batch_rows, columns].max(axis=1)
            np.maximum.at(self.frame_peak, columns, peaks)

    def summary(self):
        result = {}
        for i in np.flatnonzero(self.count):
            code = self.codes[i]
            stats = {
                "positive_segments": int(self.count[i]),
                "segment_max": float(self.segment_peak[i]),
            }
            if self.has_frames:
                stats["frame_max"] = float(self.frame_peak[i])
            for key in ("segment_max", "frame_max"):
                if stats.get(key) == 0:
                    logging.warning(
                        "Class %s: %s is zero across all %d labeled positive segments",
                        code,
                        key,
                        self.count[i],
                    )
            result[code] = stats
        return result
