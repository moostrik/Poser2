"""The camera's box around a lost player's last pose, plain arithmetic on plain values, so its source runs in the crop
Script."""


def pose_box(points):
    """The box around a pose's points, (x, y, score) each: (x0, y0, x1, y1); a point without a score is nowhere, and
    points that span no box give None."""
    xs = [x for x, _, score in points if score > 0.0]
    ys = [y for _, y, score in points if score > 0.0]
    if not xs or min(xs) == max(xs) or min(ys) == max(ys):
        return None
    return min(xs), min(ys), max(xs), max(ys)
