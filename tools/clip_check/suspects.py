class Suspects:
    def __init__(self):
        self.moments = []

    def add(self, start, end, worst, kind, text, weight, confidence):
        self.moments.append(
            {
                "from": round(max(0, float(start)), 2),
                "to": round(float(end), 2),
                "at": round(float(worst), 2),
                "kind": kind,
                "text": text,
                "confidence": confidence,
                "weight": round(float(weight), 2),
            }
        )

    def in_time_order(self):
        return sorted(self.moments, key=lambda moment: moment["from"])


def flagged_ranges(flags, times, shortest=0):
    ranges = []
    first = None
    for i, flagged in enumerate([*flags, False]):
        if flagged and first is None:
            first = i
        elif not flagged and first is not None:
            if times[i - 1] - times[first] >= shortest - 1e-6:
                ranges.append((first, i - 1))
            first = None
    return ranges


def index_of_largest(values, first, last):
    return first + int(values[first : last + 1].argmax())
