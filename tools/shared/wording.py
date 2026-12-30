def counted(number, noun):
    return f"{number} {noun}{'' if number == 1 else 's'}"


def late_or_early(seconds, or_more=False):
    return f"{abs(seconds):.2f} s {'or more ' if or_more else ''}{'late' if seconds > 0 else 'early'}"
