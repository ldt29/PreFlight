"""Benchmark-wide periodic review cadence; event and safety reviews are separate."""

def periodic_review(chunk):
    if type(chunk) is not int or chunk < 0:
        raise ValueError('chunk must be a nonnegative integer')
    return chunk % 8 == 0
