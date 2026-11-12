import math

def spread(values):
    # values: a list of numbers
    # return how spread out they are (0 if all the same)
    centre = sum(values) / len(values)
    return math.sqrt(
        sum((value - centre) ** 2 for value in values) / len(values)
    )