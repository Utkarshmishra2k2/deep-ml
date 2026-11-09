from statistics import harmonic_mean

def average_speed(speeds):
    # speeds: one per leg, in km/h; every leg is the same distance
    # return one speed for the whole trip
    return harmonic_mean(speeds)
