import math
def pooled_stats(m1, s1, n1, m2, s2, n2):
    # m1, s1, n1: mean, sample sd, size of group 1
    # m2, s2, n2: mean, sample sd, size of group 2
    # return (combined_mean, combined_sd)
    total_n = n1 + n2
    combined_mean = (n1 * m1 + n2 * m2) / total_n
    within = (n1 - 1) * s1**2 + (n2 - 1) * s2**2
    between = (
        n1 * (m1 - combined_mean)**2
        + n2 * (m2 - combined_mean)**2
    )
    combined_sd = math.sqrt((within + between) / (total_n - 1))
    return (combined_mean, combined_sd)
