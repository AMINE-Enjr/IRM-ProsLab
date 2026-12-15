"""Groupes fixés avant le réglage des méthodes."""
DEVELOPPEMENT = ("prostate_00", "prostate_01", "prostate_02", "prostate_41")
SANS_TZ = {"prostate_18", "prostate_32"}


def groupes(cas, par_zone=False):
    """Séparer les cas de réglage des cas d'évaluation."""
    admissibles = set(cas)
    if par_zone:
        admissibles -= SANS_TZ
    dev = admissibles.intersection(DEVELOPPEMENT)
    return sorted(dev), sorted(admissibles - dev)
