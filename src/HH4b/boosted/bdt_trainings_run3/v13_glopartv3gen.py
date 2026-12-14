"""v13_glopartv3 with the GloParT-v3 generic mass.

Identical to v13_glopartv3 (same features, order and padding masks), except that the H1/H2
four-vectors and H1Mass use the generic regressed mass ``bbFatJetParT3massGeneric`` in place of
``bbFatJetParT3massX2p``. Select with --bdt-config / --config-name v13_glopartv3gen; models trained
with it must run inference with it, and PostProcess must load the same mass
(--mass-branch bbFatJetParT3massGeneric), so the JMS/JMR-shifted columns the key_map points to exist.
"""

from __future__ import annotations

from HH4b.boosted.bdt_trainings_run3 import v13_glopartv3 as _base

MASS_STR = "bbFatJetParT3massGeneric"
FEATURES = list(_base.FEATURES)


def bdt_dataframe(events, key_map=lambda x: x):
    """Make dataframe with BDT inputs (v13_glopartv3 with the generic mass)."""
    return _base.bdt_dataframe(events, key_map, mass_str=MASS_STR)
