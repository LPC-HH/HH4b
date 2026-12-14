from __future__ import annotations

import pickle
import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import hist
import numpy as np
import pandas as pd
from hist import Hist
from sklearn.metrics import roc_curve

from HH4b import plotting, utils
from HH4b.hh_vars import (
    LUMI,
    bg_keys,
    data_key,
    jec_shifts,
    jecs,
    jmsr,
    jmsr_keys,
    jmsr_res,
    jmsr_shifts,
    jmsr_values,
    sig_keys,
    sig_keys_ggf,
    sig_keys_vbf,
    syst_keys,
    ttbarsfs_decorr_ggfbdt_bins,
    ttbarsfs_decorr_txbb_bins,
    ttbarsfs_decorr_vbfbdt_bins,
    txbb_strings,
    txbbsfs_decorr_pt_bins,
    txbbsfs_decorr_txbb_wps,
    years,
)

# define ShapeVar (label and bins for a given variable)
from HH4b.utils import ShapeVar, Syst, check_get_jec_var


@dataclass
class Region:
    cuts: dict = None
    label: str = None


HLTs = {
    "2022": [
        "AK8PFJet380_SoftDropMass30",
        "AK8PFJet250_SoftDropMass40_PFAK8ParticleNetBB0p35",
        "AK8PFJet425_SoftDropMass40",
    ],
    "2022EE": [
        "AK8PFJet380_SoftDropMass30",
        "AK8PFJet250_SoftDropMass40_PFAK8ParticleNetBB0p35",
        "AK8PFJet425_SoftDropMass40",
    ],
    "2023": [
        "AK8PFJet380_SoftDropMass30",
        "AK8PFJet250_SoftDropMass40_PFAK8ParticleNetBB0p35",
        "AK8PFJet230_SoftDropMass40_PNetBB0p06",
        "AK8PFJet400_SoftDropMass40",
        "AK8PFJet425_SoftDropMass40",
    ],
    "2023BPix": [
        "AK8PFJet380_SoftDropMass30",
        "AK8PFJet230_SoftDropMass40_PNetBB0p06",
        "AK8PFJet400_SoftDropMass40",
        "AK8PFJet425_SoftDropMass40",
    ],
    "2024": [
        "AK8PFJet380_SoftDropMass30",
        "AK8PFJet230_SoftDropMass40_PNetBB0p06",
        "AK8PFJet400_SoftDropMass30",
        "AK8PFJet425_SoftDropMass30",
    ],
    "2025": [
        "AK8PFJet380_SoftDropMass30",
        "AK8PFJet230_SoftDropMass40_PNetBB0p06",
        "AK8PFJet400_SoftDropMass30",
        "AK8PFJet425_SoftDropMass30",
    ],
}


columns_to_load_default = [
    ("weight", 1),
    ("event", 1),
    ("run", 1),
    ("luminosityBlock", 1),
    ("MET_pt", 1),
    ("bbFatJetPt", 2),
    ("bbFatJetEta", 2),
    ("bbFatJetPhi", 2),
    ("bbFatJetMsd", 2),
    ("bbFatJetTau3OverTau2", 2),
    ("VBFJetPt", 2),
    ("VBFJetEta", 2),
    ("VBFJetPhi", 2),
    ("VBFJetMass", 2),
    ("AK4JetAwayPt", 2),
    ("AK4JetAwayEta", 2),
    ("AK4JetAwayPhi", 2),
    ("AK4JetAwayMass", 2),
]

columns_to_load = {
    "pnet-legacy": columns_to_load_default
    + [
        ("bbFatJetPNetTXbbLegacy", 2),
        ("bbFatJetPNetPXbbLegacy", 2),
        ("bbFatJetPNetPQCD0HFLegacy", 2),
        ("bbFatJetPNetPQCD1HFLegacy", 2),
        ("bbFatJetPNetPQCD2HFLegacy", 2),
        ("bbFatJetPNetMassLegacy", 2),
        ("bbFatJetPNetTXbb", 2),
        ("bbFatJetPNetMass", 2),
    ],
    "pnet-v12": columns_to_load_default
    + [
        ("bbFatJetPNetTXbb", 2),
        ("bbFatJetPNetMass", 2),
        ("bbFatJetPNetQCD0HF", 2),
        ("bbFatJetPNetQCD1HF", 2),
        ("bbFatJetPNetQCD2HF", 2),
    ],
    "glopart-v2": columns_to_load_default
    + [
        ("bbFatJetParTTXbb", 2),
        ("bbFatJetParTPXbb", 2),
        ("bbFatJetParTmassVis", 2),
        ("bbFatJetParTPQCD0HF", 2),
        ("bbFatJetParTPQCD1HF", 2),
        ("bbFatJetParTPQCD2HF", 2),
        ("bbFatJetrawFactor", 2),
    ],
    "glopart-v3": columns_to_load_default
    + [
        ("bbFatJetParT3TXbb", 2),
        ("bbFatJetParT3PQCD", 2),
        ("bbFatJetParT3PXbb", 2),
        ("bbFatJetParT3massGeneric", 2),
        ("bbFatJetParT3massX2p", 2),
        ("bbFatJetrawFactor", 2),
    ],
}

filters_to_apply = {
    "pnet-legacy": [
        [
            ("('bbFatJetPt', '0')", ">=", 250),
            ("('bbFatJetPt', '1')", ">=", 250),
            ("('bbFatJetPNetMassLegacy', '0')", "<=", 250),
            ("('bbFatJetPNetMassLegacy', '1')", "<=", 250),
            ("('bbFatJetPNetMassLegacy', '0')", ">=", 60),
            ("('bbFatJetPNetMassLegacy', '1')", ">=", 60),
        ],
    ],
    "pnet-v12": [
        [
            ("('bbFatJetPt', '0')", ">=", 250),
            ("('bbFatJetPt', '1')", ">=", 250),
            ("('bbFatJetMsd', '0')", "<=", 250),
            ("('bbFatJetMsd', '1')", "<=", 250),
            ("('bbFatJetMsd', '0')", ">=", 30),
            ("('bbFatJetMsd', '1')", ">=", 30),
        ],
    ],
    "glopart-v2": [
        [
            ("('bbFatJetPt', '0')", ">=", 250),
            ("('bbFatJetPt', '1')", ">=", 250),
        ],
    ],
    # ParT v3: same pT preselection as v2
    "glopart-v3": [
        [
            ("('bbFatJetPt', '0')", ">=", 250),
            ("('bbFatJetPt', '1')", ">=", 250),
            # ("('bbFatJetParT3massX2p', '0')", ">=", 60),
            # ("('bbFatJetParT3massX2p', '1')", ">=", 60),
        ],
    ],
}

load_columns_syst = [
    ("weight_pileupDown", 1),
    ("weight_pileupUp", 1),
    ("weight_FSRPartonShowerDown", 1),
    ("weight_FSRPartonShowerUp", 1),
    ("weight_ISRPartonShowerDown", 1),
    ("weight_ISRPartonShowerUp", 1),
]

for jshift in jec_shifts:
    load_columns_syst += [
        (f"bbFatJetPt_{jshift}", 2),
        (f"VBFJetPt_{jshift}", 2),
    ]

for jshift in jmsr_shifts:
    load_columns_syst += [
        (f"bbFatJetParTmassVis_{jshift}", 2),
    ]
load_columns_syst += [("bbFatJetParTmassVis_raw", 2)]

# JES/JER shifts of the VBF jet mass, the AK4-away jets and the MET: read where the skims have them,
# filled by fill_ak4_jec_shifts where they do not
load_columns_syst_ak4 = [
    col
    for jshift in jec_shifts
    for col in [
        (f"VBFJetMass_{jshift}", 2),
        (f"AK4JetAwayPt_{jshift}", 2),
        (f"AK4JetAwayMass_{jshift}", 2),
        (f"MET_pt_{jshift}", 1),
    ]
]

# load scale weights for ttbar
load_columns_ttbar = [
    ("scale_weights", 6),
]

# TODO: remove after analysis
load_columns_ttbar_gen = [
    ("GenTopPt", 2),
    ("GenTopEta", 2),
    ("GenTopPhi", 2),
    ("GenTopMass", 2),
    ("GenTopW0Pt", 1),
    ("GenTopW0Eta", 1),
    ("GenTopW0Phi", 1),
    ("GenTopW0Mass", 1),
    ("GenTopW1Pt", 1),
    ("GenTopW1Eta", 1),
    ("GenTopW1Phi", 1),
    ("GenTopW1Mass", 1),
    ("bbFatJetTopMatch", 2),
    ("bbFatJetTopMatchIndex", 2),
    ("bbFatJetNumBMatchedTop1", 2),
    ("bbFatJetNumBMatchedTop2", 2),
    ("bbFatJetNumQMatchedTop1", 2),
    ("bbFatJetNumQMatchedTop2", 2),
]

# load scale and pdf weights for ggf signal
load_columns_ggf = [
    ("scale_weights", 6),
    ("pdf_weights", 103),
    ("single_weight_genweight", 1),
    ("GenHiggsPt", 2),
    ("GenHiggsEta", 2),
    ("GenHiggsPhi", 2),
    ("GenHiggsMass", 2),
]

# load scale and pdf weights for vbf signal (missing alpha_s variations)
load_columns_vbf = [
    ("scale_weights", 6),
    ("pdf_weights", 101),
    ("single_weight_genweight", 1),
    ("GenHiggsPt", 2),
    ("GenHiggsEta", 2),
    ("GenHiggsPhi", 2),
    ("GenHiggsMass", 2),
]

# only the BG MC samples that are used in the fits
fit_bgs = ["ttbar", "vhtobb", "zz", "nozzdiboson", "vjets", "tthtobb"]
fit_mcs = sig_keys + fit_bgs


def get_weight_shifts(txbb_version: str, bdt_version: str):
    """Get weight shifts for systematics"""

    weight_shifts = {
        "ttbarSF_pTjj": Syst(samples=["ttbar"], label="ttbar SF pTjj", years=years + ["2022-2023"]),
        "ttbarSF_tau32": Syst(
            samples=["ttbar"], label="ttbar SF tau32", years=years + ["2022-2023"]
        ),
        "trigger": Syst(samples=sig_keys + bg_keys, label="Trigger", years=years + ["2022-2023"]),
        "pileup": Syst(samples=fit_mcs, label="Pileup", years=years + ["2022-2023"]),
        "scale": Syst(
            samples=sig_keys + ["ttbar"],
            label="QCDScaleAcc",
            years=years + ["2022-2023"],
        ),
        "pdf": Syst(samples=sig_keys, label="PDFAcc", years=years + ["2022-2023"]),
        "ISRPartonShower": Syst(
            samples=fit_mcs, label="ISR Parton Shower", years=years + ["2022-2023"]
        ),
        "FSRPartonShower": Syst(
            samples=fit_mcs, label="FSR Parton Shower", years=years + ["2022-2023"]
        ),
    }

    ttsf_xbb_bins = ttbarsfs_decorr_txbb_bins.get(
        txbb_version, ttbarsfs_decorr_txbb_bins["glopart-v2"]
    )
    ttsf_ggfbdtshape_bins = ttbarsfs_decorr_ggfbdt_bins.get(
        bdt_version, ttbarsfs_decorr_ggfbdt_bins["25Feb5_v13_glopartv2_rawmass"]
    )
    TXbb_pt_corr_bins = txbbsfs_decorr_pt_bins.get(
        txbb_version, txbbsfs_decorr_pt_bins["glopart-v2"]
    )
    TXbb_wps = txbbsfs_decorr_txbb_wps.get(txbb_version, txbbsfs_decorr_txbb_wps["glopart-v2"])

    for i in range(len(ttsf_xbb_bins) - 1):
        weight_shifts[f"ttbarSF_Xbb_bin_{ttsf_xbb_bins[i]}_{ttsf_xbb_bins[i+1]}"] = Syst(
            samples=["ttbar"],
            label=f"ttbar SF Xbb bin [{ttsf_xbb_bins[i]}, {ttsf_xbb_bins[i+1]}]",
            years=years + ["2022-2023"],
        )

    for i in range(len(ttsf_ggfbdtshape_bins) - 1):
        weight_shifts[
            f"ttbarSF_ggF_BDT_bin_{ttsf_ggfbdtshape_bins[i]}_{ttsf_ggfbdtshape_bins[i+1]}"
        ] = Syst(
            samples=["ttbar"],
            label=f"ttbar SF ggF BDT bin [{ttsf_ggfbdtshape_bins[i]}, {ttsf_ggfbdtshape_bins[i+1]}]",
            years=years + ["2022-2023"],
        )

    if bdt_version in ttbarsfs_decorr_vbfbdt_bins:
        ttsf_vbfbdtshape_bins = ttbarsfs_decorr_vbfbdt_bins[bdt_version]
        for i in range(len(ttsf_vbfbdtshape_bins) - 1):
            weight_shifts[
                f"ttbarSF_VBF_BDT_bin_{ttsf_vbfbdtshape_bins[i]}_{ttsf_vbfbdtshape_bins[i+1]}"
            ] = Syst(
                samples=["ttbar"],
                label=f"ttbar SF VBF BDT bin [{ttsf_vbfbdtshape_bins[i]}, {ttsf_vbfbdtshape_bins[i+1]}]",
                years=years + ["2022-2023"],
            )

    for wp in TXbb_wps:
        for j in range(len(TXbb_pt_corr_bins[wp]) - 1):
            weight_shifts[
                f"TXbbSF_uncorrelated_{wp}_pT_bin_{TXbb_pt_corr_bins[wp][j]}_{TXbb_pt_corr_bins[wp][j+1]}"
            ] = Syst(
                samples=sig_keys + ["vhtobb", "zz", "novhhtobb", "tthtobb", "vjets", "nozzdiboson"],
                label=f"TXbb SF uncorrelated {wp}, pT bin [{TXbb_pt_corr_bins[wp][j]}, {TXbb_pt_corr_bins[wp][j+1]}]",
                years=years + ["2022-2023"],
            )
    return weight_shifts


def _sum_over_years(templates: dict[str, dict[str, Hist]], years: list[str], key: str) -> Hist:
    """Sum ``templates[year][key]`` over ``years``, tolerating per-year Sample-axis
    differences. The Sample axes are unioned (preserving first-seen order); each year
    is realigned to that union with missing samples zero-filled (so a sample present
    only in some years, e.g. ``qcd`` absent from 2024/2025, sums over the years that
    have it). Mismatched non-Sample axes (e.g. binning) still raise via the sum."""
    hists = [templates[year][key] for year in years]

    union = list(hists[0].axes[0])
    seen = set(union)
    for h in hists[1:]:
        for sample in h.axes[0]:
            if sample not in seen:
                seen.add(sample)
                union.append(sample)

    aligned = [
        h if list(h.axes[0]) == union else utils.align_sample_axis(h, union, fill_missing=True)
        for h in hists
    ]
    return sum(aligned)


def combine_templates(
    templates: dict[str, dict[str, Hist]],
    years: list[str],
    region: str,
    shift: str | None = None,
) -> Hist:
    """Sum a region's per-year templates into a single plot-ready histogram.

    Weight-based systematics are stored as ``{sample}_{shift}_{up,down}`` Sample
    categories inside the nominal histogram, so for those (and for the nominal,
    ``shift=None``) this just sums across ``years``.

    JEC/JMSR systematics (``shift`` in ``jecs`` or ``jmsr``) live in separate
    per-year histograms keyed ``{region}_{shift}_{up,down}``; those are summed
    across years, their samples renamed to ``{sample}_{shift}_{up,down}``, and
    concatenated onto the nominal histogram so that ``plotting.sigErrRatioPlot``
    can find the up/down categories.
    """
    nominal = _sum_over_years(templates, years, region)

    if shift is None or (shift not in jecs and shift not in jmsr):
        return nominal

    combined = [nominal]
    for direction in ["up", "down"]:
        shifted = _sum_over_years(templates, years, f"{region}_{shift}_{direction}")
        combined.append(utils.rename_sample_axis(shifted, f"_{shift}_{direction}"))

    return utils.combine_hists(*combined)


def shift_available(
    templates: dict[str, dict[str, Hist]],
    years: list[str],
    region: str,
    shift: str,
    sample: str,
) -> bool:
    """Whether ``combine_templates`` can build ``shift`` for ``region``/``sample``.

    JEC/JMSR shifts need ``{region}_{shift}_{up,down}`` histograms present for every
    year; weight shifts need the ``{sample}_{shift}_{up,down}`` Sample categories in
    the nominal histogram. Lets a driver skip systematics absent from a template set
    (e.g. a JES variation that was never produced).
    """
    if shift in jecs or shift in jmsr:
        return all(
            f"{region}_{shift}_up" in templates[year]
            and f"{region}_{shift}_down" in templates[year]
            for year in years
        )
    nominal = templates[years[0]][region]
    return f"{sample}_{shift}_up" in nominal.axes[0]


def get_shape_systematics(
    weight_shifts: dict,
    sample: str,
    include_jec: bool = True,
    include_jmsr: bool = True,
) -> list[str]:
    """List the systematic shift names applicable to ``sample`` for shape plots.

    Returns the weight shifts whose ``samples`` include ``sample``, followed by
    the JEC and/or JMSR shift names.
    """
    shifts = [wshift for wshift, wsyst in weight_shifts.items() if sample in wsyst.samples]
    if include_jec:
        shifts += list(jecs)
    if include_jmsr:
        shifts += list(jmsr)
    return shifts


def compute_jmsr_variations(
    templ: Hist,
    sample_name: str,
    year: str,
    mass_obs: str = "bbFatJetParTmassVis",
) -> dict[str, Hist]:
    """Morph a 1D mass template with the JMS/JMR scale & resolution values.

    Applies ``smorph`` to produce the nominally-smeared template plus the JMS and
    JMR up/down variations for ``year``, returning a dict keyed ``nominal``,
    ``jms_up``, ``jms_down``, ``jmr_up``, ``jmr_down``. This is the reusable form
    of the JMS/JMR morphing cross-check from ``CombineTemplates.ipynb``.
    """
    # smorph pulls in rhalphalib (MorphHistW2), which is not a core/CI dependency
    from HH4b.postprocessing.datacardHelpers import smorph  # noqa: PLC0415

    jms = jmsr_values[mass_obs]["JMS"][year]
    jmr = jmsr_values[mass_obs]["JMR"][year]
    return {
        "nominal": smorph(templ, sample_name, jms["nom"], jmr["nom"]),
        "jms_up": smorph(templ, sample_name, jms["up"], jmr["nom"]),
        "jms_down": smorph(templ, sample_name, jms["down"], jmr["nom"]),
        "jmr_up": smorph(templ, sample_name, jms["nom"], jmr["up"]),
        "jmr_down": smorph(templ, sample_name, jms["nom"], jmr["down"]),
    }


def load_run3_samples(
    input_dir: str,
    year: str,
    samples_run3: dict[str, list[str]],
    reorder_txbb: bool,
    load_systematics: bool,
    txbb_version: str,
    scale_and_smear: bool,
    mass_str: str,
    bdt_version: str,
    load_bdt_scores: bool = True,
    extra_columns: list[tuple[str, int]] | None = None,
    ptqq_stitch: utils.PtqqStitch | None = None,
    jmsr_correct: bool = False,
    jmsr_year: str | None = None,
    override_dir: str | list[str] | None = None,
    zz4b_replace: utils.ZZ4bReplace | None = None,
    ak4away_assignment: str = "exclusive",
    mc_year: str | None = None,
):
    """Load the Run-3 samples of one year with the analysis columns and filters.

    ``ptqq_stitch`` (opt-in, PostProcess --vjets-stitch) is passed on to ``utils.load_samples``,
    which then stitches the open-ended 2024 V+jets Bin-PTQQ samples; None loads them as they are.

    ``override_dir`` (opt-in, PostProcess --override-tag / --zz4b-tag) is passed on to
    ``utils.load_samples``: the sample directories of those skim tags replace the same-named ones of
    ``input_dir`` (a list: later tags win).

    ``zz4b_replace`` (opt-in, PostProcess --zz4b-tag) is passed on to ``utils.load_samples``, which
    then takes ZZ -> bbbb from ZZto4B-1Jets instead of the inclusive ZZ (``utils.ZZ4bReplace``);
    None loads them as they are.

    ``mc_year`` (TODO(mc-sharing): remove once 2025 has MC of its own): the year the MC is used
    for if it is not ``year`` (2025 from the 2024 skims); passed on to ``utils.load_samples``, which
    then applies that year's jet veto map and, for 2025, its pileup weights.

    ``ak4away_assignment``: "exclusive" (default) keeps the skim's AK4 jets away from the bb jets;
    "shared" gives the second bb jet the AK4 jet the skimmer chose before it stopped sharing one
    between the two bb jets (``utils.ak4away_shared_assignment``), for every sample.

    ``jmsr_correct`` (opt-in; PostProcess turns it on for glopart-v3 unless --no-glopartv3-jmsr)
    applies JMS/JMR to ``mass_str`` of every MC sample in ``syst_keys`` (all MC except QCD, the
    samples the skimmer corrects for GloParT-v2) with ``jmsr_correct_mass``, using the values of
    ``jmsr_year`` (default ``year``; differs for 2025 MC read from the 2024 skim). Data and QCD MC
    are never changed.
    """
    assert txbb_version in [
        "pnet-v12",
        "pnet-legacy",
        "glopart-v2",
        "glopart-v3",
    ], "txbb_version parameter must be pnet-v12, pnet-legacy, glopart-v2, glopart-v3"

    txbb_str = txbb_strings[txbb_version]
    filters = filters_to_apply[txbb_version]
    # Re-instantiate lists to avoid mutating global variables
    load_columns = list(columns_to_load[txbb_version])
    if extra_columns:
        load_columns += extra_columns
    load_columns_systematics = list(load_columns_syst)
    # `load_columns_syst` hardcodes the glopart-v2 visible-mass name for the JMSR-shifted
    # mass columns (bbFatJetParTmassVis_{JMS,JMR}_{up,down}, _raw).  Other taggers name the
    # shifted mass after their regressed-mass string (glopart-v3 -> bbFatJetParT3massX2p), so
    # swap in the correct name -- otherwise a --templates load errors on the missing v2 column.
    if mass_str != "bbFatJetParTmassVis":
        load_columns_systematics = [
            c for c in load_columns_systematics if not str(c[0]).startswith("bbFatJetParTmassVis")
        ]
        load_columns_systematics += [(f"{mass_str}_{jshift}", 2) for jshift in jmsr_shifts]
        load_columns_systematics += [(f"{mass_str}_raw", 2)]
    if load_bdt_scores:
        load_columns += [
            ("bdt_score", 1),
            ("bdt_score_vbf", 1),
        ]
        if load_systematics:
            for jshift in jec_shifts + jmsr_shifts:
                load_columns_systematics += [
                    (f"bdt_score_{jshift}", 1),
                    (f"bdt_score_vbf_{jshift}", 1),
                ]

    # add HLTs to load columns
    load_columns_year = load_columns + [(hlt, 1) for hlt in HLTs[year]]

    # JMS/JMR at load time starts from the uncorrected mass, so the MC samples it corrects also read
    # the skim's "<mass>_raw" (already in load_columns_systematics when systematics are loaded)
    load_columns_jmsr = (
        [(f"{mass_str}_raw", 2)]
        if jmsr_correct
        and not (load_systematics and (f"{mass_str}_raw", 2) in load_columns_systematics)
        else []
    )

    samples_syst_ggf = {
        sample: samples_run3[year][sample]
        for sample in samples_run3[year]
        if (sample in syst_keys and sample in sig_keys_ggf)
    }
    samples_syst_vbf = {
        sample: samples_run3[year][sample]
        for sample in samples_run3[year]
        if (sample in syst_keys and sample in sig_keys_vbf)
    }
    samples_ttbar = {
        sample: samples_run3[year][sample] for sample in samples_run3[year] if (sample == "ttbar")
    }
    samples_syst_bg = {
        sample: samples_run3[year][sample]
        for sample in samples_run3[year]
        if (sample in syst_keys and sample not in sig_keys + ["ttbar"])
    }
    samples_nosyst = {
        sample: samples_run3[year][sample]
        for sample in samples_run3[year]
        if sample not in syst_keys
    }

    optional_syst_columns = (
        utils.format_columns(load_columns_syst_ak4) if load_systematics else None
    )

    # load ggf samples
    events_dict_syst_ggf = {
        **utils.load_samples(
            input_dir,
            samples_syst_ggf,
            year,
            filters=filters,
            columns=utils.format_columns(
                (
                    load_columns_year + load_columns_systematics + load_columns_ggf
                    if load_systematics
                    else load_columns_year
                )
                + load_columns_jmsr
            ),
            optional_columns=optional_syst_columns,
            reorder_txbb=reorder_txbb,
            txbb_str=txbb_str,
            ptqq_stitch=ptqq_stitch,
            override_dir=override_dir,
            zz4b_replace=zz4b_replace,
            mc_year=mc_year,
            variations=True,
            weight_shifts=get_weight_shifts(txbb_version, bdt_version),
        ),
    }

    # load vbf samples
    events_dict_syst_vbf = {
        **utils.load_samples(
            input_dir,
            samples_syst_vbf,
            year,
            filters=filters,
            columns=utils.format_columns(
                (
                    load_columns_year + load_columns_systematics + load_columns_vbf
                    if load_systematics
                    else load_columns_year
                )
                + load_columns_jmsr
            ),
            optional_columns=optional_syst_columns,
            reorder_txbb=reorder_txbb,
            txbb_str=txbb_str,
            ptqq_stitch=ptqq_stitch,
            override_dir=override_dir,
            zz4b_replace=zz4b_replace,
            mc_year=mc_year,
            variations=True,
            weight_shifts=get_weight_shifts(txbb_version, bdt_version),
        ),
    }

    # load ttbar samples
    events_dict_ttbar = {
        **utils.load_samples(
            input_dir,
            samples_ttbar,
            year,
            filters=filters,
            # TODO: remove load_columns_ttbar_gen after analysis
            columns=utils.format_columns(
                (
                    load_columns_year
                    + load_columns_systematics
                    + load_columns_ttbar
                    + load_columns_ttbar_gen
                    if load_systematics
                    else load_columns_year + load_columns_ttbar_gen
                )
                + load_columns_jmsr
            ),
            optional_columns=optional_syst_columns,
            reorder_txbb=reorder_txbb,
            txbb_str=txbb_str,
            ptqq_stitch=ptqq_stitch,
            override_dir=override_dir,
            zz4b_replace=zz4b_replace,
            mc_year=mc_year,
            variations=True,
            weight_shifts=get_weight_shifts(txbb_version, bdt_version),
        ),
    }

    # load bkg samples that need systematics
    events_dict_syst_bg = {
        **utils.load_samples(
            input_dir,
            samples_syst_bg,
            year,
            filters=filters,
            columns=utils.format_columns(
                (
                    load_columns_year + load_columns_systematics
                    if load_systematics
                    else load_columns_year
                )
                + load_columns_jmsr
            ),
            optional_columns=optional_syst_columns,
            reorder_txbb=reorder_txbb,
            txbb_str=txbb_str,
            ptqq_stitch=ptqq_stitch,
            override_dir=override_dir,
            zz4b_replace=zz4b_replace,
            mc_year=mc_year,
            variations=True,
            weight_shifts=get_weight_shifts(txbb_version, bdt_version),
        ),
    }

    # load samples that do not need systematics (e.g. data)
    events_dict_nosyst = {
        **utils.load_samples(
            input_dir,
            samples_nosyst,
            year,
            filters=filters,
            columns=utils.format_columns(load_columns_year),
            reorder_txbb=reorder_txbb,
            txbb_str=txbb_str,
            ptqq_stitch=ptqq_stitch,
            override_dir=override_dir,
            zz4b_replace=zz4b_replace,
            mc_year=mc_year,
            variations=False,
        ),
    }

    # every MC except QCD (syst_keys), loaded with the systematics; data and QCD MC are in
    # events_dict_nosyst
    events_dicts_mc_except_qcd = [
        events_dict_ttbar,
        events_dict_syst_bg,
        events_dict_syst_ggf,
        events_dict_syst_vbf,
    ]

    if load_systematics:
        for events_dict_mc in events_dicts_mc_except_qcd:
            for key in events_dict_mc:
                events_dict_mc[key] = fill_ak4_jec_shifts(events_dict_mc[key], key)

    if jmsr_correct:
        if scale_and_smear:
            raise ValueError("jmsr_correct and scale_and_smear both re-derive the mass; pick one")
        # data and QCD MC are never corrected
        for events_dict_mc in events_dicts_mc_except_qcd:
            for key, events in events_dict_mc.items():
                jmsr_correct_mass(
                    events, jmsr_year if jmsr_year is not None else year, mass_str, key
                )
                print(f"JMS/JMR applied to {mass_str} of {key} ({jmsr_year or year} values)")

    if scale_and_smear:
        # re-run scaling and smearing of mass variables
        events_dict_syst_bg = scale_smear_mass(events_dict_syst_bg, year, mass_str)
        events_dict_syst_ggf = scale_smear_mass(events_dict_syst_ggf, year, mass_str)
        events_dict_syst_vbf = scale_smear_mass(events_dict_syst_vbf, year, mass_str)

    events_dict = {
        **events_dict_nosyst,
        **events_dict_ttbar,
        **events_dict_syst_bg,
        **events_dict_syst_ggf,
        **events_dict_syst_vbf,
    }

    if ak4away_assignment not in utils.AK4AWAY_ASSIGNMENTS:
        raise ValueError(f"ak4away_assignment must be one of {utils.AK4AWAY_ASSIGNMENTS}")
    if ak4away_assignment == "shared":
        for key, events in events_dict.items():
            n = utils.ak4away_shared_assignment(events)
            print(f"{key}: shared AK4-away assignment, {n} of {len(events)} events changed")

    return events_dict


def fill_ak4_jec_shifts(events: pd.DataFrame, key: str) -> pd.DataFrame:
    """The JES/JER shifts of ``load_columns_syst_ak4`` for the events of skims made before they were
    saved (the columns are missing, or NaN for the rows of such skims). The VBF jet mass follows
    from its saved shifted pT, since the jets' CorrectedJetsFactory scales pT and mass by the same
    factor; the AK4-away jets and the MET keep their nominal values, as before."""
    fallback = {}
    for jshift in jec_shifts:
        for i in range(2):
            pt = events[("VBFJetPt", i)].to_numpy()
            ratio = np.divide(
                events[(f"VBFJetPt_{jshift}", i)].to_numpy(), pt, out=np.ones(len(pt)), where=pt > 0
            )
            fallback[(f"VBFJetMass_{jshift}", i)] = events[("VBFJetMass", i)].to_numpy() * ratio
            for var in ["AK4JetAwayPt", "AK4JetAwayMass"]:
                fallback[(f"{var}_{jshift}", i)] = events[(var, i)].to_numpy()
        fallback[(f"MET_pt_{jshift}", 0)] = events[("MET_pt", 0)].to_numpy()

    filled, missing_cols = set(), {}
    for col, vals in fallback.items():
        if col not in events.columns:
            missing_cols[col] = vals
            filled.add(col[0].rsplit("_", 2)[0])
        elif events[col].isna().any():
            events[col] = events[col].fillna(pd.Series(vals, index=events.index))
            filled.add(col[0].rsplit("_", 2)[0])
    if missing_cols:
        events = pd.concat([events, pd.DataFrame(missing_cols, index=events.index)], axis=1)
    if filled:
        print(
            f"{key}: JES/JER shifts of {', '.join(sorted(filled))} not in (all of) the skims: VBF "
            "jet mass from its shifted pT, AK4-away jets and MET nominal"
        )
    return events


def jmsr_correct_mass(
    events: pd.DataFrame, year: str, mass_str: str, key: str, seed: int = 42
) -> None:
    """Apply JMS/JMR to the regressed mass ``mass_str`` of one MC frame (sample ``key``), in place.

    Used for a mass the skimmer leaves uncorrected (GloParT-v3 ``bbFatJetParT3massX2p`` in the v15
    skims: the skimmer applies JMS/JMR only to ``ParTmassVis``). JMR is a resolution scaling
    (sigma_new = JMR * sigma_MC), applied with the morphing formula of ``scale_smear_mass``: one
    standard-normal draw s per jet from ``np.random.default_rng(seed)`` over the frame as loaded,
    and, starting from the uncorrected mass m (the skim's ``<mass>_raw``),

        m(JMS, JMR) = m * JMS * (1 + s * sqrt(max(JMR^2 - 1, 0)) * sigma_res / m)

    i.e. m * JMS plus a Gaussian smear of width JMS * sqrt(JMR^2 - 1) * sigma_res, with
    sigma_res = ``jmsr_res[mass_str][key]``. The nominal mass uses (JMS_nom, JMR_nom), JMS_x uses
    (JMS_x, JMR_nom) and JMR_x uses (JMS_nom, JMR_x), with the values ``jmsr_values[mass_str]`` of
    ``year``. Without smearing (JMR <= 1) the mass is exactly m * JMS, so JMS = JMR = 1 returns m
    bit for bit; at m = 0 the smear term takes its limit JMS * s * sqrt(JMR^2 - 1) * sigma_res. The
    JMS/JMR-shifted columns are written only where the frame has them (loaded with systematics).
    Raises if the skim's nominal mass already differs from ``<mass>_raw``, i.e. the skimmer corrected
    it and this would apply it twice (every column is derived from ``<mass>_raw``, so a second call
    on a frame this function already corrected gives the same result).
    """
    vals = jmsr_values[mass_str]
    raw_key = f"{mass_str}_raw"
    if raw_key not in events:
        raise KeyError(f"{raw_key} not loaded: the uncorrected mass is needed for JMS/JMR")
    x = events[raw_key].to_numpy(copy=True)
    if not np.array_equal(x, events[mass_str].to_numpy(), equal_nan=True):
        raise ValueError(
            f"{mass_str} differs from {raw_key}: the skim is already JMS/JMR-corrected, so the "
            "postprocessing correction would apply it twice (use --no-glopartv3-jmsr)"
        )

    rng = np.random.default_rng(seed=seed)
    random_smear = rng.standard_normal(size=x.shape)

    def _scale_smear(jms: float, jmr: float) -> np.ndarray:
        smear = np.sqrt(max(jmr * jmr - 1, 0))
        if smear == 0:
            return x * jms
        res = jmsr_res[mass_str][key]
        with np.errstate(divide="ignore", invalid="ignore"):
            mass = x * jms * (1 + random_smear * smear * res / x)
        return np.where(x == 0, jms * random_smear * smear * res, mass)

    jms_nom = vals["JMS"][year]["nom"]
    jmr_nom = vals["JMR"][year]["nom"]
    factors = {"": (jms_nom, jmr_nom)}
    for shift in ["up", "down"]:
        factors[f"JMS_{shift}"] = (vals["JMS"][year][shift], jmr_nom)
        factors[f"JMR_{shift}"] = (jms_nom, vals["JMR"][year][shift])

    for jshift, (jms, jmr) in factors.items():
        col = mass_str if jshift == "" else f"{mass_str}_{jshift}"
        if col in events:
            mass = _scale_smear(jms, jmr)
            for i in range(mass.shape[1]):
                events[(col, i)] = mass[:, i]


def scale_smear_mass(
    events_dict: dict[str, pd.DataFrame], year: str, mass_str: str, morphing_formula: bool = False
):
    jms_nom = jmsr_values[mass_str]["JMS"][year]["nom"]
    jmr_nom = jmsr_values[mass_str]["JMR"][year]["nom"]
    rng = np.random.default_rng(seed=42)

    # formula for smearing and scaling
    for key, events in events_dict.items():
        if key in jmsr_keys:
            print(f"scaling and smearing mass for {key} {year}")
            x = events[f"{mass_str}_raw"].to_numpy(copy=True)
            random_smear = rng.standard_normal(size=x.shape)
            x_smear = x * jms_nom
            x_smear *= (
                (1 + random_smear * np.sqrt(jmr_nom * jmr_nom - 1) * jmsr_res[mass_str][key] / x)
                if morphing_formula
                else (1 + random_smear * max(jmr_nom - 1, 0))
            )

            for i in range(2):
                events[(mass_str, i)] = x_smear[:, i]
            for skey in jmsr:
                for shift in ["up", "down"]:
                    if skey == "JMS":
                        jms = jmsr_values[mass_str]["JMS"][year][shift]
                        jmr = jmr_nom
                    else:
                        jms = jms_nom
                        jmr = jmsr_values[mass_str]["JMR"][year][shift]
                    x_smear = x * jms
                    x_smear *= (
                        (1 + random_smear * np.sqrt(jmr * jmr - 1) * jmsr_res[mass_str][key] / x)
                        if morphing_formula
                        else (1 + random_smear * max(jmr - 1, 0))
                    )
                    for i in range(2):
                        events[(f"{mass_str}_{skey}_{shift}", i)] = x_smear[:, i]
    return events_dict


def get_evt_testing(inferences_dir, key):
    evt_file = Path(f"{inferences_dir}/evt_{key}.npy")
    if evt_file.is_file():
        evt_list = np.load(f"{inferences_dir}/evt_{key}.npy")
    else:
        evt_list = None
    return evt_list


def combine_run3_samples(
    events_dict_years: dict[str, dict[str, pd.DataFrame]],
    processes: list[str],
    bg_keys: list[str] = None,
    weight_key: str = "weight",
    scale_processes: dict = None,  # processes which are temporarily on certain eras, e.g {"hh4b": ["2022EE", "2023"]}
    years_run3: list[str] = years,
):
    # create combined datasets
    lumi_total = np.sum([LUMI[year] for year in years_run3])
    print(f"All years {years_run3}: {lumi_total}")

    if scale_processes is None:
        scale_processes = {}

    events_combined = {}
    scaled_by = {}
    for key in processes:
        if key not in scale_processes:
            combined = pd.concat(
                [
                    events_dict_years[year][key]
                    for year in years_run3
                    if key in events_dict_years[year]
                ]
            )
        else:
            # only eras where this process was actually loaded (sample availability
            # drifts across years, e.g. some VBF kappa points); keep the concat and
            # the lumi-scale denominator consistent with what is really present
            present_years = [
                year
                for year in scale_processes[key]
                if year in years_run3 and key in events_dict_years[year]
            ]
            if not present_years:
                print(f"WARNING: {key} not present in any of {scale_processes[key]}; skipping")
                continue
            combined = pd.concat([events_dict_years[year][key].copy() for year in present_years])
            lumi_scale = lumi_total / np.sum([LUMI[year] for year in present_years])
            print(f"LUMI available: {np.sum([LUMI[year] for year in present_years])}")
            scaled_by[key] = lumi_scale
            print(f"Concatenate {present_years}, scaling {key} by {lumi_scale:.2f}")
            combined[weight_key] = combined[weight_key] * lumi_scale

        events_combined[key] = combined

    # combine ttbar
    if "ttbar" in processes and "ttlep" in processes:
        events_combined["ttbar"] = pd.concat([events_combined["ttbar"], events_combined["ttlep"]])
        events_combined.pop("ttlep")
        if bg_keys:
            bg_keys.remove("ttlep")

    return events_combined, scaled_by


def make_rocs(
    events_dict: dict[str, pd.DataFrame],
    scores_key: str,
    weight_key: str,
    sig_key: str,
    bg_keys: list[str],
    jshift: str = "",
):
    rocs = {}
    for bkg in [*bg_keys, "merged"]:
        if bkg != "merged":
            scores_roc = np.concatenate(
                [
                    events_dict[sig_key][check_get_jec_var(scores_key, jshift)],
                    events_dict[bkg][scores_key],
                ]
            )
            scores_true = np.concatenate(
                [
                    np.ones(len(events_dict[sig_key])),
                    np.zeros(len(events_dict[bkg])),
                ]
            )
            scores_weights = np.concatenate(
                [events_dict[sig_key][weight_key], events_dict[bkg][weight_key]]
            )
            fpr, tpr, thresholds = roc_curve(scores_true, scores_roc, sample_weight=scores_weights)
        else:
            scores_roc = np.concatenate(
                [events_dict[sig_key][check_get_jec_var(scores_key, jshift)]]
                + [events_dict[bg_key][scores_key] for bg_key in bg_keys]
            )
            scores_true = np.concatenate(
                [
                    np.ones(len(events_dict[sig_key])),
                    np.zeros(np.sum([len(events_dict[bg_key]) for bg_key in bg_keys])),
                ]
            )
            scores_weights = np.concatenate(
                [events_dict[sig_key][weight_key]]
                + [events_dict[bg_key][weight_key] for bg_key in bg_keys]
            )
            fpr, tpr, thresholds = roc_curve(scores_true, scores_roc, sample_weight=scores_weights)

        rocs[bkg] = {
            "fpr": fpr,
            "tpr": tpr,
            "thresholds": thresholds,
            "label": plotting.label_by_sample[bkg] if bkg != "merged" else "Combined",
        }

    return rocs


def _get_fill_data(
    events: pd.DataFrame,
    shape_vars: list[ShapeVar],
    jshift: str = "",
):
    return {
        shape_var.var: utils.get_feat(
            events,
            shape_var.var if jshift == "" else utils.check_get_jec_var(shape_var.var, jshift),
        )
        for shape_var in shape_vars
    }


def _get_qcdvar_hists(
    events: pd.DataFrame, shape_vars: list[ShapeVar], fill_data: dict, wshift: str
):
    """Get histograms for QCD scale and PDF variations"""
    wkey = f"{wshift}_weights"
    cols = sorted([int(col.split("_")[-1]) for col in events.columns if wkey in col])
    h = Hist(
        hist.axis.StrCategory([str(i) for i in cols], name="Sample"),
        *[shape_var.axis for shape_var in shape_vars],
        storage="weight",
    )

    for i in cols:
        h.fill(
            Sample=str(i),
            **fill_data,
            weight=events[f"{wkey}_{i}"],
        )
    return h


# PDF members of the signal samples: NNPDF3.1 NNLO, alpha_s(MZ) = 0.118, converted to 100 symmetric
# Hessian eigenvectors (mc_hessian): member 0 is the central PDF and members 1-100 the eigenvectors.
# The ggF samples (LHAPDF 325300-325402, NNPDF31_nnlo_as_0118_mc_hessian_pdfas) add alpha_s(MZ) =
# 0.116 and 0.120 as members 101 and 102; the VBF samples (LHAPDF 325500-325600, the 4-flavour set)
# have no alpha_s members.
N_PDF_EIGENVECTORS = 100


def _scale_envelope(nom_vals: np.ndarray, var_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """QCD scale up/down templates: per bin, the envelope of the six muR/muF variations and the
    nominal, as in HHLooper's prepare_card_SR_final.py (whose envelope starts at the nominal), so
    the up template is never below the nominal and the down template never above it."""
    return np.maximum(nom_vals, var_vals.max(axis=0)), np.minimum(nom_vals, var_vals.min(axis=0))


def _pdf_updown(nom_vals: np.ndarray, member_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """PDF (+ alpha_s) up/down templates per bin, as LHAPDF's ``PDFSet::uncertainty`` for a
    ``symmhessian(+as)`` set: the PDF uncertainty is the quadrature sum of the eigenvector members'
    differences to the central member, and the alpha_s pair adds its envelope around the central
    member (max - central up, central - min down) in quadrature. The relative uncertainties (to the
    central member; 0 where it is not positive, so empty bins give no NaN), capped at 100%, are
    applied to the nominal template."""
    n_members = len(member_vals)
    if n_members not in (N_PDF_EIGENVECTORS + 1, N_PDF_EIGENVECTORS + 3):
        raise ValueError(
            f"{n_members} PDF members; expected {N_PDF_EIGENVECTORS + 1} (central + eigenvectors) "
            f"or {N_PDF_EIGENVECTORS + 3} (+ the two alpha_s members)"
        )

    central = member_vals[0]
    err2_pdf = np.sum((member_vals[1 : N_PDF_EIGENVECTORS + 1] - central) ** 2, axis=0)
    err2_up, err2_down = err2_pdf, err2_pdf
    if n_members == N_PDF_EIGENVECTORS + 3:
        alphas = member_vals[N_PDF_EIGENVECTORS + 1 :]
        err2_up = err2_pdf + (np.maximum(central, alphas.max(axis=0)) - central) ** 2
        err2_down = err2_pdf + (central - np.minimum(central, alphas.min(axis=0))) ** 2

    positive = central > 0
    rel_up = np.divide(np.sqrt(err2_up), central, out=np.zeros_like(central), where=positive)
    rel_down = np.divide(np.sqrt(err2_down), central, out=np.zeros_like(central), where=positive)
    # cap at 100% uncertainty
    return nom_vals * (1 + np.clip(rel_up, 0, 1)), nom_vals * (1 - np.clip(rel_down, 0, 1))


def get_templates(
    events_dict: dict[str, pd.DataFrame],
    year: str,
    sig_keys: list[str],
    selection_regions: dict[str, Region],
    shape_vars: list[ShapeVar],
    systematics: dict,  # noqa: ARG001
    template_dir: str = "",
    bg_keys: list[str] = bg_keys,
    plot_dir: Path = "",
    prev_cutflow: pd.DataFrame | None = None,
    weight_key: str = "weight",
    plot_sig_keys: list[str] | None = None,
    sig_scale_dict: dict | None = None,
    weight_shifts: dict | None = None,
    jshift: str = "",
    plot_shifts: bool = False,
    pass_ylim: int | None = None,
    fail_ylim: int | None = None,
    blind_pass: bool = False,
    show: bool = False,
    energy: float = 13.6,
    blind: bool = True,
    all_hist_samples: list[str] | None = None,
) -> dict[str, Hist]:
    """
    (1) Makes histograms for each region in the ``selection_regions`` dictionary,
    (2) TODO: Applies the Txbb scale factor in the pass region,
    (3) TODO: Calculates trigger uncertainty,
    (4) Calculates weight variations if ``weight_shifts`` is not empty (and ``jshift`` is ""),
    (5) Takes JEC / JSMR shift into account if ``jshift`` is not empty,
    (6) Saves a plot of each (if ``plot_dir`` is not "").

    Args:
        selection_region (Dict[str, Dict]): Dictionary of ``Region``s including cuts and labels.
        bg_keys (list[str]): background keys to plot.

    Returns:
        Dict[str, Hist]: dictionary of templates, saved as hist.Hist objects.

    """
    # older skims (e.g. v12) may lack some signal benchmarks or use a different
    # naming (e.g. VBF CV-m2p12 vs CV-2p12) -> drop signals not actually loaded,
    # so downstream (sig_events, hist_samples) stays consistent.
    missing_sig = [k for k in sig_keys if k not in events_dict]
    if missing_sig:
        print(f"WARNING get_templates: signals not in events_dict, skipping: {missing_sig}")
        sig_keys = [k for k in sig_keys if k in events_dict]

    do_jshift = jshift != ""
    jlabel = "" if not do_jshift else "_" + jshift
    templates = {}

    if weight_shifts is None:
        weight_shifts = {}

    for rname, region in selection_regions.items():
        pass_region = rname.startswith("pass")

        if not do_jshift:
            print(rname)

        # make selection, taking JEC/JMC variations into account
        sel, cf = utils.make_selection(
            region.cuts,
            events_dict,
            weight_key=weight_key,
            prev_cutflow=prev_cutflow,
            jshift=jshift,
        )

        if template_dir != "":
            cf = cf.round(2)
            print("cutflow ", rname, cf)
            cf.to_csv(f"{template_dir}/cutflows/{year}/{rname}_cutflow{jlabel}.csv")

        sig_events = {}
        for sig_key in sig_keys:
            if sig_key in events_dict:
                # Boolean indexing already returns a new DataFrame; deepcopy is redundant
                # and would recursively copy all underlying numpy arrays.
                sig_events[sig_key] = events_dict[sig_key][sel[sig_key]]

        # set up samples
        if all_hist_samples is not None:
            # Use pre-specified axis so per-sample histograms can be accumulated
            hist_samples = list(all_hist_samples)
        else:
            hist_samples = list(events_dict.keys())

            if not do_jshift:
                # set up weight-based variations
                for shift in ["down", "up"]:
                    if pass_region:
                        for sig_key in sig_keys:
                            hist_samples.append(f"{sig_key}_txbb_{shift}")

                    for wshift, wsyst in weight_shifts.items():
                        # add to the axis even if not applied to this year to make it easier to sum later
                        for wsample in wsyst.samples:
                            if wsample in events_dict:
                                hist_samples.append(f"{wsample}_{wshift}_{shift}")

        # histograms
        h = Hist(
            hist.axis.StrCategory(hist_samples, name="Sample"),
            *[shape_var.axis for shape_var in shape_vars],
            storage="weight",
        )

        # fill histograms
        for sample in events_dict:
            events = sig_events[sample] if sample in sig_keys else events_dict[sample][sel[sample]]
            if not len(events):
                continue

            fill_data = _get_fill_data(
                events, shape_vars, jshift=jshift if sample in jmsr_keys else None
            )
            weight = events[weight_key].to_numpy().squeeze()
            h.fill(Sample=sample, **fill_data, weight=weight)

            if not do_jshift:
                # add weight variations
                for wshift, wsyst in weight_shifts.items():
                    if sample in wsyst.samples and year in wsyst.years:
                        if wshift not in ["scale", "pdf"]:
                            # fill histogram with weight variations
                            for skey, shift in [("Down", "down"), ("Up", "up")]:
                                h.fill(
                                    Sample=f"{sample}_{wshift}_{shift}",
                                    **fill_data,
                                    weight=events[f"weight_{wshift}{skey}"].to_numpy().squeeze(),
                                )
                        else:
                            # get histograms for all QCD scale and PDF variations
                            whists = _get_qcdvar_hists(events, shape_vars, fill_data, wshift)
                            nom_vals = h[sample, ...].values()

                            if wshift == "scale":
                                shape_up, shape_down = _scale_envelope(nom_vals, whists.values())
                            else:
                                shape_up, shape_down = _pdf_updown(nom_vals, whists.values())

                            h.values()[
                                utils.get_key_index(h, f"{sample}_{wshift}_up"), :
                            ] = shape_up
                            h.values()[
                                utils.get_key_index(h, f"{sample}_{wshift}_down"), :
                            ] = shape_down

        if pass_region and blind:
            # blind signal mass windows in pass region in data
            for i, shape_var in enumerate(shape_vars):
                if shape_var.blind_window is not None:
                    utils.blindBins(h, shape_var.blind_window, data_key, axis=i)

        # if pass_region and not do_jshift:
        #     for sig_key in sig_keys:
        #         if not len(sig_events[sig_key]):
        #             continue

        #         # ParticleNetMD Txbb SFs
        #         fill_data = _get_fill_data(
        #             sig_events[sig_key], bb_masks[sig_key][sel[sig_key]], shape_vars
        #         )
        #         for shift in ["down", "up"]:
        #             h.fill(
        #                 Sample=f"{sig_key}_txbb_{shift}",
        #                 **fill_data,
        #                 weight=sig_events[sig_key][f"{weight_key}_txbb_{shift}"],
        #             )

        templates[rname + jlabel] = h

        # plot templates incl variations
        if plot_dir != "" and (not do_jshift or plot_shifts):
            for shape_var in shape_vars:
                title = (
                    f"{region.label} Region Pre-Fit Shapes"
                    if not do_jshift
                    else f"{region.label} Region {jshift} Shapes"
                )

                plot_params = {
                    "hists": h,
                    "sig_keys": sig_keys if plot_sig_keys is None else plot_sig_keys,
                    "bg_keys": bg_keys,
                    "bg_order": [
                        "vbfhtobb",
                        "gghtobb",
                        "tthtobb",
                        "vhtobb",
                        "singletop",
                        "zz",
                        "nozzdiboson",
                        "vjets",
                        "vjetslnu",
                        "ttbar",
                        "qcd",
                    ],
                    "sig_scale_dict": sig_scale_dict if pass_region else None,
                    "show": show,
                    "year": year,
                    "ylim": pass_ylim if pass_region else fail_ylim,
                    "plot_data": not (rname == "pass" and blind_pass),
                    "bg_err_mcstat": True,
                    "reweight_qcd": False,
                }
                if do_jshift:
                    plot_dir_jshifts = plot_dir / "jshifts"
                    plot_dir_jshifts.mkdir(exist_ok=True, parents=True)
                    plot_name = plot_dir_jshifts / f"{rname}_region_{shape_var.var}"
                else:
                    plot_name = plot_dir / f"{rname}_region_{shape_var.var}"

                plotting.ratioHistPlot(
                    **plot_params,
                    title=title,
                    name=f"{plot_name}{jlabel}.pdf",
                    energy=energy,
                )

            if not do_jshift and plot_shifts:
                plot_dir_wshifts = plot_dir / "wshifts"
                plot_dir_wshifts.mkdir(exist_ok=True, parents=True)

                plot_name = plot_dir_wshifts / f"{rname}_region_{shape_var.var}"

                for wshift, wsyst in weight_shifts.items():
                    if wsyst.samples == [sig_key]:
                        plotting.ratioHistPlot(
                            **plot_params,
                            sig_err=wshift,
                            title=f"{region.label} Region {wsyst.label} Unc. Shapes",
                            name=f"{plot_name}_{wshift}.pdf",
                        )
                    else:
                        for skey, shift in [("Down", "down"), ("Up", "up")]:
                            plotting.ratioHistPlot(
                                **plot_params,
                                variation=(wshift, shift, wsyst.samples),
                                title=f"{region.label} Region {wsyst.label} Unc. {skey} Shapes",
                                name=f"{plot_name}_{wshift}_{shift}.pdf",
                            )

                if pass_region:
                    plotting.ratioHistPlot(
                        **plot_params,
                        sig_err="txbb",
                        title=rf"{region.label} Region $T_{{Xbb}}$ Shapes",
                        name=f"{plot_name}_txbb.pdf",
                    )

    return templates


def save_templates(
    templates: dict[str, Hist], template_file: Path, shape_var: ShapeVar, blind: bool = True
):
    """Creates blinded copies of each region's templates and saves a pickle of the templates"""

    blind_window = shape_var.blind_window

    if blind_window is not None and blind:
        for label, template in list(templates.items()):
            blinded_template = deepcopy(template)
            utils.blindBins(blinded_template, blind_window)
            templates[f"{label}MCBlinded"] = blinded_template

    with template_file.open("wb") as f:
        pickle.dump(templates, f)

    print("Saved templates to", template_file)


if __name__ == "__main__":
    sys.exit()
