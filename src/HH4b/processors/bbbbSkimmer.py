"""
Skimmer for bbbb analysis with FatJets.
Author(s): Raghav Kansal, Cristina Suarez, Zichun Hao
"""

from __future__ import annotations

import logging
import pathlib
import time
from collections import OrderedDict
from copy import deepcopy

import awkward as ak
import numpy as np
import pandas as pd
import vector
import xgboost as xgb
from coffea import processor
from coffea.analysis_tools import PackedSelection, Weights

import HH4b

from . import objects, utils
from .corrections import (
    JECs,
    add_pileup_weight,
    add_ps_weight,
    get_jetveto_event,
    get_jmsr,
    get_pdf_weights,
    get_pileup_weights,
    get_scale_weights,
)
from .GenSelection import (
    gen_selection_Hbb,
    gen_selection_HHbbbb,
    gen_selection_Top,
    gen_selection_V,
    gen_selection_VV,
)
from .objects import (
    get_ak8jets,
    good_ak4jets,
    good_ak8jets,
    good_electrons,
    good_muons,
    veto_electrons,
    veto_muons,
)
from .SkimmerABC import SkimmerABC
from .utils import P4, PAD_VAL, add_selection, get_var_mapping, pad_val

# mapping samples to the appropriate function for doing gen-level selections
gen_selection_dict = {
    "HHto4B": gen_selection_HHbbbb,
    "HToBB": gen_selection_Hbb,
    "Hto2B": gen_selection_Hbb,
    "Wto2Q-": gen_selection_V,
    "Zto2Q-": gen_selection_V,
    # "WtoLNu-": gen_selection_V,
    # "DYto2L-": gen_selection_V,
    "ZZ": gen_selection_VV,
    "WW": gen_selection_VV,
    "WZ": gen_selection_VV,
    "ZH": gen_selection_VV,
    "TTto4Q": gen_selection_Top,
    "TTto2L2Nu": gen_selection_Top,
    "TTtoLNu2Q": gen_selection_Top,
}

# map txbb string to branch name
txbbstr_to_branch = {
    "pnet-legacy": "TXbb_legacy",
    "pnet-v12": "Txbb",
    "glopart-v2": "ParTTXbb",
    "glopart-v3": "ParT3TXbb",
}

# map txbb string to skimmer variable name
txbbstr_to_skimmer = {
    "pnet-legacy": "PNetTXbbLegacy",
    "pnet-v12": "PNetTXbb",
    "glopart-v2": "ParTTXbb",
    "glopart-v3": "ParT3TXbb",
}

txbbstr_to_mass_branch = {
    "pnet-legacy": "particleNet_mass_legacy",
    "pnet-v12": "particleNet_mass",
    "glopart-v2": "ParTmassVis",
    "glopart-v3": "ParT3massGeneric",
}

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

package_path = str(pathlib.Path(__file__).parent.parent.resolve())

# Bin edges (GeV) of the LHE-V-pT-binned totals saved for the V+jets samples (``lhevpt_totals``):
# 10 GeV bins on [0, 2000), so the Bin-PTQQ thresholds (100, 200, 400, 600) and the 2022-2023
# PTQQ-XtoY edges are bin edges. Each totals array has len(LHEVPT_EDGES) + 1 entries: [0] underflow
# (< 0, i.e. events without a status-2 LHE W/Z, padded with PAD_VAL), [k] the bin
# [LHEVPT_EDGES[k - 1], LHEVPT_EDGES[k]) for k = 1..200, [-1] overflow (>= 2000 GeV).
LHEVPT_EDGES = np.arange(0.0, 2001.0, 10.0)


def lhevpt_totals(
    lhe_v_pt: np.ndarray, weight_np: np.ndarray, gen_weights: np.ndarray, gen_selected: np.ndarray
) -> dict[str, np.ndarray]:
    """Totals per LHE V pT bin over the gen-selected events, before any analysis selection.

    Binned versions of ``np_nominal`` (sum of the norm-preserving weights) and ``nevents`` (sum of
    genWeight), plus the sum of squared norm-preserving weights and the raw event count, in the
    bins of ``LHEVPT_EDGES``. They let the open-ended Bin-PTQQ V+jets samples be stitched per LHE
    V pT bin, and their thresholds and cross sections be checked on all generated events. Numpy
    arrays, so coffea's ``accumulate`` sums them element-wise across chunks and jobs.
    """
    idx = lhevpt_bin_index(lhe_v_pt, gen_selected)
    w = weight_np[gen_selected]
    return {
        "np_nominal_lhevpt": lhevpt_sum(idx, w),
        "np_nominal_lhevpt_sumw2": lhevpt_sum(idx, w**2),
        "genweight_lhevpt": lhevpt_sum(idx, gen_weights[gen_selected]),
        "nevents_lhevpt": np.bincount(idx, minlength=len(LHEVPT_EDGES) + 1),
    }


def lhevpt_bin_index(lhe_v_pt: np.ndarray, gen_selected: np.ndarray) -> np.ndarray:
    """Index of each gen-selected event in the ``lhevpt_totals`` arrays (0 = underflow)."""
    return np.searchsorted(LHEVPT_EDGES, lhe_v_pt[gen_selected], side="right")


def lhevpt_sum(idx: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted sum per LHE V pT bin; float64 even for an empty chunk (bincount would give int64,
    which coffea's in-place accumulate cannot add float sums to)."""
    return np.bincount(idx, weights=w, minlength=len(LHEVPT_EDGES) + 1).astype(np.float64)


def pass_any_shift(bb_vars: dict, base: str, jet_idx: int, cut) -> np.ndarray:
    """``cut`` applied to jet ``jet_idx`` of ``base`` and of each of its ``_up``/``_down`` shifted
    copies (e.g. JMS/JMR); an event passes if any of them passes, so a skim cut does not bias the
    systematic variations."""
    keys = [base] + [
        key
        for key in bb_vars
        if key.startswith(base + "_") and key.split("_")[-1] in ("up", "down")
    ]
    passed = np.zeros(len(bb_vars[base]), dtype=bool)
    for key in keys:
        passed = passed | cut(bb_vars[key][:, jet_idx])
    return passed


class bbbbSkimmer(SkimmerABC):
    """
    Skims nanoaod files, saving selected branches and events passing preselection cuts
    (and triggers for data).
    """

    # key is name in nano files, value will be the name in the skimmed output
    skim_vars = {  # noqa: RUF012
        "Jet": {
            **P4,
            "rawFactor": "rawFactor",
            "btagDeepFlavB": "btagDeepFlavB",
            "btagPNetB": "btagPNetB",
            "btagPNetCvB": "btagPNetCvB",
            "btagPNetCvL": "btagPNetCvL",
            "btagPNetQvG": "btagPNetQvG",
        },
        "Lepton": {
            **P4,
            "id": "Id",
        },
        "FatJet": {
            **P4,
            "msoftdrop": "Msd",
            "msoftdrop_nano": "MsdNano",
            "Txbb": "PNetTXbb",  # these are discriminants
            "Txjj": "PNetTXjj",
            "Tqcd": "PNetTQCD",
            "PQCD1HF": "PNetQCD1HF",  # these are raw probabilities
            "PQCD2HF": "PNetQCD2HF",
            "PQCD0HF": "PNetQCD0HF",
            "particleNet_mass": "PNetMass",
            "particleNet_massraw": "PNetMassRaw",
            "t32": "Tau3OverTau2",
            "rawFactor": "rawFactor",
        },
        "GenHiggs": P4,
        "Event": {
            "run": "run",
            "event": "event",
            "luminosityBlock": "luminosityBlock",
        },
        "Pileup": {
            "nPU",
            "nTrueInt",
        },
        "TriggerObject": {
            "pt": "Pt",
            "eta": "Eta",
            "phi": "Phi",
            "filterBits": "Bit",
        },
    }

    # signal-region preselection
    # H1 = leading AK8 jet in TXbb ordering, H2 = second
    preselection = {  # noqa: RUF012
        "h1_msd": 50,
        "h1_txbb": 0.65,
        "h2_txbb": 0.05,
        # GloParT-v3 generic regressed mass. PostProcess cuts H1 and H2 at 50-200 GeV after applying
        # JMS/JMR at load time (the skim mass is uncorrected); the skim window is wider so events
        # that JMS (x0.95-1.05) or the JMR smear (~3.7 GeV) move into 50-200 are kept.
        "h1_mass": (35, 225),
        "h2_mass": (35, 225),
    }

    fatjet_selection = {  # noqa: RUF012
        "pt": 250,
        "eta": 2.5,
        "msd": 50,
        "mreg": 0,
    }

    vbf_jet_selection = {  # noqa: RUF012
        "pt": 25,
        "eta_max": 4.7,
        "id": "tight",
        "dr_fatjets": 1.2,
        "dr_leptons": 0.4,
    }

    vbf_veto_lepton_selection = {  # noqa: RUF012
        "electron_pt": 5,
        "muon_pt": 7,
    }

    ak4_bjet_selection = {  # noqa: RUF012
        "pt": 25,
        "eta_max": 2.5,
        "id": "tight",
        "dr_fatjets": 0.9,
        "dr_leptons": 0.4,
    }

    semi_boosted_ak4jets_selection = {  # noqa: RUF012
        "pt": 30,
        "eta_max": 2.5,
        "id": "tight",
        "dr_fatjets": 0.0,
        "dr_leptons": 0.4,
    }

    ak4_bjet_lepton_selection = {  # noqa: RUF012
        "electron_pt": 5,
        "muon_pt": 7,
    }

    def __init__(
        self,
        xsecs=None,
        save_systematics=True,
        region="signal",
        nano_version="v12",
        txbb="glopart-v3",
    ):
        super().__init__()

        self.XSECS = xsecs if xsecs is not None else {}  # in pb
        if "v15" in nano_version and txbb == "glopart-v2":
            # glopart-v2 IS available in v15 nanoAOD (FatJet_globalParT2_* branches present) and its
            # tagger/mass columns are now saved via the v15 extra_vars block below. We use
            # glopart-v3 as the *primary* preselection tagger. Remove this line to preselect
            # on glopart-v2 instead.
            logger.warning(
                "v15 nanoAOD: using glopart-v3 for the (loose, common) preselection; "
                "glopart-v2 columns are still saved for downstream v2 selection"
            )
            txbb = "glopart-v3"

        self.txbb = txbb
        if txbb != "glopart-v3":
            logger.warning(
                f"bbFatJets are ordered by {txbb}, but the signal-region TXbb preselection "
                f"(H1 TXbb >= {self.preselection['h1_txbb']}, "
                f"H2 TXbb > {self.preselection['h2_txbb']}) cuts on GloParT-v3 scores"
            )

        # HLT selection
        HLTs = {
            "signal": {
                "2018": [
                    "PFJet500",
                    "AK8PFJet500",
                    "AK8PFJet360_TrimMass30",
                    "AK8PFJet380_TrimMass30",
                    "AK8PFJet400_TrimMass30",
                    "AK8PFHT750_TrimMass50",
                    "AK8PFHT800_TrimMass50",
                    "PFHT1050",
                ],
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
                    "AK8PFJet230_SoftDropMass40",
                    "AK8PFJet400_SoftDropMass40",
                    "AK8PFJet425_SoftDropMass40",
                    "AK8PFJet400_SoftDropMass40",
                    "AK8PFJet420_MassSD30",
                ],
                "2023BPix": [
                    "AK8PFJet380_SoftDropMass30",
                    "AK8PFJet250_SoftDropMass40_PFAK8ParticleNetBB0p35",
                    "AK8PFJet230_SoftDropMass40_PNetBB0p06",
                    "AK8PFJet230_SoftDropMass40",
                    "AK8PFJet400_SoftDropMass40",
                    "AK8PFJet425_SoftDropMass40",
                    "AK8PFJet400_SoftDropMass40",
                    "AK8PFJet420_MassSD30",
                ],
                "2024": [
                    "AK8PFJet380_SoftDropMass30",
                    "AK8PFJet500",
                    "AK8PFJet400_SoftDropMass30",
                    # Not available in 2024: AK8PFJet420_MassSD30, AK8PFJet425_SoftDropMass40
                    "AK8PFJet425_SoftDropMass30",
                    "AK8PFJet230_SoftDropMass40_PNetBB0p06",
                ],
                "2025": [
                    "AK8PFJet380_SoftDropMass30",
                    "AK8PFJet500",
                    "AK8PFJet400_SoftDropMass30",
                    # Not available in 2025: AK8PFJet420_MassSD30, AK8PFJet425_SoftDropMass40
                    "AK8PFJet425_SoftDropMass30",
                    "AK8PFJet230_SoftDropMass40_PNetBB0p06",
                ],
            },
            "semiboosted": {
                "2018": [
                    "PFJet500",
                    "AK8PFJet500",
                    "AK8PFJet360_TrimMass30",
                    "AK8PFJet380_TrimMass30",
                    "AK8PFJet400_TrimMass30",
                    "AK8PFHT750_TrimMass50",
                    "AK8PFHT800_TrimMass50",
                    "PFHT1050",
                ],
                "2022": [
                    "AK8PFJet250_SoftDropMass40_PFAK8ParticleNetBB0p35",
                    "AK8PFJet425_SoftDropMass40",
                    # resolved
                    "QuadPFJet70_50_40_35_PFBTagParticleNet_2BTagSum0p65",
                ],
                "2022EE": [
                    "AK8PFJet250_SoftDropMass40_PFAK8ParticleNetBB0p35",
                    "AK8PFJet425_SoftDropMass40",
                    # resolved
                    "QuadPFJet70_50_40_35_PFBTagParticleNet_2BTagSum0p65",
                ],
                "2023": [
                    "AK8PFJet250_SoftDropMass40_PFAK8ParticleNetBB0p35",
                    "AK8PFJet230_SoftDropMass40_PNetBB0p06",
                    "AK8PFJet230_SoftDropMass40",
                    "AK8PFJet400_SoftDropMass40",
                    "AK8PFJet425_SoftDropMass40",
                    "AK8PFJet400_SoftDropMass40",
                    "AK8PFJet420_MassSD30",
                    # resolved
                    "PFHT280_QuadPFJet30_PNet2BTagMean0p55",
                ],
                "2023BPix": [
                    "AK8PFJet250_SoftDropMass40_PFAK8ParticleNetBB0p35",
                    "AK8PFJet230_SoftDropMass40_PNetBB0p06",
                    "AK8PFJet230_SoftDropMass40",
                    "AK8PFJet400_SoftDropMass40",
                    "AK8PFJet425_SoftDropMass40",
                    "AK8PFJet400_SoftDropMass40",
                    "AK8PFJet420_MassSD30",
                    # resolved
                    "PFHT280_QuadPFJet30_PNet2BTagMean0p55",
                ],
            },
            "semilep-tt": {
                "2022": [
                    "Ele32_WPTight_Gsf",
                    "IsoMu27",
                ],
                "2022EE": [
                    "Ele32_WPTight_Gsf",
                    "IsoMu27",
                ],
                "2023": [
                    "Ele32_WPTight_Gsf",
                    "IsoMu27",
                ],
                "2023BPix": [
                    "Ele32_WPTight_Gsf",
                    "IsoMu27",
                ],
            },
            "had-tt": {
                "2022": [
                    "AK8PFJet425_SoftDropMass40",
                    "AK8PFJet250_SoftDropMass40_PFAK8ParticleNetBB0p35",
                ],
                "2022EE": [
                    "AK8PFJet425_SoftDropMass40",
                    "AK8PFJet250_SoftDropMass40_PFAK8ParticleNetBB0p35",
                ],
                "2023": [
                    "AK8PFJet425_SoftDropMass40",
                    "AK8PFJet250_SoftDropMass40_PFAK8ParticleNetBB0p35",
                    "AK8PFJet230_SoftDropMass40",
                    "AK8PFJet400_SoftDropMass40",
                    "AK8PFJet230_SoftDropMass40_PNetBB0p06",
                ],
                "2023BPix": [
                    "AK8PFJet230_SoftDropMass40",
                    "AK8PFJet400_SoftDropMass40",
                    "AK8PFJet230_SoftDropMass40_PNetBB0p06",
                ],
            },
        }
        HLTs["pre-sel"] = HLTs["signal"]

        self.HLTs = HLTs[region]

        self._systematics = save_systematics

        self.jecs = utils.jecs

        self._nano_version = nano_version

        # https://twiki.cern.ch/twiki/bin/viewauth/CMS/MissingETOptionalFiltersRun2#Run_3_recommendations
        self.met_filters = [
            "goodVertices",
            "globalSuperTightHalo2016Filter",
            "EcalDeadCellTriggerPrimitiveFilter",
            "BadPFMuonFilter",
            "BadPFMuonDzFilter",
            "eeBadScFilter",
            "hfNoisyHitsFilter",
        ]
        # HH4b sync: use the stored Flag_ecalBadCalibFilter in all Run 3 eras.
        self.year_met_filters = {
            year: ["ecalBadCalibFilter"]
            for year in ["2022", "2022EE", "2023", "2023BPix", "2024", "2025"]
        }

        """
        signal region:
        - HLT OR for both data and MC
          - in Run-2 only applied for data
        - >=2 AK8 jets
        - >=2 AK8 jets with pT>250
        - >=2 AK8 jets with mSD>60 or mReg>60
        - >=1 bb AK8 jets (ordered by TXbb) with TXbb > 0.8
        - 0 veto leptons
        semiboosted region:
        - boosted and resolved HLT OR for both data and MC
        - >=1 AK8 jet
        - >=1 AK8 jet with pT>250
        - >=1 AK8 Jet with mSD>60 or mReg>60
        semilep-tt region:
        - HLT OR for both data and MC
        - >=1 "good" isolated lepton with pT>50
        - >=1 AK8 jets with pT>250, mSD>50
        - MET > 50
        - >=1 AK4 jet with medium DeepJet
        had tt region:
        - HLT OR for both data and MC
        - == 2 AK8 jets with pT>450 and mSD>50
        - == 2 AK8 jets with Xbb>0.1
        - == 2 AK8 jets with Tau3OverTau2<0.46
        """
        self._region = region

        self._accumulator = processor.dict_accumulator({})

        # BDT model
        bdt_model_name = "25Feb5_v13_glopartv2_rawmass"
        self.bdt_model = xgb.XGBClassifier()
        self.bdt_model.load_model(
            fname=f"{package_path}/boosted/bdt_trainings_run3/{bdt_model_name}/trained_bdt.model"
        )

        # JMSR
        self.jmsr_vars = ["msoftdrop", "ParT3massGeneric"]
        if self._nano_version == "v12v2_private":
            self.jmsr_vars += ["particleNet_mass_legacy", "ParTmassVis"]
        elif self._nano_version == "v12_private":
            self.jmsr_vars += ["particleNet_mass_legacy"]
        elif "v14" in self._nano_version or "v15" in self._nano_version:
            self.jmsr_vars += [
                "particleNet_mass_legacy",
                "ParTmassVis",
                "ParTmassRes",
            ]

        self.jms_values = dict.fromkeys(["2022", "2022EE", "2023", "2023BPix", "2024", "2025"])
        self.jmr_values = dict.fromkeys(["2022", "2022EE", "2023", "2023BPix", "2024", "2025"])
        for jmsr_year in self.jms_values:
            jmr_val = HH4b.hh_vars.jmsr_values["bbFatJetParTmassVis"]["JMR"][jmsr_year]
            jms_val = HH4b.hh_vars.jmsr_values["bbFatJetParTmassVis"]["JMS"][jmsr_year]
            self.jmr_values[jmsr_year] = dict.fromkeys(self.jmsr_vars)
            self.jms_values[jmsr_year] = dict.fromkeys(self.jmsr_vars)
            # default no scaling/smearing
            for jmsr_var in self.jmsr_vars:
                self.jmr_values[jmsr_year][jmsr_var] = [1, 1, 1]
                self.jms_values[jmsr_year][jmsr_var] = [1, 1, 1]

            # update values for ParTmassVis
            self.jmr_values[jmsr_year]["ParTmassVis"] = [
                jmr_val["nom"],
                jmr_val["down"],
                jmr_val["up"],
            ]
            self.jms_values[jmsr_year]["ParTmassVis"] = [
                jms_val["nom"],
                jms_val["down"],
                jms_val["up"],
            ]

        # FatJet Vars
        if (
            self._nano_version == "v12_private"
            or self._nano_version == "v12v2_private"
            or "v14" in self._nano_version
        ):
            extra_vars = [
                "TXbb",
                "PXbb",
                "PQCD",
                "PQCDb",
                "PQCDbb",
                "PQCD0HF",
                "PQCD1HF",
                "PQCD2HF",
            ]
        elif "v15" in self._nano_version:
            extra_vars = [
                "TXbb",
                "PXbb",
                "PQCD",
            ]
        self.skim_vars["FatJet"] = {
            **self.skim_vars["FatJet"],
            "particleNet_mass_legacy": "PNetMassLegacy",
            **{f"{var}_legacy": f"PNet{var}Legacy" for var in extra_vars},
        }

        if self._nano_version == "v12v2_private":
            extra_vars = [
                "ParTPQCD1HF",
                "ParTPQCD0HF",
                "ParTPQCD2HF",
                "ParTPTopW",
                "ParTPTopbW",
                "ParTPXbb",
                "ParTPXqq",
                "ParTTXbb",
                "ParTmassRes",
                "ParTmassVis",
            ]
            self.skim_vars["FatJet"] = {
                **self.skim_vars["FatJet"],
                **{var: var for var in extra_vars},
            }
        elif "v14" in self._nano_version:
            extra_vars = [
                # ParT 2
                "ParTPQCD1HF",
                "ParTPQCD0HF",
                "ParTPQCD2HF",
                "ParTPTopW",
                "ParTPTopbW",
                "ParTPXbb",
                "ParTPXqq",
                "ParTTXbb",
                "ParTmassRes",
                "ParTmassVis",
                # ParT 3
                "ParT3PQCD",
                "ParT3PTopbWev",
                "ParT3PTopbWmv",
                "ParT3PTopbWq",
                "ParT3PTopbWqq",
                "ParT3PTopbWtauhv",
                "ParT3PXbb",
                "ParT3PXcc",
                "ParT3PXcs",
                "ParT3PXqq",
                "ParT3TXbb",
                "ParT3massGeneric",
                "ParT3massX2p",
            ]
            self.skim_vars["FatJet"] = {
                **self.skim_vars["FatJet"],
                **{var: var for var in extra_vars},
            }
        elif "v15" in self._nano_version:
            extra_vars = [
                # ParT 2 (GloParT-v2) — the v15 NanoAOD carries FatJet_globalParT2_* branches
                # (verified), get_ak8jets derives these fields; save them so the v13_glopartv2 BDT
                # / AN-23-151 selection can run on the v15 skim (same-skim v2-vs-v3 control).
                "ParTPQCD1HF",
                "ParTPQCD0HF",
                "ParTPQCD2HF",
                "ParTPTopW",
                "ParTPTopbW",
                "ParTPXbb",
                "ParTPXqq",
                "ParTTXbb",
                "ParTmassRes",
                "ParTmassVis",
                # ParT 3 (GloParT-v3)
                "ParT3PQCD",
                "ParT3PTopbWev",
                "ParT3PTopbWmv",
                "ParT3PTopbWq",
                "ParT3PTopbWqq",
                "ParT3PTopbWtauhv",
                "ParT3PXbb",
                "ParT3PXcc",
                "ParT3PXcs",
                "ParT3PXqq",
                "ParT3TXbb",
                "ParT3massGeneric",
                "ParT3massX2p",
            ]
            self.skim_vars["FatJet"] = {
                **self.skim_vars["FatJet"],
                **{var: var for var in extra_vars},
            }

        logger.info(f"Running skimmer with systematics {self._systematics}")

    @property
    def accumulator(self):
        return self._accumulator

    def process(self, events: ak.Array):
        """Runs event processor for different types of jets"""

        start = time.time()
        print("Starting")
        print("# events", len(events))

        year = events.metadata["dataset"].split("_")[0]
        is_run3 = year in ["2022", "2022EE", "2023", "2023BPix", "2024", "2025"]
        dataset = "_".join(events.metadata["dataset"].split("_")[1:])
        isData = not hasattr(events, "genWeight")

        # datasets for saving jec variations
        isJECs = (
            "HHto4B" in dataset
            or "TT" in dataset
            or "Wto2Q" in dataset
            or "Zto2Q" in dataset
            or "Hto2B" in dataset
            or "WW" in dataset
            or "ZZ" in dataset
            or "WZ" in dataset
        )

        # gen-weights
        gen_weights = events["genWeight"].to_numpy() if not isData else None
        n_events = len(events) if isData else np.sum(gen_weights)

        # selection and cutflow
        selection = PackedSelection()
        cutflow = OrderedDict()
        cutflow["all"] = n_events
        selection_args = (selection, cutflow, isData, gen_weights)

        # JEC factory loader
        JEC_loader = JECs(year)

        #########################
        # Object definitions
        #########################
        print("starting object selection", f"{time.time() - start:.2f}")

        # Leptons
        veto_muon_sel = veto_muons(events.Muon)
        veto_electron_sel = veto_electrons(events.Electron)
        if self._region != "signal":
            good_muon_sel = good_muons(events.Muon)
            muons = events.Muon[good_muon_sel]
            muons["id"] = muons.charge * (13)

            good_electron_sel = good_electrons(events.Electron)
            electrons = events.Electron[good_electron_sel]
            electrons["id"] = electrons.charge * (11)

        # AK8 Jets
        fatjets = get_ak8jets(events.FatJet)  # this adds all our extra variables e.g. TXbb

        # AK4 Jets
        if "ak4" in JEC_loader.jet_factory:
            jets, jec_shifted_jetvars = JEC_loader.get_jec_jets(
                events,
                events.Jet,
                year,
                isData,
                jecs=self.jecs,
                fatjets=False,
                applyData=True,
                dataset=dataset,
                nano_version=self._nano_version,
            )
            print("ak4 JECs", f"{time.time() - start:.2f}")
            fatjets, _ = JEC_loader.get_jec_jets(
                events,
                fatjets,
                year,
                isData,
                jecs=self.jecs,
                fatjets=True,
                applyData=True,
                dataset=dataset,
                nano_version=self._nano_version,
            )
            print("ak8 JECs", f"{time.time() - start:.2f}")
        else:
            jets = events.Jet
            jec_shifted_jetvars = {}

        # softdrop mass from the subjets re-corrected with the AK4 JEC above (NanoAOD's: MsdNano)
        fatjets = JEC_loader.correct_msoftdrop(events, fatjets, year, isData)

        # MET: Type-1 PUPPI MET from RawPuppiMET with the JECs re-applied above (NanoAOD PuppiMET
        # carries the JECs of its production); PuppiMET and RawPuppiMET are saved too. In MC, also
        # its JES/JER/unclustered-energy variations, which the shifted BDTs use.
        met_vars = {}
        met_pt_shifted = {}
        jer_smear_factor = None
        if not isData and isJECs and jec_shifted_jetvars:
            jer_smear_factor = jets.jet_energy_resolution_correction
        met_type1 = JEC_loader.type1_puppi_met(events, year, isData, jer_smear_factor)
        if met_type1 is not None:
            met_pt, met_phi = met_type1[""]
            for shift, (pt, phi) in met_type1.items():
                if shift:
                    met_vars[f"MET_pt_{shift}"] = pt
                    met_vars[f"MET_phi_{shift}"] = phi
                    met_pt_shifted[shift] = pt
            for name in ["PuppiMET", "RawPuppiMET"]:
                met_vars[f"{name}_pt"] = events[name].pt.to_numpy()
                met_vars[f"{name}_phi"] = events[name].phi.to_numpy()
        else:
            if hasattr(events, "MET"):
                met = events.MET
            elif hasattr(events, "PuppiMET"):
                met = events.PuppiMET
            else:
                raise AttributeError("Neither 'MET' nor 'PuppiMET' attribute found in events.")
            met_pt, met_phi = met.pt.to_numpy(), met.phi.to_numpy()

        jets = good_ak4jets(jets, year, self._nano_version)
        ht = ak.sum(jets.pt, axis=1)

        if self._region == "semiboosted":
            jets_sel = (jets.pt > 30) & (abs(jets.eta) < 2.5)
        else:
            jets_sel = (jets.pt > 15) & (abs(jets.eta) < 4.7)

        if not is_run3:
            jets_sel = jets_sel & ((jets.pt >= 50) | (jets.puId >= 6))

        jets = jets[jets_sel]
        print("ak4", f"{time.time() - start:.2f}")

        fatjets = good_ak8jets(
            fatjets,
            **self.fatjet_selection,
            nano_version=self._nano_version,
            mreg_str="ParT3massGeneric",
        )

        # match txbb string to branch name in fatjet collection
        txbb_order = txbbstr_to_branch[self.txbb]
        # match txbb string to branch name in skimmerVars
        txbb_str = txbbstr_to_skimmer[self.txbb]

        # fatjets ordered by txbb
        fatjets_xbb = fatjets[ak.argsort(fatjets[txbb_order], ascending=False)]

        # GloParT-v2 fields (ParTP*, ParTTXbb, ParTmass*) only exist if the NanoAOD has
        # globalParT(2)_* branches (e.g. not in the central 2024 Summer24 v15 samples): skip them
        jmsr_vars = [var for var in self.jmsr_vars if var in fatjets.fields]

        # variations for bb fatjets
        jec_shifted_bbfatjetvars = {}
        if self._region == "signal" and isJECs:
            for jec_var in ["pt"]:
                tdict = {"": fatjets_xbb[jec_var]}
                for key, shift in self.jecs.items():
                    for var in ["up", "down"]:
                        if shift in ak.fields(fatjets_xbb):
                            tdict[f"{key}_{var}"] = fatjets_xbb[shift][var][jec_var]
                jec_shifted_bbfatjetvars[jec_var] = tdict

        # VBF objects
        vbf_jets = objects.vbf_jets(
            jets,
            fatjets_xbb[:, :2],
            events,
            **self.vbf_jet_selection,
            **self.vbf_veto_lepton_selection,
        )

        # AK4 objects away from first two fatjets
        if self._region == "semiboosted":
            ak4_jets_awayfromak8 = objects.ak4_jets_awayfromak8(
                jets,
                fatjets_xbb[:, :2],
                events,
                **self.semi_boosted_ak4jets_selection,
                **self.ak4_bjet_lepton_selection,
                sort_by="nearest",
            )
        else:
            ak4_jets_awayfromak8 = objects.ak4_jets_awayfromak8(
                jets,
                fatjets_xbb[:, :2],
                events,
                **self.ak4_bjet_selection,
                **self.ak4_bjet_lepton_selection,
                sort_by="nearest",
            )

        # JMSR
        if self._region == "pre-sel" or self._region == "signal":
            bb_jmsr_shifted_vars = get_jmsr(
                fatjets_xbb,
                2,
                jmsr_vars=jmsr_vars,
                jms_values=self.jms_values[year],
                jmr_values=self.jmr_values[year],
                isData=isData,
            )

        #########################
        # Save / derive variables
        #########################

        # Gen variables - saving HH and bbbb 4-vector info
        genVars = {}
        for d, gen_func in gen_selection_dict.items():
            if d in dataset:
                # match fatjets_xbb
                vars_dict = gen_func(events, jets, fatjets_xbb, selection_args, P4, "bbFatJet")
                genVars = {**genVars, **vars_dict}
                # match fatjets
                vars_dict = gen_func(events, jets, fatjets, selection_args, P4, "ak8FatJet")
                genVars = {**genVars, **vars_dict}

        # remove unnecessary ak4 gen variables for signal region
        if self._region == "signal" or self._region == "semiboosted":
            genVars = {key: val for (key, val) in genVars.items() if not key.startswith("ak4Jet")}

        # used for normalization to cross section below
        gen_selected = (
            selection.all(*selection.names)
            if len(selection.names)
            else np.ones(len(events)).astype(bool)
        )
        logging.info(f"Passing gen selection: {np.sum(gen_selected)} / {len(events)}")

        # AK4 Jet variables
        jet_skimvars = self.skim_vars["Jet"]
        if not isData:
            jet_skimvars = {
                **jet_skimvars,
                "pt_gen": "MatchedGenJetPt",
            }

        num_jets = 4
        ak4JetVars = {
            f"ak4Jet{key}": pad_val(jets[var], num_jets, axis=1)
            for (var, key) in jet_skimvars.items()
        }

        if len(ak4_jets_awayfromak8) == 2:
            ak4JetAwayVars = {
                f"AK4JetAway{key}": pad_val(
                    ak.concatenate(
                        [ak4_jets_awayfromak8[0][var], ak4_jets_awayfromak8[1][var]], axis=1
                    ),
                    2,
                    axis=1,
                )
                for (var, key) in jet_skimvars.items()
            }
        else:
            ak4JetAwayVars = {
                f"AK4JetAway{key}": pad_val(ak4_jets_awayfromak8[var], 2, axis=1)
                for (var, key) in jet_skimvars.items()
            }

        # AK8 Jet variables
        fatjet_skimvars = {
            var: key for (var, key) in self.skim_vars["FatJet"].items() if var in fatjets.fields
        }
        if not isData:
            fatjet_skimvars = {
                **fatjet_skimvars,
                "pt_gen": "MatchedGenJetPt",
            }
        ak8FatJetVars = {
            f"ak8FatJet{key}": pad_val(fatjets[var], 3, axis=1)
            for (var, key) in fatjet_skimvars.items()
        }
        bbFatJetVars = {
            f"bbFatJet{key}": pad_val(fatjets_xbb[var], 2, axis=1)
            for (var, key) in fatjet_skimvars.items()
        }
        print("Jet vars", f"{time.time() - start:.2f}")

        # JEC and JMSR
        if self._region == "signal" and isJECs:
            # Jet JEC variables (None from get_jec_jets if it applied no JECs, e.g. no AK4 jets)
            if jec_shifted_jetvars:
                for var in ["pt"]:
                    key = self.skim_vars["Jet"][var]
                    for shift, vals in jec_shifted_jetvars[var].items():
                        if shift != "":
                            ak4JetVars[f"ak4Jet{key}_{shift}"] = pad_val(vals, num_jets, axis=1)

            # AK4JetAway JEC variables
            away_jets = (
                ak4_jets_awayfromak8 if len(ak4_jets_awayfromak8) == 2 else [ak4_jets_awayfromak8]
            )
            for var in ["pt", "mass"]:
                key = self.skim_vars["Jet"][var]
                for label, shift in self.jecs.items():
                    if shift in ak.fields(away_jets[0]):
                        for vari in ["up", "down"]:
                            vals = [jets_away[shift][vari][var] for jets_away in away_jets]
                            ak4JetAwayVars[f"AK4JetAway{key}_{label}_{vari}"] = pad_val(
                                ak.concatenate(vals, axis=1), 2, axis=1
                            )

            # FatJet JEC variables
            for var in ["pt"]:
                key = self.skim_vars["FatJet"][var]
                for shift, vals in jec_shifted_bbfatjetvars[var].items():
                    if shift != "":
                        bbFatJetVars[f"bbFatJet{key}_{shift}"] = pad_val(vals, 2, axis=1)

            # FatJet JMSR
            for var in jmsr_vars:
                key = fatjet_skimvars[var]
                bbFatJetVars[f"bbFatJet{key}_raw"] = bbFatJetVars[f"bbFatJet{key}"]
                for shift, vals in bb_jmsr_shifted_vars[var].items():
                    # overwrite saved mass vars with corrected ones
                    label = "" if shift == "" else "_" + shift
                    bbFatJetVars[f"bbFatJet{key}{label}"] = vals

        # Event variables
        eventVars = {
            key: events[val].to_numpy()
            for key, val in self.skim_vars["Event"].items()
            if key in events.fields
        }
        eventVars["MET_pt"] = met_pt
        eventVars["MET_phi"] = met_phi
        eventVars.update(met_vars)
        eventVars["ht"] = ht.to_numpy()
        eventVars["nJets"] = ak.sum(jets_sel, axis=1).to_numpy()
        eventVars["nFatJets"] = ak.num(fatjets).to_numpy()
        # for postprocessing, which applies it to the data of a year whose MC has it
        # (utils.MC_SHARING_DATA_FILTERS)
        if isData and "ecalBadCalibFilter" in events.Flag.fields:
            eventVars["Flag_ecalBadCalibFilter"] = events.Flag.ecalBadCalibFilter.to_numpy()

        if isData:
            pileupVars = {key: np.ones(len(events)) * PAD_VAL for key in self.skim_vars["Pileup"]}
        else:
            pileupVars = {key: events.Pileup[key].to_numpy() for key in self.skim_vars["Pileup"]}
        pileupVars = {**pileupVars, "nPV": events.PV["npvs"].to_numpy()}

        # Trigger variables
        HLTs = deepcopy(self.HLTs[year])
        if is_run3 and self._region != "signal":
            # add extra paths as variables
            HLTs.extend(
                [
                    "QuadPFJet70_50_40_35_PFBTagParticleNet_2BTagSum0p65",
                    "PFHT1050",
                    "AK8PFJet230_SoftDropMass40_PFAK8ParticleNetBB0p35",
                    "AK8PFJet250_SoftDropMass40_PFAK8ParticleNetBB0p35",
                    "AK8PFJet275_SoftDropMass40_PFAK8ParticleNetBB0p35",
                    "AK8PFJet230_SoftDropMass40",
                    "AK8PFJet425_SoftDropMass40",
                    "AK8PFJet400_SoftDropMass40",
                    "AK8DiPFJet250_250_MassSD50",
                    "AK8DiPFJet260_260_MassSD30",
                    "AK8PFJet230_SoftDropMass40_PNetBB0p06",
                    "AK8PFJet230_SoftDropMass40_PNetBB0p10",
                    "AK8PFJet250_SoftDropMass40_PNetBB0p06",
                ]
            )
        zeros = np.zeros(len(events), dtype="bool")
        HLTVars = {
            trigger: (
                events.HLT[trigger].to_numpy().astype(int)
                if trigger in events.HLT.fields
                else zeros
            )
            for trigger in HLTs
        }
        print("HLT vars", f"{time.time() - start:.2f}")

        # add trigger objects (for fatjets, id==6)
        # fields: 'pt', 'eta', 'phi', 'l1pt', 'l1pt_2', 'l2pt', 'id', 'l1iso', 'l1charge', 'filterBits'
        num_trigobjs = 4
        fatjet_objs = events.TrigObj[(events.TrigObj.id == 6) & (events.TrigObj.pt >= 100)]
        # sort trigger objects by distance to fatjet_xbb_0 and only save first 3
        dr_bb0 = ak.flatten(fatjet_objs.metric_table(fatjets_xbb[:, 0:1]), axis=-1)
        fatjet_objs = fatjet_objs[ak.argsort(dr_bb0)]
        fatjet_objs["matched_bbFatJet0"] = fatjet_objs.metric_table(fatjets_xbb[:, 0:1]) < 1.0
        fatjet_objs["matched_bbFatJet1"] = fatjet_objs.metric_table(fatjets_xbb[:, 1:2]) < 1.0
        fatjet_objs["matched_ak8FatJet0"] = fatjet_objs.metric_table(fatjets[:, 0:1]) < 1.0
        fatjet_objs["matched_ak8FatJet1"] = fatjet_objs.metric_table(fatjets[:, 1:2]) < 1.0

        trigObjFatJetVars = {
            f"TriggerObject{key}": pad_val(fatjet_objs[var], num_trigobjs, axis=1)
            for (var, key) in self.skim_vars["TriggerObject"].items()
        }
        # save booleans after padding (flatten will make a different shape than usual arrays)
        trigObjFatJetVars["TriggerObjectMatched_bbFatJet0"] = pad_val(
            ak.flatten(fatjet_objs["matched_bbFatJet0"], axis=-1), num_trigobjs, axis=1
        ).astype(int)
        trigObjFatJetVars["TriggerObjectMatched_bbFatJet1"] = pad_val(
            ak.flatten(fatjet_objs["matched_bbFatJet1"], axis=-1), num_trigobjs, axis=1
        ).astype(int)
        trigObjFatJetVars["TriggerObjectMatched_ak8FatJet0"] = pad_val(
            ak.flatten(fatjet_objs["matched_ak8FatJet0"], axis=-1), num_trigobjs, axis=1
        ).astype(int)
        trigObjFatJetVars["TriggerObjectMatched_ak8FatJet1"] = pad_val(
            ak.flatten(fatjet_objs["matched_ak8FatJet1"], axis=-1), num_trigobjs, axis=1
        ).astype(int)
        print("TrigObj vars", f"{time.time() - start:.2f}")

        # vbfJets
        vbfJetVars = {
            f"VBFJet{key}": pad_val(vbf_jets[var], 2, axis=1)
            for (var, key) in self.skim_vars["Jet"].items()
        }

        # JEC variations for VBF Jets
        if self._region == "signal" and isJECs:
            for var in ["pt", "mass"]:
                key = self.skim_vars["Jet"][var]
                for label, shift in self.jecs.items():
                    if shift in ak.fields(vbf_jets):
                        for vari in ["up", "down"]:
                            vbfJetVars[f"VBFJet{key}_{label}_{vari}"] = pad_val(
                                vbf_jets[shift][vari][var], 2, axis=1
                            )

        skimmed_events = {
            **genVars,
            **eventVars,
            **pileupVars,
            **HLTVars,
            **ak4JetAwayVars,
            **ak8FatJetVars,
            **bbFatJetVars,
            **trigObjFatJetVars,
            **vbfJetVars,
        }

        # number of veto leptons per event (for lepton-veto synchronization)
        skimmed_events["nVetoMuons"] = ak.to_numpy(ak.sum(veto_muon_sel, axis=1))
        skimmed_events["nVetoElectrons"] = ak.to_numpy(ak.sum(veto_electron_sel, axis=1))

        if self._region == "signal":
            jshifts = [""]
            if not isData and isJECs:
                jshifts += [
                    "JMS_down",
                    "JMS_up",
                    "JMR_down",
                    "JMR_up",
                    "JES_up",
                    "JES_down",
                    "JER_up",
                    "JER_down",
                ]
            for jshift in jshifts:
                try:
                    bdtVars = self.getBDT(
                        bbFatJetVars,
                        vbfJetVars,
                        ak4JetAwayVars,
                        met_pt_shifted.get(jshift, met_pt),
                        jshift,
                    )
                except KeyError as e:
                    # A chunk with no fat jets never has its JEC/JMSR-shifted fat-jet
                    # branches built (those live inside the `if shift != ""` blocks above),
                    # so getBDT KeyErrors on e.g. "bbFatJetPt_JES_up". Such a chunk also
                    # fails the >=2-fat-jet selection (0 events pass -> dump_table writes
                    # nothing), so warn and skip the shifted BDT instead of crashing.
                    # The nominal shift must always be buildable; re-raise if it is not.
                    if jshift == "":
                        raise
                    logger.warning(
                        f"{dataset}: shifted fat-jet var {e} absent for '{jshift}' "
                        f"({len(events)} events, no fat jets in this chunk); skipping its BDT."
                    )
                    continue
                skimmed_events = {
                    **skimmed_events,
                    **bdtVars,
                }

        if self._region == "semilep-tt":
            # concatenate leptons
            leptons = ak.concatenate([muons, electrons], axis=1)
            # sort by pt
            leptons = leptons[ak.argsort(leptons.pt, ascending=False)]

            lepVars = {
                f"lep{key}": pad_val(leptons[var], 2, axis=1)
                for (var, key) in self.skim_vars["Lepton"].items()
            }

            skimmed_events = {
                **skimmed_events,
                **lepVars,
            }

        print("Vars", f"{time.time() - start:.2f}")

        ######################
        # Selection
        ######################

        # OR-ing HLT triggers
        for trigger in self.HLTs[year]:
            if trigger not in events.HLT.fields:
                logger.warning(f"Missing HLT {trigger}!")

        HLT_triggered = np.any(
            np.array(
                [events.HLT[trigger] for trigger in self.HLTs[year] if trigger in events.HLT.fields]
            ),
            axis=0,
        )

        # apply trigger
        apply_trigger = False
        if (not is_run3) and (not isData) and self._region == "signal":
            # in run2 we do not apply the trigger to MC
            apply_trigger = False
        if apply_trigger:
            add_selection("trigger", HLT_triggered, *selection_args)

        # metfilters
        cut_metfilters = np.ones(len(events), dtype="bool")
        for mf in self.met_filters + self.year_met_filters.get(year, []):
            if mf in events.Flag.fields:
                cut_metfilters = cut_metfilters & events.Flag[mf]
            else:
                logger.warning(f"Missing MET filter {mf}!")
        add_selection("met_filters", cut_metfilters, *selection_args)

        # jet veto maps
        if is_run3:
            cut_jetveto = get_jetveto_event(jets, year)
            # TODO(mc-sharing): remove once 2025 has MC of its own, and cut on the year's map only
            # again. The 2024 MC is also the 2025 MC (PostProcess --split-shared-mc), so it keeps
            # the events that pass the 2024 or the 2025 map and saves both decisions;
            # utils.load_samples applies the map of the year the events are used for.
            if year == "2024" and not isData:
                cut_jetveto_2025 = get_jetveto_event(jets, "2025")
                skimmed_events["ak4_jetveto_2024"] = np.asarray(cut_jetveto, dtype=bool)
                skimmed_events["ak4_jetveto_2025"] = np.asarray(cut_jetveto_2025, dtype=bool)
                cut_jetveto = cut_jetveto | cut_jetveto_2025
            add_selection("ak4_jetveto", cut_jetveto, *selection_args)

        if self._region == "pre-sel" or self._region == "signal":
            # >=2 AK8 jets passing selections
            add_selection("ak8_numjets", (ak.num(fatjets) >= 2), *selection_args)

            # >=1 AK8 jets with pT>250 GeV
            cut_pt = np.sum(ak8FatJetVars["ak8FatJetPt"] >= 250, axis=1) >= 1
            add_selection("ak8_pt", cut_pt, *selection_args)

            # H1 mSD >= 50 GeV (nominal or any JMS/JMR shift)
            cut_msd = pass_any_shift(
                bbFatJetVars, "bbFatJetMsd", 0, lambda m: m >= self.preselection["h1_msd"]
            )
            add_selection("ak8bb_msd0", cut_msd, *selection_args)

            # Veto leptons
            add_selection(
                "0lep",
                (ak.sum(veto_muon_sel, axis=1) == 0) & (ak.sum(veto_electron_sel, axis=1) == 0),
                *selection_args,
            )

            if self._region == "signal":
                # TXbb preselection on GloParT-v3 only (H1 = leading jet, H2 = second jet in the
                # TXbb ordering, which is GloParT-v3 for v15 nanoAOD)
                txbb_v3 = "bbFatJet" + txbbstr_to_skimmer["glopart-v3"]
                if txbb_v3 not in bbFatJetVars:
                    raise KeyError(
                        f"{txbb_v3} is not available: the TXbb preselection requires GloParT-v3"
                    )

                # H1 TXbb >= 0.65
                cut_txbb = bbFatJetVars[txbb_v3][:, 0] >= self.preselection["h1_txbb"]
                add_selection("ak8bb_txbb0", cut_txbb, *selection_args)

                # H2 TXbb > 0.05
                cut_txbb1 = bbFatJetVars[txbb_v3][:, 1] > self.preselection["h2_txbb"]
                add_selection("ak8bb_txbb1", cut_txbb1, *selection_args)

                # H1 and H2 GloParT-v3 generic regressed mass in the loose skim window; nominal or
                # any JMS/JMR shift
                mass_lo, mass_hi = self.preselection["h1_mass"]
                cut_mass0 = pass_any_shift(
                    bbFatJetVars,
                    "bbFatJetParT3massGeneric",
                    0,
                    lambda m: (m >= mass_lo) & (m <= mass_hi),
                )
                add_selection("ak8bb_mass0", cut_mass0, *selection_args)

                mass_lo, mass_hi = self.preselection["h2_mass"]
                cut_mass1 = pass_any_shift(
                    bbFatJetVars,
                    "bbFatJetParT3massGeneric",
                    1,
                    lambda m: (m >= mass_lo) & (m <= mass_hi),
                )
                add_selection("ak8bb_mass1", cut_mass1, *selection_args)

        elif self._region == "semiboosted":
            # >= two AK8 jet, selection is same with boosted
            # as skimmer selection is generally looser than AN selection
            # more differences from boosted can be implemented in the postprocessors
            add_selection("ak8_numjets", (ak.num(fatjets) >= 1), *selection_args)

            # AK4 jet noise filter, jet veto map, 2 ak4 jet pT > 30,  eta<2.5, tight ID
            add_selection("ak4_numjets", (ak.num(jets) >= 2), *selection_args)

            # >= two AK4 jets pass loose WP (Run3Summer22)
            add_selection(
                "ak4jet_btag", (ak.sum(jets.btagDeepFlavB >= 0.0583, axis=1) >= 2), *selection_args
            )

            # 0 veto leptons
            add_selection(
                "0lep",
                (ak.sum(veto_muon_sel, axis=1) == 0) & (ak.sum(veto_electron_sel, axis=1) == 0),
                *selection_args,
            )

        elif self._region == "semilep-tt":
            # >=1 "good" isolated lepton with pT>50
            add_selection("lepton_pt", np.sum((leptons.pt > 50), axis=1) >= 1, *selection_args)

            # >=1 AK8 jets with pT>250, mSD>50
            cut_pt_msd = (
                np.sum(
                    (ak8FatJetVars["ak8FatJetPt"] >= 250) & (ak8FatJetVars["ak8FatJetMsd"] >= 50),
                    axis=1,
                )
                >= 1
            )
            add_selection("ak8_pt_msd", cut_pt_msd, *selection_args)

            # MET > 50
            add_selection("met_50", met_pt > 50, *selection_args)

            # >=1 AK4 jet with medium b-tagging ( DeepJet)
            add_selection(
                "ak4jet_btag", ak.sum((jets.btagDeepFlavB >= 0.3091), axis=1) >= 1, *selection_args
            )

        elif self._region == "had-tt":
            # == 2 AK8 jets with pT>300 and mSD>40
            cut_pt_msd = (
                np.sum(
                    (ak8FatJetVars["ak8FatJetPt"] >= 300) & (ak8FatJetVars["ak8FatJetMsd"] >= 40),
                    axis=1,
                )
                == 2
            )
            add_selection("ak8_pt_msd", cut_pt_msd, *selection_args)

            # == 2 AK8 jets with Xbb>0.1
            cut_txbb = (
                (np.sum(ak8FatJetVars["ak8FatJetPNetTXbb"] >= 0.1, axis=1) == 2)
                | (np.sum(ak8FatJetVars["ak8FatJetParTTXbb"] >= 0.05, axis=1) == 2)
                | (np.sum(ak8FatJetVars["ak8FatJetPNetTXbbLegacy"] >= 0.1, axis=1) == 2)
            )
            add_selection("ak8bb_txbb", cut_txbb, *selection_args)

        print("Selection", f"{time.time() - start:.2f}")

        ######################
        # Weights
        ######################

        totals_dict = {"nevents": n_events}

        if isData:
            skimmed_events["weight"] = np.ones(n_events)
        else:
            # LHE V pT of every event, set by gen_selection_V only (Wto2Q-/Zto2Q- with LHEPart)
            lhe_v_pt = genVars.get("GenVLHEPt")
            weights_dict, totals_temp = self.add_weights(
                events,
                year,
                dataset,
                gen_weights,
                gen_selected,
                lhe_v_pt=None if lhe_v_pt is None else lhe_v_pt[:, 0],
            )
            skimmed_events = {**skimmed_events, **weights_dict}
            totals_dict = {**totals_dict, **totals_temp}

        ##############################
        # Reshape and apply selections
        ##############################

        sel_all = selection.all(*selection.names)
        skimmed_events = {
            key: value.reshape(len(skimmed_events["weight"]), -1)[sel_all]
            for (key, value) in skimmed_events.items()
        }

        dataframe = self.to_pandas(skimmed_events)
        fname = events.behavior["__events_factory__"]._partition_key.replace("/", "_") + ".parquet"
        self.dump_table(dataframe, fname)

        output = {"totals": totals_dict, "cutflow": cutflow}
        if isData:
            # entries read from each input file (check_data_files.py)
            meta = events.metadata
            output["processed_entries"] = {meta["filename"]: meta["entrystop"] - meta["entrystart"]}

        print("Return ", f"{time.time() - start:.2f}")
        return {year: {dataset: output}}

    def postprocess(self, accumulator):
        return accumulator

    def add_weights(
        self,
        events,
        year,
        dataset,
        gen_weights,
        gen_selected,
        lhe_v_pt: np.ndarray | None = None,
    ) -> tuple[dict, dict]:
        """Adds weights and variations, saves totals for all norm preserving weights and variations.

        If ``lhe_v_pt`` (per-event LHE V pT) is given, also saves the per-LHE-V-pT-bin totals of
        ``lhevpt_totals`` and, for every norm-preserving variation, ``np_<syst>_lhevpt``.
        """
        weights = Weights(len(events), storeIndividual=True)
        weights.add("genweight", gen_weights)

        add_pileup_weight(
            weights,
            year,
            events.Pileup.nPU.to_numpy(),
            dataset,
            n_true_int=events.Pileup.nTrueInt.to_numpy(),
        )
        add_ps_weight(weights, events.PSWeight)

        logger.debug("weights", extra=weights._weights.keys())

        ###################### Save all the weights and variations ######################

        # these weights should not change the overall normalization, so are saved separately
        norm_preserving_weights = HH4b.hh_vars.norm_preserving_weights

        # dictionary of all weights and variations
        weights_dict = {}
        # dictionary of total # events for norm preserving variations for normalization in postprocessing
        totals_dict = {}

        # nominal
        weights_dict["weight"] = weights.weight()

        # norm preserving weights, used to do normalization in post-processing
        weight_np = weights.partial_weight(include=norm_preserving_weights)
        totals_dict["np_nominal"] = np.sum(weight_np[gen_selected])
        if lhe_v_pt is not None:
            totals_dict.update(lhevpt_totals(lhe_v_pt, weight_np, gen_weights, gen_selected))

        if self._systematics:
            for systematic in list(weights.variations):
                weights_dict[f"weight_{systematic}"] = weights.weight(modifier=systematic)

                if utils.remove_variation_suffix(systematic) in norm_preserving_weights:
                    var_weight = weights.partial_weight(include=norm_preserving_weights)
                    # modify manually
                    if "Down" in systematic and systematic not in weights._modifiers:
                        var_weight = (
                            var_weight / weights._modifiers[systematic.replace("Down", "Up")]
                        )
                    else:
                        var_weight = var_weight * weights._modifiers[systematic]

                    # need to save total # events for each variation for normalization in post-processing
                    totals_dict[f"np_{systematic}"] = np.sum(var_weight[gen_selected])
                    if lhe_v_pt is not None:
                        # per LHE V pT bin, to normalise this variation per bin in a stitch
                        totals_dict[f"np_{systematic}_lhevpt"] = lhevpt_sum(
                            lhevpt_bin_index(lhe_v_pt, gen_selected), var_weight[gen_selected]
                        )

        # TEMP: save each individual weight TODO: remove
        for key in weights._weights:
            weights_dict[f"single_weight_{key}"] = weights.partial_weight([key])

        ###################### alpha_S and PDF variations ######################
        if ("HHTobbbb" in dataset or "HHto4B" in dataset) or dataset.startswith("TTto"):
            scale_weights = get_scale_weights(events)
            if scale_weights is not None:
                weights_dict["scale_weights"] = (
                    scale_weights * weights_dict["weight"][:, np.newaxis]
                )
                totals_dict["np_scale_weights"] = np.sum(
                    (scale_weights * weight_np[:, np.newaxis])[gen_selected], axis=0
                )

        if "HHTobbbb" in dataset or "HHto4B" in dataset:
            pdf_weights = get_pdf_weights(events)
            weights_dict["pdf_weights"] = pdf_weights * weights_dict["weight"][:, np.newaxis]
            totals_dict["np_pdf_weights"] = np.sum(
                (pdf_weights * weight_np[:, np.newaxis])[gen_selected], axis=0
            )

        ###################### Normalization (Step 1) ######################

        weight_norm = self.get_dataset_norm(year, dataset)
        # normalize all the weights to xsec, needs to be divided by totals in Step 2 in post-processing
        for key, val in weights_dict.items():
            weights_dict[key] = val * weight_norm

        # save the unnormalized weight, to confirm that it's been normalized in post-processing
        weights_dict["weight_noxsec"] = weights.weight()

        # TODO(mc-sharing): remove once 2025 has MC of its own. The 2024 MC is also the 2025 MC
        # (PostProcess --split-shared-mc): save the ratios of the 2025 to the 2024 pileup weights
        # (2025 nominal, up, down over the 2024 nominal), which turn every weight column into its
        # 2025 version, and the totals of the 2025 nominal, up and down; utils.load_samples
        # reweights and normalizes the events used for 2025 with them.
        if year == "2024":
            pu24 = weights.partial_weight(include=["pileup"])
            pu25 = get_pileup_weights("2025", events.Pileup.nTrueInt.to_numpy())
            ratios = np.stack([pu25[var] / pu24 for var in ["nominal", "up", "down"]], axis=1)
            weights_dict["pileup_2025_over_2024"] = ratios
            for i, label in enumerate(["nominal", "pileupUp", "pileupDown"]):
                totals_dict[f"np_{label}_pu2025"] = np.sum((weight_np * ratios[:, i])[gen_selected])

        return weights_dict, totals_dict

    def getBDT(
        self, bbFatJetVars: dict, vbfJetVars: dict, ak4JetAwayVars: dict, met_pt, jshift: str = ""
    ):
        """Calculates BDT"""

        def disc_TXbb(txbb_array):
            # define binning
            bins = [0, 0.8, 0.9, 0.94, 0.97, 0.99, 1]

            # discretize the TXbb variable into len(bins)-1  integer categories
            bin_indices = np.digitize(txbb_array, bins)

            # clip just to be safe
            bin_indices = np.clip(bin_indices, 1, len(bins) - 1)

            return bin_indices

        key_map = get_var_mapping(jshift)

        # makedataframe from v13_glopartv2
        # NOTE: this bdt assumes mass = raw mass
        reg_mass_branch = "bbFatJet" + txbbstr_to_mass_branch[self.txbb]
        txbb_branch = "bbFatJet" + txbbstr_to_skimmer[self.txbb]
        jets = vector.array(
            {
                "pt": bbFatJetVars[key_map("bbFatJetPt")],
                "phi": bbFatJetVars[key_map("bbFatJetPhi")],
                "eta": bbFatJetVars[key_map("bbFatJetEta")],
                "M": bbFatJetVars[key_map(reg_mass_branch)],
            }
        )
        h1 = jets[:, 0]
        h2 = jets[:, 1]
        hh = jets[:, 0] + jets[:, 1]
        vbfjets = vector.array(
            {
                "pt": vbfJetVars[key_map("VBFJetPt")],
                "phi": vbfJetVars[key_map("VBFJetPhi")],
                "eta": vbfJetVars[key_map("VBFJetEta")],
                "M": vbfJetVars[key_map("VBFJetMass")],
            }
        )
        vbf1 = vbfjets[:, 0]
        vbf2 = vbfjets[:, 1]
        jj = vbfjets[:, 0] + vbfjets[:, 1]
        ak4away = vector.array(
            {
                "pt": ak4JetAwayVars[key_map("AK4JetAwayPt")],
                "phi": ak4JetAwayVars[key_map("AK4JetAwayPhi")],
                "eta": ak4JetAwayVars[key_map("AK4JetAwayEta")],
                "M": ak4JetAwayVars[key_map("AK4JetAwayMass")],
            }
        )
        ak4away1 = ak4away[:, 0]
        ak4away2 = ak4away[:, 1]
        h1ak4away1 = h1 + ak4away1
        h2ak4away2 = h2 + ak4away2
        bdt_events = pd.DataFrame(
            {
                # dihiggs system
                key_map("HHPt"): hh.pt,
                key_map("HHeta"): hh.eta,
                key_map("HHmass"): hh.mass,
                # met in the event
                key_map("MET"): met_pt,
                # fatjet tau32
                key_map("H1T32"): bbFatJetVars[key_map("bbFatJetTau3OverTau2")][:, 0],
                key_map("H2T32"): bbFatJetVars[key_map("bbFatJetTau3OverTau2")][:, 1],
                # fatjet mass
                key_map("H1Mass"): bbFatJetVars[key_map(reg_mass_branch)][:, 0],
                # fatjet kinematics
                key_map("H1Pt"): h1.pt,
                key_map("H2Pt"): h2.pt,
                key_map("H1eta"): h1.eta,
                # xbb
                key_map("H1Xbb"): disc_TXbb(bbFatJetVars[key_map(txbb_branch)][:, 0]),
                # ratios
                key_map("H1Pt_HHmass"): h1.pt / hh.mass,
                key_map("H2Pt_HHmass"): h2.pt / hh.mass,
                key_map("H1Pt/H2Pt"): h1.pt / h2.pt,
                # vbf mjj and eta_jj
                key_map("VBFjjMass"): jj.mass,
                key_map("VBFjjDeltaEta"): np.abs(vbf1.eta - vbf2.eta),
                # AK4JetAway
                key_map("H1AK4JetAway1dR"): h1.deltaR(ak4away1),
                key_map("H2AK4JetAway2dR"): h2.deltaR(ak4away2),
                key_map("H1AK4JetAway1mass"): h1ak4away1.mass,
                key_map("H2AK4JetAway2mass"): h2ak4away2.mass,
            }
        )
        # perform BDT inference
        preds = self.bdt_model.predict_proba(bdt_events)

        # store BDT output
        bdtVars = {}
        jlabel = "" if jshift == "" else "_" + jshift
        # weight for ttbar probability
        weight_ttbar = 1
        if preds.shape[1] == 2:  # binary BDT only
            bdtVars[f"bdt_score{jlabel}"] = preds[:, 1]
        elif preds.shape[1] == 3:  # multi-class BDT with ggF HH, QCD, ttbar classes
            bdtVars[f"bdt_score{jlabel}"] = preds[:, 0]  # ggF HH
        elif preds.shape[1] == 4:  # multi-class BDT with ggF HH, VBF HH, QCD, ttbar classes
            bg_tot = np.sum(preds[:, 2:], axis=1)
            bdtVars[f"bdt_score{jlabel}"] = preds[:, 0] / (preds[:, 0] + bg_tot)
            bdtVars[f"bdt_score_vbf{jlabel}"] = preds[:, 1] / (
                preds[:, 1] + preds[:, 2] + weight_ttbar * preds[:, 3]
            )

        return bdtVars
