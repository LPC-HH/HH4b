"""
Creates datacards for Higgs Combine using hist.Hist templates output from PostProcess.py
(1) Adds systematics for all samples,
(2) Sets up data-driven QCD background estimate ('rhalphabet' method)

Based on https://github.com/rkansal47/HHbbVV/blob/main/src/HHbbVV/postprocessing/CreateDatacard.py

Authors: Raghav Kansal
"""

# ruff: noqa: PLC0206

from __future__ import annotations

# from utils import add_bool_arg
import argparse
import json
import logging
import pickle
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np
import rhalphalib as rl
from datacardHelpers import (
    ShapeVar,
    Syst,
    add_bool_arg,
    combine_templates,
    get_effect_updown,
    rem_neg,
    sum_templates,
)
from hist import Hist

from HH4b.hh_vars import (
    LUMI,
    data_key,
    jecs,
    jmsr,
    qcd_key,
    sig_keys_ggf,
    sig_keys_vbf,
    ttbarsfs_decorr_ggfbdt_bins,
    ttbarsfs_decorr_txbb_bins,
    ttbarsfs_decorr_vbfbdt_bins,
    txbbsfs_decorr_pt_bins,
    txbbsfs_decorr_txbb_wps,
)
from HH4b.hh_vars import (
    years as hh_years,
)

try:
    rl.util.install_roofit_helpers()
    rl.ParametericSample.PreferRooParametricHist = False
except:
    print("rootfit install failed - not an issue for VBF")

# logging.basicConfig(level=logging.DEBUG)
logging.basicConfig(level=logging.INFO)
adjust_posdef_yields = False


parser = argparse.ArgumentParser()
parser.add_argument(
    "--templates-dir",
    default="",
    type=str,
    help="input pickle file of dict of hist.Hist templates",
)

add_bool_arg(parser, "sig-separate", "separate templates for signals and bgs", default=False)

parser.add_argument("--cards-dir", default="cards", type=str, help="output card directory")

parser.add_argument("--mcstats-threshold", default=100, type=float, help="mcstats threshold n_eff")
parser.add_argument(
    "--epsilon",
    default=1e-2,
    type=float,
    help="epsilon to avoid numerical errs - also used to decide whether to add mc stats error",
)
parser.add_argument(
    "--scale-templates", default=None, type=float, help="scale all templates for bias tests"
)
parser.add_argument(
    "--min-qcd-val", default=1e-3, type=float, help="clip the pass QCD to above a minimum value"
)

add_bool_arg(parser, "only-sm", "Only add SM HH samples", default=False)
parser.add_argument(
    "--sig-samples",
    default=sig_keys_ggf + sig_keys_vbf,
    nargs="*",
    type=str,
    help="specify signals",
)

parser.add_argument(
    "--nTF",
    default=None,
    nargs="*",
    type=int,
    help="order of polynomial for TF in [vbf cat, cat 1, cat 2, cat 3]. Default is [0, 0, 1, 1]",
)
parser.add_argument(
    "--regions",
    default="all",
    type=str,
    help="regions for which to make cards",
    choices=["pass_vbf", "pass_bin1", "pass_bin2", "pass_bin3", "all"],
)
parser.add_argument("--model-name", default=None, type=str, help="output model name")
parser.add_argument(
    "--year",
    type=str,
    default="2022-2023",
    choices=hh_years + ["2022-2023", "2022-2024", "2022-2025"],
    help="years to make datacards for",
)
parser.add_argument(
    "--txbb",
    type=str,
    default="",
    choices=["pnet-legacy", "pnet-v12", "glopart-v2", "glopart-v3"],
    help="version of TXbb tagger/mass regression to use",
)
parser.add_argument(
    "--bdt-model",
    type=str,
    default="24May31_lr_0p02_md_8_AK4Away",
    help="BDT model to load",
)
add_bool_arg(parser, "mcstats", "add mc stats nuisances", default=True)
add_bool_arg(parser, "bblite", "use barlow-beeston-lite method", default=True)
add_bool_arg(parser, "unblinded", "unblinded so skip blinded parts", default=False)
add_bool_arg(parser, "ttbar-rate-param", "Add freely floating ttbar rate param", default=False)
add_bool_arg(
    parser,
    "mc-closure",
    "Perform MC closure test (fill data_obs with sum of MC bkg.",
    default=False,
)
add_bool_arg(parser, "jmsr", "Do JMS/JMR uncertainties", default=True)
add_bool_arg(parser, "jesr", "Do JES/JER uncertainties", default=True)
add_bool_arg(
    parser, "thu-hh", "Add THU_HH uncertainty; remove for HH inference framework", default=True
)
add_bool_arg(
    parser,
    "theory-acceptance",
    "Signal theory-acceptance nuisances (ps_isr, ps_fsr, QCDScaleacc, PDFacc) as lnN per category; "
    "templates made before the PDF fix of 2026-10-28 need --no-theory-acceptance (NaN PDF variations)",
    default=True,
)
parser.add_argument(
    "--shape-empty-bin-floor",
    default=1e-10,
    type=float,
    help="floor (events) on a process's nominal in the bins where it is 0 but one of its shape "
    "variations in that region is > 0, so that shifts INTO empty bins are kept; 0 = old behaviour "
    "(shape effect 1 wherever the nominal is 0, i.e. such shifts are dropped)",
)
add_bool_arg(
    parser,
    "jmsr-2425-fullmc",
    "build the 2024 and 2025 JMS/JMR shifts from the full 2024 MC (both --split-shared-mc halves, "
    "lumi-scaled and averaged; separate 2024 and 2025 nuisances kept)",
    default=True,
)
add_bool_arg(
    parser,
    "jmr-symmetrize",
    "treat the glopart-v3 JMR as one-sided: ignore the JMR-down templates and give combine the "
    "JMR-up variation mirrored about the nominal, Down = max(2 x Nominal - Up, 0) per bin",
    default=True,
)
args = parser.parse_args()


CMS_PARAMS_LABEL = "CMS_bbbb_hadronic"
MCB_LABEL = "MCBlinded"
qcd_data_key = "qcd_datadriven"
blind_window = [110, 140]

if args.nTF is None:
    if args.regions == "all":
        args.nTF = [0, 0, 0, 0]
    else:
        args.nTF = [0]

print("Transfer factors:", args.nTF)

if args.regions == "all":
    signal_regions = ["pass_vbf", "pass_bin1", "pass_bin2", "pass_bin3"]
else:
    signal_regions = [args.regions]

# (name in templates, name in cards)
mc_samples = OrderedDict(
    [
        ("ttbar", "ttbar"),
        ("vhtobb", "VH_hbb"),
        ("zz", "ZZ"),
        ("nozzdiboson", "other_diboson"),
        ("vjets", "vjets"),
        ("tthtobb", "ttH_hbb"),
    ]
)

mc_samples_sig = OrderedDict(
    [
        ("hh4b", "ggHH_kl_1_kt_1_13p6TeV_hbbhbb"),
        ("hh4b-kl0", "ggHH_kl_0_kt_1_13p6TeV_hbbhbb"),
        ("hh4b-kl2p45", "ggHH_kl_2p45_kt_1_13p6TeV_hbbhbb"),
        ("hh4b-kl5", "ggHH_kl_5_kt_1_13p6TeV_hbbhbb"),
        ("vbfhh4b", "qqHH_CV_1_C2V_1_kl_1_13p6TeV_hbbhbb"),
        ("vbfhh4b-k2v0", "qqHH_CV_1_C2V_0_kl_1_13p6TeV_hbbhbb"),
        ("vbfhh4b-kv1p74-k2v1p37-kl14p4", "qqHH_CV_1p74_C2V_1p37_kl_14p4_13p6TeV_hbbhbb"),
        ("vbfhh4b-kvm0p012-k2v0p03-kl10p2", "qqHH_CV_m0p012_C2V_0p03_kl_10p2_13p6TeV_hbbhbb"),
        ("vbfhh4b-kvm0p758-k2v1p44-klm19p3", "qqHH_CV_m0p758_C2V_1p44_kl_m19p3_13p6TeV_hbbhbb"),
        ("vbfhh4b-kvm0p962-k2v0p959-klm1p43", "qqHH_CV_m0p962_C2V_0p959_kl_m1p43_13p6TeV_hbbhbb"),
        ("vbfhh4b-kvm1p21-k2v1p94-klm0p94", "qqHH_CV_m1p21_C2V_1p94_kl_m0p94_13p6TeV_hbbhbb"),
        ("vbfhh4b-kvm1p6-k2v2p72-klm1p36", "qqHH_CV_m1p6_C2V_2p72_kl_m1p36_13p6TeV_hbbhbb"),
        ("vbfhh4b-kvm1p83-k2v3p57-klm3p39", "qqHH_CV_m1p83_C2V_3p57_kl_m3p39_13p6TeV_hbbhbb"),
        ("vbfhh4b-kv2p12-k2v3p87-klm5p96", "qqHH_CV_2p12_C2V_3p87_kl_m5p96_13p6TeV_hbbhbb"),
    ]
)

bg_keys = list(mc_samples.keys())
single_h_keys = ["vhtobb", "tthtobb"]

if args.only_sm:
    sig_keys_ggf, sig_keys_vbf = ["hh4b"], ["vbfhh4b"]

all_sig_keys = sig_keys_ggf + sig_keys_vbf
sig_keys = []
hist_names = {}  # names of hist files for the samples

for key in all_sig_keys:
    # check in case single sig sample is specified
    if args.sig_samples is None or key in args.sig_samples:
        # change names to match HH combination convention
        mc_samples[key] = mc_samples_sig[key]
        sig_keys.append(key)


all_mc = list(mc_samples.keys())


if args.year == "2022-2024":
    years = ["2022", "2022EE", "2023", "2023BPix", "2024"]
elif args.year == "2022-2025":
    # all six eras; 2025 has no native MC (built from half of 2024 via --split-shared-mc)
    years = ["2022", "2022EE", "2023", "2023BPix", "2024", "2025"]
elif args.year == "2022-2023":
    years = ["2022", "2022EE", "2023", "2023BPix"]
else:
    years = [args.year]
full_lumi = sum(LUMI[y] for y in years)

jmsr_keys = sig_keys + ["vhtobb", "zz", "nozzdiboson"]


br_hbb_values = dict.fromkeys(sig_keys, 1.0124**2)
br_hbb_values.update(dict.fromkeys(single_h_keys, 1.0124))
br_hbb_values_down = dict.fromkeys(sig_keys, 0.9874**2)
br_hbb_values_down.update(dict.fromkeys(single_h_keys, 0.9874))
# dictionary of nuisance params -> (modifier, samples affected by it, value)
nuisance_params = {
    # https://gitlab.cern.ch/hh/naming-conventions#experimental-uncertainties
    # https://gitlab.cern.ch/hh/naming-conventions#theory-uncertainties
    "BR_hbb": Syst(
        prior="lnN",
        samples=sig_keys + single_h_keys,
        value=br_hbb_values,
        value_down=br_hbb_values_down,
        diff_samples=True,
    ),
    "pdf_gg": Syst(prior="lnN", samples=["ttbar"], value=1.042),
    # "pdf_qqbar": Syst(prior="lnN", samples=["ST"], value=1.027),
    "pdf_Higgs_ggHH": Syst(prior="lnN", samples=sig_keys_ggf, value=1.030),
    "pdf_Higgs_qqHH": Syst(prior="lnN", samples=sig_keys_vbf, value=1.021),
    # TODO: add these for single Higgs backgrounds
    # "pdf_Higgs_gg": Syst(prior="lnN", samples=ggfh_keys, value=1.019),
    "QCDscale_ttbar": Syst(
        prior="lnN",
        samples=["ST", "ttbar"],
        value={"ST": 1.03, "ttbar": 1.024},
        value_down={"ST": 0.978, "ttbar": 0.965},
        diff_samples=True,
    ),
    "QCDscale_qqHH": Syst(prior="lnN", samples=sig_keys_vbf, value=1.0003, value_down=0.9996),
    "THU_HH": Syst(
        prior="lnN",
        samples=sig_keys_ggf,
        value={"hh4b": 1.06, "hh4b-kl0": 1.08, "hh4b-kl2p45": 1.06, "hh4b-kl5": 1.18},
        value_down={"hh4b": 0.77, "hh4b-kl0": 0.82, "hh4b-kl2p45": 0.75, "hh4b-kl5": 0.87},
        diff_samples=True,
    ),
}
# Lumi uncertainties, weighted by fraction of data in each era (only for eras in this fit)
if any(y in years for y in ["2022", "2022EE"]):
    _lumi_2022 = sum(LUMI[y] for y in ["2022", "2022EE"] if y in years)
    nuisance_params["lumi_2022"] = Syst(
        prior="lnN", samples=all_mc, value=1 + 0.014 * _lumi_2022 / full_lumi
    )
if any(y in years for y in ["2023", "2023BPix"]):
    _lumi_2023 = sum(LUMI[y] for y in ["2023", "2023BPix"] if y in years)
    nuisance_params["lumi_2023"] = Syst(
        prior="lnN", samples=all_mc, value=1 + 0.013 * _lumi_2023 / full_lumi
    )
if "2024" in years:
    nuisance_params["lumi_2024"] = Syst(
        prior="lnN", samples=all_mc, value=1 + 0.012 * LUMI["2024"] / full_lumi
    )
if "2025" in years:
    nuisance_params["lumi_2025"] = Syst(
        prior="lnN", samples=all_mc, value=1 + 0.012 * LUMI["2025"] / full_lumi
    )
if not args.thu_hh:
    del nuisance_params["THU_HH"]

rate_params = {}
if args.ttbar_rate_param:
    rate_params = {
        "ttbar": {
            region: rl.IndependentParameter(f"{CMS_PARAMS_LABEL}_rp_ttbar_{region}", 1.0, 0, 10)
            for region in signal_regions
        }
    }

nuisance_params_dict = {
    param: rl.NuisanceParameter(param, syst.prior) for param, syst in nuisance_params.items()
}

# dictionary of correlated shape systematics: name in templates -> name in cards, etc.
corr_year_shape_systs = {
    "JES": Syst(name="CMS_scale_j", prior="shape", samples=all_mc),
    "ttbarSF_pTjj": Syst(
        name=f"{CMS_PARAMS_LABEL}_ttbar_sf_ptjj",
        prior="shape",
        samples=["ttbar"],
        convert_shape_to_lnN=True,
    ),
    "ttbarSF_tau32": Syst(
        name=f"{CMS_PARAMS_LABEL}_ttbar_sf_tau32",
        prior="shape",
        samples=["ttbar"],
        convert_shape_to_lnN=True,
    ),
    "trigger": Syst(name=f"{CMS_PARAMS_LABEL}_trigger", prior="shape", samples=all_mc),
    # Signal theory acceptance: parton-shower ISR/FSR, the QCD scale envelope and PDF (+ alpha_s), each
    # variation normalized to its own generator-level total, so only the acceptance changes (the
    # inclusive cross-section uncertainties are the lnN pdf_Higgs_*, QCDscale_qqHH and THU_HH above).
    # Applied as lnN per category: as shapes, their MC-statistics fluctuations in the sparse Bin 1 and
    # VBF categories give the fit spurious freedom. They were left out from 2026-08-31 to 2026-10-28:
    # the templates of the 2025-12-02 skim (no sigma x L in its weights) came out 1/(sigma x L) of the
    # nominal, and the PDF ones NaN in empty bins (--no-theory-acceptance keeps them out).
    "FSRPartonShower": Syst(
        name="ps_fsr", prior="shape", samples=sig_keys, samples_corr=True, convert_shape_to_lnN=True
    ),
    "ISRPartonShower": Syst(
        name="ps_isr", prior="shape", samples=sig_keys, samples_corr=True, convert_shape_to_lnN=True
    ),
    "scale": Syst(
        name=f"{CMS_PARAMS_LABEL}_QCDScaleacc",
        prior="shape",
        samples=sig_keys,
        samples_corr=True,
        separate_prod_modes=True,
        convert_shape_to_lnN=True,
    ),
    "pdf": Syst(
        name=f"{CMS_PARAMS_LABEL}_PDFacc",
        prior="shape",
        samples=sig_keys,
        samples_corr=True,
        separate_prod_modes=True,
        convert_shape_to_lnN=True,
    ),
}

if not args.theory_acceptance:
    for skey in ["FSRPartonShower", "ISRPartonShower", "scale", "pdf"]:
        del corr_year_shape_systs[skey]

ttsf_ggfbdtshape_bins = ttbarsfs_decorr_ggfbdt_bins.get(
    args.bdt_model, ttbarsfs_decorr_ggfbdt_bins["25Feb5_v13_glopartv2_rawmass"]
)
ttsf_vbfbdtshape_bins = ttbarsfs_decorr_vbfbdt_bins.get(
    args.bdt_model, ttbarsfs_decorr_vbfbdt_bins["25Feb5_v13_glopartv2_rawmass"]
)

for i in range(len(ttsf_ggfbdtshape_bins) - 1):
    label = f"ttbarSF_ggF_BDT_bin_{ttsf_ggfbdtshape_bins[i]}_{ttsf_ggfbdtshape_bins[i+1]}"
    name = f"{CMS_PARAMS_LABEL}_ttbar_sf_ggf_bdt_bin_{ttsf_ggfbdtshape_bins[i]}_{ttsf_ggfbdtshape_bins[i+1]}"
    corr_year_shape_systs[label] = Syst(
        name=name,
        prior="shape",
        samples=["ttbar"],
        convert_shape_to_lnN=True,
    )

if args.bdt_model in ttsf_vbfbdtshape_bins:
    for i in range(len(ttsf_vbfbdtshape_bins) - 1):
        label = f"ttbarSF_VBF_BDT_bin_{ttsf_vbfbdtshape_bins[i]}_{ttsf_vbfbdtshape_bins[i+1]}"
        name = f"{CMS_PARAMS_LABEL}_ttbar_sf_vbf_bdt_bin_{ttsf_vbfbdtshape_bins[i]}_{ttsf_vbfbdtshape_bins[i+1]}"
        corr_year_shape_systs[label] = Syst(
            name=name,
            prior="shape",
            samples=["ttbar"],
            convert_shape_to_lnN=True,
        )

uncorr_year_shape_systs = {
    "pileup": Syst(name="CMS_pileup", prior="shape", samples=all_mc),
    "JER": Syst(
        name="CMS_res_j",
        prior="shape",
        samples=all_mc,
        convert_shape_to_lnN=True,
        uncorr_years={
            "2022": ["2022"],
            "2022EE": ["2022EE"],
            "2023": ["2023"],
            "2023BPix": ["2023BPix"],
            "2024": ["2024"],
        },
    ),
    "JMS": Syst(
        name=f"{CMS_PARAMS_LABEL}_jms",
        prior="shape",
        samples=jmsr_keys,
        uncorr_years={
            "2022": ["2022"],
            "2022EE": ["2022EE"],
            "2023": ["2023"],
            "2023BPix": ["2023BPix"],
            "2024": ["2024"],
        },
    ),
    "JMR": Syst(
        name=f"{CMS_PARAMS_LABEL}_jmr",
        prior="shape",
        samples=jmsr_keys,
        uncorr_years={
            "2022": ["2022"],
            "2022EE": ["2022EE"],
            "2023": ["2023"],
            "2023BPix": ["2023BPix"],
            "2024": ["2024"],
        },
    ),
}
ttsf_xbb_bins = ttbarsfs_decorr_txbb_bins.get(args.txbb, ttbarsfs_decorr_txbb_bins["glopart-v2"])
for i in range(len(ttsf_xbb_bins) - 1):
    label = f"ttbarSF_Xbb_bin_{ttsf_xbb_bins[i]}_{ttsf_xbb_bins[i+1]}"
    name = f"{CMS_PARAMS_LABEL}_ttbar_sf_xbb_bin_{ttsf_xbb_bins[i]}_{ttsf_xbb_bins[i+1]}"
    uncorr_year_shape_systs[label] = Syst(
        name=name,
        prior="shape",
        samples=["ttbar"],
        convert_shape_to_lnN=True,
        uncorr_years={
            "2022": ["2022", "2022EE"],
            "2023": ["2023", "2023BPix"],
            "2024": ["2024"],
            "2025": ["2025"],
        },
    )
TXbb_pt_corr_bins = txbbsfs_decorr_pt_bins.get(args.txbb, txbbsfs_decorr_pt_bins["glopart-v2"])
TXbb_wps = txbbsfs_decorr_txbb_wps.get(args.txbb, txbbsfs_decorr_txbb_wps["glopart-v2"])

for wp in TXbb_wps:
    for j in range(len(TXbb_pt_corr_bins[wp]) - 1):
        label = f"TXbbSF_uncorrelated_{wp}_pT_bin_{TXbb_pt_corr_bins[wp][j]}_{TXbb_pt_corr_bins[wp][j+1]}"
        name = f"{CMS_PARAMS_LABEL}_txbb_sf_uncorrelated_{wp}_pt_bin_{TXbb_pt_corr_bins[wp][j]}_{TXbb_pt_corr_bins[wp][j+1]}"
        uncorr_year_shape_systs[label] = Syst(
            name=name,
            prior="shape",
            samples=sig_keys + ["vhtobb", "zz", "tthtobb", "vjets", "nozzdiboson"],
            convert_shape_to_lnN=True,
            uncorr_years={
                "2022": ["2022", "2022EE"],
                "2023": ["2023", "2023BPix"],
                "2024": ["2024"],
                "2025": ["2025"],
            },
        )


def templates_have_glopartv3_jmsr(templates_dir: str) -> bool:
    """Whether PostProcess made these templates with the glopart-v3 JMS/JMR correction on.

    Read from the templates' args.txt (``'glopartv3_jmsr': True`` with ``'txbb': 'glopart-v3'``).
    Templates made before the flag existed have no such entry, and their JMS/JMR templates equal
    the nominal ones (the v15 skim leaves the glopart-v3 mass uncorrected).
    """
    args_file = Path(templates_dir) / "args.txt"
    if not args_file.is_file():
        return False
    text = args_file.read_text()
    return bool(
        re.search(r"'glopartv3_jmsr':\s*True", text) and re.search(r"'txbb':\s*'glopart-v3'", text)
    )


def templates_have_split_shared_mc(templates_dir: str) -> bool:
    """Whether PostProcess made these templates with --split-shared-mc (args.txt), i.e. the 2024
    and 2025 MC templates are the two event-parity halves of the 2024 MC, each renormalised by 1/f
    and scaled to its own era luminosity."""
    args_file = Path(templates_dir) / "args.txt"
    return args_file.is_file() and bool(
        re.search(r"'split_shared_mc':\s*True", args_file.read_text())
    )


# 2025 gets its own JMS/JMR nuisance only for templates made with the glopart-v3 JMS/JMR
# correction, whose 2025 JMS/JMR templates are real variations. Older templates (JMS/JMR equal to
# nominal) keep exactly the cards they had.
if "2025" in years and templates_have_glopartv3_jmsr(args.templates_dir):
    for skey in ["JMS", "JMR"]:
        uncorr_year_shape_systs[skey].uncorr_years["2025"] = ["2025"]
    logging.info("glopart-v3 JMS/JMR templates: separate JMS/JMR nuisances for 2025 as well")

# 2025 JER: PLACEHOLDER borrowed from 2024. 2025 has no MC of its own (PostProcess
# --split-shared-mc builds it from half of the 2024 MC) and no JER measurement, so its JER
# templates carry the 2024 MC JER variation (the 2024 MC JER SFs, which are the 2023BPix
# Summer23BPixPrompt23 RunD JRV1 SFs, see corrections/archive/build_jec.py). It gets its own
# nuisance, CMS_res_j_2025, uncorrelated with the other eras like every JER nuisance; replace the
# values once 2025 MC and 2025 JER SFs exist. Cards without 2025 are unchanged.
if "2025" in years:
    uncorr_year_shape_systs["JER"].uncorr_years["2025"] = ["2025"]
    logging.info("2025: separate JER nuisance (placeholder: 2024 JER variation of the 2024 MC)")

if not args.jmsr:
    del uncorr_year_shape_systs["JMR"]
    del uncorr_year_shape_systs["JMS"]

if not args.jesr:
    del corr_year_shape_systs["JES"]
    del uncorr_year_shape_systs["JER"]

# 2024/2025 JMS/JMR shifts from the full 2024 MC (fix of 2026-09-29, default on). With
# --split-shared-mc each era's shift is an independent estimate from half of the 2024 MC;
# `jmsr_2425_fullmc` averages the two (lumi-scaled) estimates. 2024 and 2025 keep their
# separate nuisances.
jmsr_fullmc_on = False
if not args.jmsr_2425_fullmc:
    logging.info("--no-jmsr-2425-fullmc: 2024/2025 JMS/JMR shifts from each era's own MC half")
elif not args.jmsr:
    logging.info("jmsr-2425-fullmc: not applied (no JMS/JMR nuisances, --no-jmsr)")
elif not ("2024" in years and "2025" in years):
    logging.info("jmsr-2425-fullmc: not applied (needs both 2024 and 2025 in --year)")
elif not templates_have_split_shared_mc(args.templates_dir):
    logging.info("jmsr-2425-fullmc: not applied (templates not made with --split-shared-mc)")
else:
    jmsr_fullmc_on = True
    logging.info(
        "jmsr-2425-fullmc: 2024 and 2025 JMS/JMR shifts built from the full 2024 MC (both "
        "split halves, lumi-scaled and averaged); separate 2024/2025 nuisances kept"
    )

# One-sided JMR (--jmr-symmetrize; meeting of 2026-10-06). The GloParT-v3 JMR placeholder can only
# widen the mass, so its JMR-down templates equal the nominal, and a one-sided morph makes combine's
# interpolation non-monotonic for theta < 0. Combine gets instead the JMR-up variation mirrored
# about the nominal (`mirror_up`), per bin with N the nominal yield and r = Up / N:
#
#     Down = N x (2 - r) = 2 N - Up, floored at 0
#
# rhalphalib's own symmetrization (setParamEffect with effect_down=None) is wrong for shape
# nuisances: it builds Down = N x (N - |N - r|), mixing a yield with a ratio (Down = Up above ~1
# event, negative below); even the relative form N x (1 - |r - 1|) gives Down = Up where r < 1, i.e.
# in the peak bins of a widening. The measured glopart-v2 and PNet JMR keep their down templates.
symmetrized_shape_systs = set()
if args.jmr_symmetrize and args.jmsr and templates_have_glopartv3_jmsr(args.templates_dir):
    symmetrized_shape_systs.add("JMR")
    logging.info("jmr-symmetrize: JMR-down templates ignored, Down = max(2 x Nominal - Up, 0)")

# Empty-bin floor (fix of 2026-09-29, default on): see `floor_empty_bins` in fill_regions.
if args.shape_empty_bin_floor > 0:
    logging.info(
        f"shape-empty-bin-floor {args.shape_empty_bin_floor:g}: a process's nominal is floored "
        "in bins where it is 0 but a shape variation is > 0, so shifts into empty bins are kept"
    )
else:
    logging.info("shape-empty-bin-floor 0: old behaviour, shifts into empty bins are dropped")

if args.ttbar_rate_param:
    # remove all ttbarSF systematics
    for key in list(corr_year_shape_systs.keys()):
        if "ttbarSF" in key:
            del corr_year_shape_systs[key]
    for key in list(uncorr_year_shape_systs.keys()):
        if "ttbarSF" in key:
            del uncorr_year_shape_systs[key]

# Filter uncorr_years to only include eras being processed in this run
for syst in uncorr_year_shape_systs.values():
    syst.uncorr_years = {
        label: yrs for label, yrs in syst.uncorr_years.items() if any(y in years for y in yrs)
    }

shape_systs_dict = {}
for skey, syst in corr_year_shape_systs.items():
    if not syst.samples_corr:
        # separate nuisance param for each affected sample
        for sample in syst.samples:
            if sample not in mc_samples:
                continue
            shape_systs_dict[f"{skey}_{sample}"] = rl.NuisanceParameter(
                f"{syst.name}_{mc_samples[sample]}", "lnN" if syst.convert_shape_to_lnN else "shape"
            )
    elif syst.decorrelate_regions:
        # separate nuisance param for each region
        for region in signal_regions + ["fail"]:
            shape_systs_dict[f"{skey}_{region}"] = rl.NuisanceParameter(
                f"{syst.name}_{region}", "lnN" if syst.convert_shape_to_lnN else "shape"
            )
    elif syst.separate_prod_modes:
        # separate nuisance param for each production mode
        for prod_mode in ["ggHH", "qqHH"]:
            shape_systs_dict[f"{skey}_{prod_mode}"] = rl.NuisanceParameter(
                f"{syst.name}_{prod_mode}", "lnN" if syst.convert_shape_to_lnN else "shape"
            )
    else:
        shape_systs_dict[skey] = rl.NuisanceParameter(
            syst.name, "lnN" if syst.convert_shape_to_lnN else "shape"
        )
for skey, syst in uncorr_year_shape_systs.items():
    for uncorr_label in syst.uncorr_years:
        shape_systs_dict[f"{skey}_{uncorr_label}"] = rl.NuisanceParameter(
            f"{syst.name}_{uncorr_label}", "lnN" if syst.convert_shape_to_lnN else "shape"
        )


def get_templates(
    templates_dir: str,
    years: list[str],
    sig_separate: bool,
    scale: float | None = None,
    jmsr_fullmc: bool = False,
):
    """Loads templates, combines bg and sig templates if separate, sums across all years.
    ``jmsr_fullmc``: 2024/2025 JMS/JMR shifts from the full 2024 MC (`jmsr_2425_fullmc`)."""
    templates_dict: dict[str, dict[str, Hist]] = {}

    if not sig_separate:
        # signal and background templates in same hist, just need to load and sum across years
        for year in years:
            with Path(f"{templates_dir}/{year}_templates.pkl").open("rb") as f:
                templates_dict[year] = rem_neg(pickle.load(f))
    else:
        # signal and background in different hists - need to combine them into one hist
        for year in years:
            with Path(f"{templates_dir}/backgrounds/{year}_templates.pkl").open("rb") as f:
                bg_templates = rem_neg(pickle.load(f))

            sig_templates = []

            for sig_key in sig_keys:
                with Path(f"{templates_dir}/{hist_names[sig_key]}/{year}_templates.pkl").open(
                    "rb"
                ) as f:
                    sig_templates.append(rem_neg(pickle.load(f)))

            templates_dict[year] = combine_templates(bg_templates, sig_templates)

    if scale is not None and scale != 1:
        for year in templates_dict:
            for key in templates_dict[year]:
                templates_dict[year][key] = templates_dict[year][key] * scale

    if jmsr_fullmc:
        jmsr_2425_fullmc(templates_dict, jmsr_keys, years)

    templates_summed: dict[str, Hist] = sum_templates(templates_dict, years)  # sum across years
    return templates_dict, templates_summed


def jmsr_2425_fullmc(
    templates_dict: dict[str, dict[str, Hist]], samples: list[str], years: list[str]
):
    """Replace the 2024 and 2025 JMS/JMR variations by full-2024-MC estimates, in place.

    With --split-shared-mc, 2024 and 2025 are the two event-parity halves of the 2024 MC (each
    renormalised by 1/f and scaled to its era's luminosity), so their shifts
    Delta_y = var_y - nom_y are independent estimates from half the MC each. Per sample, JMS/JMR
    region (incl. the MCBlinded ones) and up/down:
        Delta_2024' = (Delta_2024 + Delta_2025 * L2024 / L2025) / 2
        Delta_2025' = (Delta_2025 + Delta_2024 * L2025 / L2024) / 2
        var_y' = nom_y + Delta_y'; nominals unchanged.
    var_y' is NOT clipped at 0 per era: the full-MC shift moves events that may sit only in the
    other half (e.g. a 2025 ZZ cluster), so nom_y + Delta_y' < 0 in such bins, and clipping it
    would turn the migration into a spurious yield gain. The card only uses the all-era sum with
    era y varied, sum_e nom_e + Delta_y', which contains those events; only that sum is bounded
    at 0 here (var_y' >= nom_y - sum_e nom_e; logged, 0 bins for the 26Sep27_rerun templates).
    Only the bin values are changed (the variances of variation templates are not used).
    """
    r = LUMI["2024"] / LUMI["2025"]
    t24, t25 = templates_dict["2024"], templates_dict["2025"]
    n_hists, n_neg_era, n_bound, bound = 0, 0, 0, 0.0
    for key in t24:
        m = re.fullmatch(r"(.+)_(JMS|JMR)_(up|down)(MCBlinded)?", key)
        if m is None:
            continue
        nom_key = m.group(1) + (m.group(4) or "")
        for sample in samples:
            if sample not in list(t24[key].axes[0]):
                continue
            nom = {y: templates_dict[y][nom_key][sample, :].values() for y in years}
            nom_all = sum(nom.values())
            d24 = t24[key][sample, :].values() - nom["2024"]
            d25 = t25[key][sample, :].values() - nom["2025"]
            for t, y, delta in (
                (t24, "2024", (d24 + d25 * r) / 2),
                (t25, "2025", (d25 + d24 / r) / 2),
            ):
                var = nom[y] + delta
                n_neg_era += int((var < 0).sum())
                low = nom[y] - nom_all  # all-era sum with era y varied >= 0
                n_bound += int((var < low).sum())
                bound += float((low - var)[var < low].sum())
                t[key].values()[t[key].axes[0].index(sample)] = np.maximum(var, low)
            n_hists += 1
    logging.info(
        f"jmsr-2425-fullmc: {n_hists} (region, sample) JMS/JMR variations updated in 2024 and "
        f"2025; {n_neg_era} per-era bins < 0 kept (their all-era sums are what the card uses); "
        f"{n_bound} bins bounded so that the all-era sum is >= 0 (total {bound:.3g} events)"
    )


def get_year_updown(
    templates_dict, sample, region, region_noblinded, blind_str, years_to_shift, skey
):
    """
    Return templates with only the given year's shapes shifted up and down by the ``skey`` systematic.
    Returns as [up templates, down templates]
    """
    updown = []

    for shift in ["up", "down"]:
        sshift = f"{skey}_{shift}"
        # get nominal templates for each year
        templates = {y: templates_dict[y][region][sample, ...] for y in years}

        # replace template for this year with the shifted template
        for year in years_to_shift:
            if skey in jecs or skey in jmsr:
                # JEC/JMCs saved as different "region" in dict
                reg_name = f"{region_noblinded}_{sshift}{blind_str}"
                templates[year] = templates_dict[year][reg_name][sample, ...]
            else:
                # weight uncertainties saved as different "sample" in dict
                templates[year] = templates_dict[year][region][f"{sample}_{sshift}", ...]

        # sum templates with year's template replaced with shifted
        updown.append(sum(list(templates.values())).values())

    return updown


def fill_regions(
    model: rl.Model,
    regions: list[str],
    templates_dict: dict,
    templates_summed: dict,
    mc_samples: dict[str, str],
    nuisance_params: dict[str, Syst],
    nuisance_params_dict: dict[str, rl.NuisanceParameter],
    corr_year_shape_systs: dict[str, Syst],
    uncorr_year_shape_systs: dict[str, Syst],
    shape_systs_dict: dict[str, rl.NuisanceParameter],
    bblite: bool = True,
):
    """Fill samples per region including given rate, shape and mcstats systematics.
    Ties "MCBlinded" and "nonblinded" mc stats parameters together.

    Args:
        model (rl.Model): rhalphalib model
        regions (List[str]): list of regions to fill
        templates_dict (Dict): dictionary of all templates
        templates_summed (Dict): dictionary of templates summed across years
        mc_samples (Dict[str, str]): dict of mc samples and their names in the given templates -> card names
        nuisance_params (Dict[str, Tuple]): dict of nuisance parameter names and tuple of their
          (modifier, samples affected by it, value)
        nuisance_params_dict (Dict[str, rl.NuisanceParameter]): dict of nuisance parameter names
          and NuisanceParameter object
        corr_year_shape_systs (Dict[str, Tuple]): dict of shape systs (correlated across years)
          and tuple of their (name in cards, samples affected by it)
        uncorr_year_shape_systs (Dict[str, Tuple]): dict of shape systs (unccorrelated across years)
          and tuple of their (name in cards, samples affected by it)
        shape_systs_dict (Dict[str, rl.NuisanceParameter]): dict of shape syst names and
          NuisanceParameter object
        pass_only (List[str]): list of systematics which are only applied in the pass region(s)
        bblite (bool): use Barlow-Beeston-lite method or not (single mcstats param across MC samples)

    Returns the bookkeeping of the empty-bin floor (see `floor_empty_bins`).
    """
    floor_stats = {"kept": {}, "negative_weight_bin": {}, "empty_process": {}, "floored": {}}

    for region in regions:
        region_templates = templates_summed[region]

        pass_region = region.startswith("pass")
        region_noblinded = region.split(MCB_LABEL)[0]
        blind_str = MCB_LABEL if region.endswith(MCB_LABEL) else ""

        logging.info(f"starting region: {region}")
        ch = rl.Channel(region.replace("_", ""))  # can't have '_'s in name
        model.addChannel(ch)

        for sample_name, card_name in mc_samples.items():
            # don't add signals in fail regions
            if sample_name in sig_keys and not pass_region:
                logging.info(f"\nSkipping {sample_name} in {region} region\n")
                continue

            logging.info(f"get templates for: {sample_name}")

            sample_template = region_templates[sample_name, :]

            # Up/Down yields of every shape systematic of this sample, collected before the
            # TemplateSample is built (the empty-bin floor below needs them), as
            # (key in shape_systs_dict, key in templates, Syst, values_up, values_down); the
            # effects are set below in this same order (correlated, then uncorrelated systs).
            variations = []

            # correlated shape systematics
            for skey, syst in corr_year_shape_systs.items():
                if sample_name not in syst.samples or (not pass_region and syst.pass_only):
                    continue

                logging.info(f"Getting {skey} shapes")

                if skey in jecs or skey in jmsr:
                    # JEC/JMCs saved as different "region" in dict
                    up_hist = templates_summed[f"{region_noblinded}_{skey}_up{blind_str}"][
                        sample_name, :
                    ]
                    down_hist = templates_summed[f"{region_noblinded}_{skey}_down{blind_str}"][
                        sample_name, :
                    ]

                    values_up = up_hist.values()
                    values_down = down_hist.values()
                else:
                    # weight uncertainties saved as different "sample" in dict
                    values_up = region_templates[f"{sample_name}_{skey}_up", :].values()
                    values_down = region_templates[f"{sample_name}_{skey}_down", :].values()
                    if not (np.isfinite(values_up).all() and np.isfinite(values_down).all()):
                        raise ValueError(
                            f"{sample_name} {skey} templates in {region} are not finite: templates "
                            "made before the PDF fix of 2026-10-28 have NaN PDF variations in empty "
                            "bins; remake them, or use --no-theory-acceptance"
                        )

                if not syst.samples_corr:
                    # separate syst if not correlated across samples
                    sdkey = f"{skey}_{sample_name}"
                elif syst.decorrelate_regions:
                    # separate syst if not correlated across regions
                    sdkey = f"{skey}_{region_noblinded}"
                elif syst.separate_prod_modes:
                    # separate syst if not correlated across production modes
                    if sample_name in sig_keys_ggf:
                        prod_mode = "ggHH"
                    elif sample_name in sig_keys_vbf:
                        prod_mode = "qqHH"
                    else:
                        raise NotImplementedError(
                            f"Splitting Syst by production mode for Sample {sample_name} not yet implemented"
                        )
                    sdkey = f"{skey}_{prod_mode}"
                else:
                    sdkey = skey
                variations.append((sdkey, skey, syst, values_up, values_down))

            # uncorrelated shape systematics
            for skey, syst in uncorr_year_shape_systs.items():
                if sample_name not in syst.samples or (not pass_region and syst.pass_only):
                    continue

                logging.info(f"Getting {skey} shapes")

                for uncorr_label, years_to_shift in syst.uncorr_years.items():

                    # Syst.uncorr_years defaults to {y: [y] for y in hh_vars.years}, which now
                    # carries a 2025 placeholder (no data/templates).  Keep only years actually
                    # in this datacard so a 2022-2024 card doesn't KeyError on 2025 (or drop to a
                    # null nuisance).  Explicit-uncorr_years systs are unaffected (subset of years).
                    years_shift = [y for y in years_to_shift if y in years]
                    if not years_shift:
                        continue

                    values_up, values_down = get_year_updown(
                        templates_dict,
                        sample_name,
                        region,
                        region_noblinded,
                        blind_str,
                        years_shift,
                        skey,
                    )
                    variations.append(
                        (f"{skey}_{uncorr_label}", skey, syst, values_up, values_down)
                    )

            # one-sided systematics (--jmr-symmetrize): the Down templates are replaced by the Up
            # variation mirrored about the all-era nominal
            if symmetrized_shape_systs:
                nominal_all = np.maximum(sample_template.values(), 0.0)
                variations = [
                    (
                        sdkey,
                        skey,
                        syst,
                        values_up,
                        (
                            mirror_up(nominal_all, values_up)
                            if skey in symmetrized_shape_systs
                            else values_down
                        ),
                    )
                    for sdkey, skey, syst, values_up, values_down in variations
                ]

            # nominal values, errors
            values_nominal = np.maximum(sample_template.values(), 0.0)

            # Empty-bin floor (--shape-empty-bin-floor, fix of 2026-09-29): floor the nominal in
            # the bins where it is 0 but a shape variation is > 0, so that the TemplateSample and
            # the effects both use the floored nominal and the Up/Down templates carry the shift
            # into those bins (instead of effect 1 there, which dropped it).
            floor_bins = None
            if args.shape_empty_bin_floor > 0:
                floor_bins = floor_empty_bins(
                    values_nominal,
                    sample_template.variances(),
                    variations,
                    shape_systs_dict,
                    ch.name,
                    card_name,
                    floor_stats,
                )
                if floor_bins.any():
                    sample_template = sample_template.copy()
                    sample_template.values()[floor_bins] = args.shape_empty_bin_floor
                    values_nominal = np.maximum(sample_template.values(), 0.0)

            stype = rl.Sample.SIGNAL if sample_name in sig_keys else rl.Sample.BACKGROUND
            sample = rl.TemplateSample(ch.name + "_" + card_name, stype, sample_template)

            # ttbar rate_param
            if sample_name in rate_params and region_noblinded in rate_params[sample_name]:
                rate_param = rate_params[sample_name][region_noblinded]
                sample.setParamEffect(rate_param, 1 * rate_param)

            # # rate params per signal to freeze them for individual limits
            # if stype == rl.Sample.SIGNAL and len(sig_keys) > 1:
            #     srate = rate_params[sample_name]
            #     sample.setParamEffect(srate, 1 * srate)

            mask = values_nominal > 0
            errors_nominal = np.ones_like(values_nominal)
            errors_nominal[mask] = (
                1.0 + np.sqrt(sample_template.variances()[mask]) / values_nominal[mask]
            )

            logging.debug(f"nominal   : {values_nominal}")
            logging.debug(f"error     : {errors_nominal}")

            if not bblite and args.mcstats:
                # set mc stat uncs
                logging.info(f"setting autoMCStats for {sample_name} in {region}")

                # tie MC stats parameters together in blinded and "unblinded" region
                stats_sample_name = f"{CMS_PARAMS_LABEL}_{region}_{card_name}"
                sample.autoMCStats(
                    sample_name=stats_sample_name,
                    # this function uses a different threshold convention from combine
                    threshold=np.sqrt(1 / args.mcstats_threshold),
                    epsilon=args.epsilon,
                )

            # rate systematics
            for skey, syst in nuisance_params.items():
                if sample_name not in syst.samples or (not pass_region and syst.pass_only):
                    continue

                logging.info(f"Getting {skey} rate")

                param = nuisance_params_dict[skey]

                val, val_down = syst.value, syst.value_down
                if syst.diff_regions:
                    val = val[region]
                    val_down = val_down[region] if val_down is not None else val_down
                if syst.diff_samples:
                    val = val[sample_name]
                    val_down = val_down[sample_name] if val_down is not None else val_down

                sample.setParamEffect(param, val, effect_down=val_down)

            # shape systematics (correlated, then uncorrelated across years)
            for sdkey, skey, syst, values_up, values_down in variations:
                logger = logging.getLogger(f"validate_shapes_{region}_{sample_name}_{skey}")

                effect_up, effect_down = get_effect_updown(
                    values_nominal,
                    values_up,
                    values_down,
                    mask,
                    logger,
                    args.epsilon,
                    syst.convert_shape_to_lnN,
                    floor_bins=floor_bins,
                )
                sample.setParamEffect(shape_systs_dict[sdkey], effect_up, effect_down)

            ch.addSample(sample)

        if bblite and args.mcstats:
            # tie MC stats parameters together in blinded and "unblinded" region
            channel_name = region_noblinded
            ch.autoMCStats(
                channel_name=f"{CMS_PARAMS_LABEL}_{channel_name}",
                threshold=args.mcstats_threshold,
                epsilon=args.epsilon,
            )

        # data observed
        if args.mc_closure:
            all_bg = sum([region_templates[bg_key, :] for bg_key in bg_keys + [qcd_key]])
            ch.setObservation(all_bg)
        else:
            ch.setObservation(region_templates[data_key, :])

    return floor_stats


def mirror_up(values_nominal: np.ndarray, values_up: np.ndarray) -> np.ndarray:
    """Down yields of a one-sided shape systematic: the Up yields mirrored about the nominal,
    2 x Nominal - Up per bin, floored at 0 (combine needs a Down template for every shape
    nuisance). Where the nominal is 0 the Down yield is 0, as for any shift into an empty bin."""
    return np.maximum(2.0 * values_nominal - values_up, 0.0)


def floor_empty_bins(
    values_nominal: np.ndarray,
    variances_nominal: np.ndarray,
    variations: list,
    shape_systs_dict: dict[str, rl.NuisanceParameter],
    channel: str,
    process: str,
    floor_stats: dict,
) -> np.ndarray:
    """Bins of one (channel, process) whose nominal gets the --shape-empty-bin-floor.

    `get_effect_updown` sets a shape effect to 1 wherever the (all-era summed) nominal is 0, so a
    shape variation INTO such a bin was dropped and a migration became a pure loss (e.g. the 2025
    ZZ JMS/JMR migrations in Bin 1).
    Returns the bins where the nominal is 0 and a shape (not lnN-converted: those only use sums,
    which already contain such shifts) variation is > 0. Books, per nuisance, the
    (channel, process, bin) cells whose shift is now kept. Not floored (only counted):
    - bins with MC entries (sumw2 > 0) whose nominal is 0 because negative-weight content was
      clipped: a floor would switch on rhalphalib's per-process MC-stat nuisance for the bin (a
      change of the MC-stat model, not of the shape systematic), and the "shift" into such a bin
      is a weight variation of negative-weight events rather than a migration;
    - processes empty in the whole channel: their card rate is 0.000, which combine drops anyway,
      and every lnN ratio to a floor-only nominal would be huge.
    """
    empty = values_nominal <= 0
    negw = empty & (variances_nominal > 0)  # nominal 0 only after clipping negative weights
    floor_bins = np.zeros(len(values_nominal), dtype=bool)
    kept, kept_negw = {}, {}
    for sdkey, _skey, syst, values_up, values_down in variations:
        if syst.convert_shape_to_lnN:
            continue
        shifted = (values_up > 0) | (values_down > 0)
        name = shape_systs_dict[sdkey].name
        if (empty & ~negw & shifted).any():
            kept[name] = int((empty & ~negw & shifted).sum())
            floor_bins |= empty & ~negw & shifted
        if (negw & shifted).any():
            kept_negw[name] = int((negw & shifted).sum())

    for name, n in kept_negw.items():
        floor_stats["negative_weight_bin"][name] = (
            floor_stats["negative_weight_bin"].get(name, 0) + n
        )
    if not kept:
        return floor_bins

    book = "kept" if values_nominal.sum() > 0 else "empty_process"
    for name, n in kept.items():
        floor_stats[book][name] = floor_stats[book].get(name, 0) + n
    if book == "empty_process":
        return np.zeros(len(values_nominal), dtype=bool)

    floor_stats["floored"][f"{channel}/{process}"] = {
        "bins": np.flatnonzero(floor_bins).tolist(),
        "added_yield": float(floor_bins.sum() * args.shape_empty_bin_floor),
        "relative": float(floor_bins.sum() * args.shape_empty_bin_floor / values_nominal.sum()),
    }
    return floor_bins


def log_floor_stats(floor_stats: dict, out_dir: Path):
    """Log the empty-bin-floor bookkeeping and save it as shape_empty_bin_floor.json."""
    floored = floor_stats["floored"]
    n_bins = sum(len(v["bins"]) for v in floored.values())
    added = sum(v["added_yield"] for v in floored.values())
    max_rel = max((v["relative"] for v in floored.values()), default=0.0)
    logging.info(
        f"shape-empty-bin-floor: {n_bins} bins floored in {len(floored)} (channel, process); "
        f"total added nominal yield {added:.3g} events, max relative {max_rel:.3g}"
    )
    for name, n in sorted(floor_stats["kept"].items()):
        logging.info(f"shape-empty-bin-floor: {name}: {n} (channel, process, bin) cells kept")
    for book, why in (
        ("negative_weight_bin", "in bins emptied by clipping negative weights"),
        ("empty_process", "in processes empty in the whole channel"),
    ):
        for name, n in sorted(floor_stats[book].items()):
            logging.info(f"shape-empty-bin-floor: {name}: {n} cells {why} (not floored, dropped)")
    with (out_dir / "shape_empty_bin_floor.json").open("w") as f:
        json.dump({"floor": args.shape_empty_bin_floor, **floor_stats}, f, indent=1)


def alphabet_fit(
    model: rl.Model,
    shape_vars: list[ShapeVar],
    templates_summed: dict,
    scale: float | None = None,
    min_qcd_val: float | None = None,
    unblinded: bool = False,
):
    shape_var = shape_vars[0]
    m_obs = rl.Observable(shape_var.name, shape_var.bins)

    ##########################
    # Setup fail region first
    ##########################

    # Independent nuisances to float QCD in each fail bin
    qcd_params = np.array(
        [
            rl.IndependentParameter(f"{CMS_PARAMS_LABEL}_tf_dataResidual_Bin{i}", 0)
            for i in range(m_obs.nbins)
        ]
    )

    fail_qcd_samples = {}

    blind_strs = [""] if unblinded else ["", MCB_LABEL]
    for blind_str in blind_strs:
        failChName = f"fail{blind_str}".replace("_", "")
        logging.info(f"Setting up fail region {failChName}")
        failCh = model[failChName]

        # sideband fail
        # was integer, and numpy complained about subtracting float from it
        initial_qcd = failCh.getObservation().astype(float)
        for sample in failCh:
            # don't subtract signals (#TODO: do we want to subtract SM signal?)
            if sample.sampletype == rl.Sample.SIGNAL:
                continue
            logging.debug(
                f"subtracting {sample._name}={sample.getExpectation(nominal=True)} from qcd"
            )
            initial_qcd -= sample.getExpectation(nominal=True)

        if np.any(initial_qcd < 0.0):
            raise ValueError("initial_qcd negative for some bins..", initial_qcd)

        # idea here is that the error should be 1/sqrt(N), so parametrizing it as (1 + 1/sqrt(N))^qcdparams
        # will result in qcdparams errors ~±1
        # but because qcd is poorly modelled we're scaling sigma scale

        sigmascale = 10  # to scale the deviation from initial
        if scale is not None:
            sigmascale *= scale

        scaled_params = (
            initial_qcd * (1 + sigmascale / np.maximum(1.0, np.sqrt(initial_qcd))) ** qcd_params
        )

        # add samples
        fail_qcd = rl.ParametericSample(
            f"{failChName}_{CMS_PARAMS_LABEL}_qcd_datadriven",
            rl.Sample.BACKGROUND,
            m_obs,
            scaled_params,
        )
        failCh.addSample(fail_qcd)

        fail_qcd_samples[blind_str] = fail_qcd

    ##########################
    # Now do signal regions
    ##########################

    for sr in signal_regions:
        # QCD overall pass / fail efficiency
        qcd_eff = (
            templates_summed[sr][data_key, :].sum().value
            - np.sum([templates_summed[sr][bg_key, :].sum().value for bg_key in bg_keys])
        ) / (
            templates_summed["fail"][data_key, :].sum().value
            - np.sum([templates_summed["fail"][bg_key, :].sum().value for bg_key in bg_keys])
        )
        # qcd_eff = (
        #     templates_summed[sr][qcd_key, :].sum().value
        #     / templates_summed["fail"][qcd_key, :].sum().value
        # )
        logging.info(f"qcd eff {qcd_eff:.5f}")

        # Guard: TF = qcd_eff * par0^2 (square_params, |par0| <= 20), so a non-positive seed pins the
        # pass QCD to min_qcd_val in every bin (zero gradient, QCD silently ~0) and a tiny one caps it
        # near the floor. Blinded, the numerator above is data(sidebands) - MC(full range), biased low.
        # If it is below one event, redo it on the same m(H2) range for data and MC (MCBlinded
        # templates); if still below one event, seed with the data stat. unc. (the fit rescales it).
        n_qcd_pass = qcd_eff * (
            templates_summed["fail"][data_key, :].sum().value
            - np.sum([templates_summed["fail"][bg_key, :].sum().value for bg_key in bg_keys])
        )
        if n_qcd_pass < 1.0:
            bstr = "" if unblinded else MCB_LABEL
            pass_t, fail_t = templates_summed[f"{sr}{bstr}"], templates_summed[f"fail{bstr}"]
            n_data_pass = pass_t[data_key, :].sum().value
            qcd_pass = n_data_pass - np.sum([pass_t[bg_key, :].sum().value for bg_key in bg_keys])
            qcd_fail = fail_t[data_key, :].sum().value - np.sum(
                [fail_t[bg_key, :].sum().value for bg_key in bg_keys]
            )
            if qcd_pass < 1.0:
                qcd_pass = np.sqrt(max(n_data_pass, 1.0))
            logging.warning(
                f"{sr}: data - bkg = {n_qcd_pass:.3f} < 1 event would pin the pass QCD at "
                f"min_qcd_val; seeding qcd eff with {qcd_pass / qcd_fail:.4e} instead of {qcd_eff:.4e}"
            )
            qcd_eff = qcd_pass / qcd_fail

        # transfer factor
        tf_dataResidual = rl.BasisPoly(
            f"{CMS_PARAMS_LABEL}_tf_dataResidual_{sr}",
            (shape_var.orders[sr],),
            [shape_var.name],
            basis="Bernstein",
            limits=(-20, 20),
            square_params=True,
        )
        tf_dataResidual_params = tf_dataResidual(shape_var.scaled)
        tf_params_pass = qcd_eff * tf_dataResidual_params  # scale params initially by qcd eff

        for blind_str in blind_strs:
            passChName = f"{sr}{blind_str}".replace("_", "")
            passCh = model[passChName]

            pass_qcd = rl.TransferFactorSample(
                f"{passChName}_{CMS_PARAMS_LABEL}_qcd_datadriven",
                rl.Sample.BACKGROUND,
                tf_params_pass,
                fail_qcd_samples[blind_str],
                min_val=min_qcd_val,
            )
            passCh.addSample(pass_qcd)


def createDatacardAlphabet(args, templates_dict, templates_summed, shape_vars):
    # (pass, fail) x (unblinded, blinded)
    blind_strs = [""] if args.unblinded else ["", MCB_LABEL]

    regions: list[str] = [
        f"{pf}{blind_str}" for pf in [*signal_regions, "fail"] for blind_str in blind_strs
    ]

    # build actual fit model now
    model = rl.Model("HHModel")

    # Fill templates per sample, incl. systematics
    fill_args = [
        model,
        regions,
        templates_dict,
        templates_summed,
        mc_samples,
        nuisance_params,
        nuisance_params_dict,
        corr_year_shape_systs,
        uncorr_year_shape_systs,
        shape_systs_dict,
        args.bblite,
    ]

    fit_args = [
        model,
        shape_vars,
        templates_summed,
        args.scale_templates,
        args.min_qcd_val,
        args.unblinded,
    ]

    floor_stats = fill_regions(*fill_args)
    alphabet_fit(*fit_args)

    ##############################################
    # Save model
    ##############################################

    logging.info("rendering combine model")

    out_dir = (
        Path(args.cards_dir) / args.model_name if args.model_name is not None else args.cards_dir
    )
    model.renderCombine(out_dir)

    with Path(f"{out_dir}/model.pkl").open("wb") as fout:
        pickle.dump(model, fout, 2)  # use python 2 compatible protocol

    if args.shape_empty_bin_floor > 0:
        log_floor_stats(floor_stats, Path(out_dir))


def main(args):
    # templates per region per year, templates per region summed across years
    templates_dict, templates_summed = get_templates(
        args.templates_dir, years, args.sig_separate, args.scale_templates, jmsr_fullmc_on
    )

    # # TODO: check if / how to include signal trig eff uncs. (rn only using bg uncs.)
    # process_systematics(args.templates_dir, args.sig_separate)

    # random template from which to extract shape vars
    sample_templates: Hist = templates_summed[next(iter(templates_summed.keys()))]

    # [mH(bb)]
    shape_vars = [
        ShapeVar(
            name=axis.name,
            bins=axis.edges,
            orders={sr: args.nTF[i] for i, sr in enumerate(signal_regions)},
        )
        for _, axis in enumerate(sample_templates.axes[1:])
    ]

    Path(args.cards_dir).mkdir(parents=True, exist_ok=True)
    createDatacardAlphabet(args, templates_dict, templates_summed, shape_vars)


main(args)
