from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import logging.config
import pprint
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Callable, NamedTuple

import awkward as ak
import hist
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import mplhep as hep
import numpy as np
import pandas as pd
import uproot
import xgboost as xgb

from HH4b import data_lumi, hh_vars, plotting, postprocessing, run_utils
from HH4b.eventlist_manifest import write_eventlist_manifest
from HH4b.hh_vars import (
    bg_keys,
    mreg_strings,
    samples_run3,
    ttbarsfs_decorr_ggfbdt_bins,
    ttbarsfs_decorr_txbb_bins,
    ttbarsfs_decorr_vbfbdt_bins,
    txbb_strings,
    txbbsfs_decorr_pt_bins,
    txbbsfs_decorr_txbb_wps,
)
from HH4b.log_utils import log_config
from HH4b.postprocessing import (
    Region,
    combine_run3_samples,
    corrections,
    fom_cache,
    get_weight_shifts,
    load_run3_samples,
)
from HH4b.postprocessing.bdt_inference import _add_year_features, model_feature_names
from HH4b.utils import (
    GOLDEN_JSON_DIR,
    W_XSEC_CORRECTION_ERAS,
    PtqqStitch,
    ShapeVar,
    ZZ4bReplace,
    check_get_jec_var,
    discretize_var,
    get_var_mapping,
    ptqq_open_threshold,
    singleVarHist,
)

log_config["root"]["level"] = "INFO"
logging.config.dictConfig(log_config)
logger = logging.getLogger(__name__)

# get top-level HH4b directory
HH4B_DIR = Path(__file__).resolve().parents[3]

# slim FOM cache key suffix of the years whose MC carries the 2022-2023 W cross-section correction
# (xsecs.py "/ 2", utils._apply_w_xsec_correction; fom_cache_tag); caches without it are never read
FOM_CACHE_XSEC_SUFFIX = "__wxshalf"
# ... and of the years whose ttH(bb) and VBF H(bb) load one production, not two
# (hh_vars.tthtobb_era_selectors, hh_vars.novhhtobb_era_selectors)
FOM_CACHE_TTH_SUFFIX = "__hbb1prod"
# ... and of the years whose MC skims hold the decay-specific diboson samples (ZZto2L2Q, ZZto4L,
# WWto4Q, WWtoLNu2Q, WZto3LNu, WZto4Q) next to the inclusive ZZ/WW/WZ: the exact selectors
# (hh_vars "ZZ?", "WW?", "WZ?") load only the inclusive samples, where the prefix selectors summed both
FOM_CACHE_DIBOSON_SUFFIX = "__dibosonexact"
DIBOSON_EXACT_ERAS = ("2022", "2022EE", "2023", "2023BPix")
# ... and of every year: its data in the golden JSON, and LUMI (a hash of both; fom_cache_tag)
FOM_CACHE_LUMI_PREFIX = "__lumi"
# ... and of every year: its ttbar frame stores the ttbar BDT-shape SF of its weights
# (TTBAR_BDTSF_COL), which the --fom-cache path re-evaluates with the scanned model
FOM_CACHE_TTSF_SUFFIX = "__ttbdtsf"
TTBAR_BDTSF_COL = "ttbar_bdtsf_nom"
# ... and of every year: its MC weights carry the trigger SF with the jets outside the efficiency
# maps at the edge bins (corrections.trigger_SF), not at SF = 1
FOM_CACHE_TRIG_SUFFIX = "__trigedge"

plt.style.use(hep.style.CMS)
hep.style.use("CMS")

formatter = mticker.ScalarFormatter(useMathText=True)
formatter.set_powerlimits((-3, 3))

mpl.rcParams["font.size"] = 30
mpl.rcParams["lines.linewidth"] = 2
mpl.rcParams["grid.color"] = "#CCCCCC"
mpl.rcParams["grid.linewidth"] = 0.5
mpl.rcParams["figure.dpi"] = 400
mpl.rcParams["figure.edgecolor"] = "none"

selection_regions = {
    "pass_vbf": Region(
        cuts={
            "Category": [0, 1],
        },
        label="VBF",
    ),
    "pass_bin1": Region(
        cuts={
            "Category": [1, 2],
        },
        label="Bin1",
    ),
    "pass_bin2": Region(
        cuts={
            "Category": [2, 3],
        },
        label="Bin2",
    ),
    "pass_bin3": Region(
        cuts={
            "Category": [3, 4],
        },
        label="Bin3",
    ),
    "fail": Region(
        cuts={
            "Category": [4, 5],
        },
        label="Fail",
    ),
}


label_by_mass = {
    "H2Msd": r"$m^{2}_\mathrm{SD}$ (GeV)",
    "H2PNetMass": r"$m^{2}_\mathrm{reg}$ (GeV)",
}


def get_jets_for_txbb_sf(key: str):
    # TODO: correct application of bb-tagging SF based on gen-matching to H(bb) or Z(bb)
    # for now, assuming mostly V=Z(bb) passes selection
    # apply to both jets in HH, VH, VV processes
    # apply to only first jet in single-H or single-V processes
    if key in hh_vars.sig_keys or key in ["vhtobb", "zz"]:
        return [1, 2]
    elif key in ["novhhtobb", "tthtobb", "vjets", "nozzdiboson"]:
        return [1]
    else:
        return []


def get_bdt_training_keys(bdt_model: str):
    inferences_dir = Path(
        f"{HH4B_DIR}/src/HH4b/boosted/bdt_trainings_run3/{bdt_model}/inferences/2022EE"
    )

    training_keys = []
    for child in inferences_dir.iterdir():
        if child.suffix == ".npy":
            training_keys.append(child.stem.split("evt_")[-1])

    logger.info(f"Found BDT Training keys {training_keys}")
    return training_keys


def add_bdt_scores(
    events: pd.DataFrame,
    preds: np.ArrayLike,
    jshift: str = "",
    weight_ttbar: float = 1,
    bdt_disc: bool = True,
):
    jlabel = "" if jshift == "" else "_" + jshift

    if preds.shape[1] == 2:  # binary BDT only
        events[f"bdt_score{jlabel}"] = preds[:, 1]
    elif preds.shape[1] == 3:  # multi-class BDT with ggF HH, QCD, ttbar classes
        events[f"bdt_score{jlabel}"] = preds[:, 0]  # ggF HH
    elif preds.shape[1] == 4:  # multi-class BDT with ggF HH, VBF HH, QCD, ttbar classes
        bg_tot = np.sum(preds[:, 2:], axis=1)
        events[f"bdt_score{jlabel}"] = (
            preds[:, 0] / (preds[:, 0] + bg_tot) if bdt_disc else preds[:, 0]
        )
        events[f"bdt_score_vbf{jlabel}"] = (
            preds[:, 1] / (preds[:, 1] + preds[:, 2] + weight_ttbar * preds[:, 3])
            if bdt_disc
            else preds[:, 1]
        )
    elif (
        preds.shape[1] == 5
    ):  # multi-class BDT with ggF HH, VBF HH(K2V=0), VBF HH(K2V=1), QCD, ttbar classes
        bg_tot = np.sum(preds[:, 3:], axis=1)
        events[f"bdt_score{jlabel}"] = (
            preds[:, 0] / (preds[:, 0] + bg_tot) if bdt_disc else preds[:, 0]
        )
        events[f"bdt_score_vbf{jlabel}"] = (
            (preds[:, 1] + preds[:, 2])
            / (preds[:, 1] + preds[:, 2] + preds[:, 3] + weight_ttbar * preds[:, 4])
            if bdt_disc
            else preds[:, 1] + preds[:, 2]
        )


def _build_and_score_bdt_events(
    events: pd.DataFrame,
    make_bdt_dataframe,
    key_map: Callable,
    rerun_inference: bool,
    bdt_model,
    chunk_size: int,
    weight_ttbar: float,
    bdt_disc: bool,
    jshift: str,
    year: str = None,
    bdt_model_name: str = None,
) -> pd.DataFrame:
    """Build BDT inputs in row chunks to reduce peak memory before inference.

    Year-aware models need the year_* one-hots added per chunk (via _add_year_features)
    before predict_proba; pass ``year`` + ``bdt_model_name`` for those (no-op otherwise).
    """
    n_events = len(events)
    if chunk_size <= 0 or n_events <= chunk_size:
        chunks = [(0, n_events)]
    else:
        chunks = [
            (start, min(start + chunk_size, n_events)) for start in range(0, n_events, chunk_size)
        ]

    built_chunks: list[pd.DataFrame] = []
    jlabel = f"_{jshift}" if jshift != "" else ""

    total_chunks = len(chunks)
    for i, (start, end) in enumerate(chunks, start=1):
        progress_msg = f"BDT chunk {i}/{total_chunks} for jshift {jshift or 'nominal'}"
        if sys.stderr.isatty():
            print(
                f"\r{progress_msg}",
                end="" if i < total_chunks else "\n",
                file=sys.stderr,
                flush=True,
            )
        elif _should_log_chunk_progress(i, total_chunks):
            logger.info(progress_msg)
        events_chunk = events.iloc[start:end]
        bdt_chunk = make_bdt_dataframe.bdt_dataframe(events_chunk, key_map)
        # same index as ``events``: the caller aligns masks built from ``events`` with .loc, and
        # the 2024/2025 split halves are not indexed 0..n-1
        bdt_chunk.index = events_chunk.index
        if rerun_inference:
            # year-aware models: add year_* one-hots before inference (no-op otherwise)
            _feat_order = _add_year_features(bdt_chunk, model_feature_names(bdt_model_name), year)
            # bdt_dataframe applies key_map to its OUTPUT column names too, so a shifted frame
            # names JEC/JMSR-affected features with the jshift suffix (e.g. HHPt_JES_up). Select
            # those shifted names -> the model sees the shifted kinematics; XGBoost applies by
            # column position, so only the order must match. For jshift="" key_map is identity.
            _X = (
                bdt_chunk[[key_map(f) for f in _feat_order]]
                if _feat_order is not None
                else bdt_chunk
            )
            preds = bdt_model.predict_proba(_X)
            add_bdt_scores(
                bdt_chunk,
                preds,
                jshift,
                weight_ttbar=weight_ttbar,
                bdt_disc=bdt_disc,
            )
        else:
            bdt_chunk[f"bdt_score{jlabel}"] = events_chunk[f"bdt_score{jlabel}"]
            bdt_chunk[f"bdt_score_vbf{jlabel}"] = events_chunk[f"bdt_score_vbf{jlabel}"]
        built_chunks.append(bdt_chunk)

    if len(built_chunks) == 1:
        return built_chunks[0]
    return pd.concat(built_chunks)


def _should_log_chunk_progress(chunk_num: int, total_chunks: int) -> bool:
    """Limit progress logs for redirected output files."""
    if total_chunks <= 10:
        return True
    interval = max(1, total_chunks // 10)
    return chunk_num == 1 or chunk_num == total_chunks or chunk_num % interval == 0


def bdt_roc(events_combined: dict[str, pd.DataFrame], plot_dir: str, txbb_version: str, jshift=""):
    sig_keys = [
        "hh4b",
        "hh4b-kl0",
        "hh4b-kl2p45",
        "hh4b-kl5",
        "vbfhh4b",
        "vbfhh4b-k2v0",
    ]
    scores_keys = {
        "hh4b": "bdt_score",
        "hh4b-kl0": "bdt_score",
        "hh4b-kl2p45": "bdt_score",
        "hh4b-kl5": "bdt_score",
        "vbfhh4b": "bdt_score_vbf",
        "vbfhh4b-k2v0": "bdt_score_vbf",
    }
    bkg_keys = ["qcd", "ttbar"]

    def get_legtitle(txbb_str):
        title = r"FatJet p$_T^{(0,1)}$ > 250 GeV" + "\n"
        if "part" in txbb_str.lower():
            title += "$T_{Xbb}^{0}$ > 0.3"
        else:
            title += "$T_{Xbb}^{0}$ > 0.8"

        if "legacy" in txbb_str.lower():
            title += "\n" + "PNet Legacy"
        elif "part" in txbb_str.lower():
            title += "\n" + "GloParTv2"
        else:
            title += "\n" + "PNet 103X"

        title += "\n" + r"m$_{reg}$ > 50 GeV"
        title += "\n" + r"m$_{SD}^{0}$ > 40 GeV"

        return title

    legtitle = get_legtitle(txbb_version)

    if "bdt_score_vbf" not in events_combined["ttbar"]:
        sig_keys.remove("vbfhh4b-k2v0")

    for sig_key in sig_keys:
        rocs = postprocessing.make_rocs(
            events_combined,
            scores_keys[sig_key],
            "weight",
            sig_key,
            bkg_keys,
            jshift,
        )
        bkg_colors = {**plotting.color_by_sample, "merged": "orange"}
        fig, ax = plt.subplots(1, 1, figsize=(18, 12))
        for bg_key in [*bkg_keys, "merged"]:
            ax.plot(
                rocs[bg_key]["tpr"],
                rocs[bg_key]["fpr"],
                linewidth=2,
                color=bkg_colors[bg_key],
                label=rocs[bg_key]["label"],
            )

        ax.set_xlim([0.0, 0.6])
        ax.set_ylim([1e-5, 1e-1])
        ax.set_yscale("log")

        ax.set_title(f"{plotting.label_by_sample[sig_key]} BDT ROC Curve")
        ax.set_xlabel("Signal efficiency")
        ax.set_ylabel("Background efficiency")

        ax.xaxis.grid(True, which="major")
        ax.yaxis.grid(True, which="major")
        ax.legend(
            title=legtitle,
            bbox_to_anchor=(1.03, 1),
            loc="upper left",
        )
        fig.tight_layout()
        _jshift = f"_{jshift}" if jshift != "" else ""
        fig.savefig(plot_dir / f"{sig_key}_roc{_jshift}.png")
        fig.savefig(plot_dir / f"{sig_key}_roc{_jshift}.pdf", bbox_inches="tight")
        plt.close()

    bdt_axis = hist.axis.Regular(40, 0, 1, name="bdt", label=r"BDT")
    cat_axis = hist.axis.StrCategory([], name="cat", label="cat", growth=True)
    h_bdt = hist.Hist(bdt_axis, cat_axis)
    for sig_key in sig_keys:
        h_bdt.fill(
            events_combined[sig_key][scores_keys[sig_key]],
            sig_key,
            weight=events_combined[sig_key]["weight"],
        )

    def find_nearest(array, value):
        array = np.asarray(array)
        idx = (np.abs(array - value)).argmin()
        return idx

    th_colours = ["#9381FF", "#1f78b4", "#a6cee3", "cyan", "blue"]

    for vbf_in_sig_key in [True, False]:
        fig, ax = plt.subplots(1, 1, figsize=(18, 12))
        # add lines at BDT cuts
        plot_thresholds = [0.88, 0.98] if vbf_in_sig_key else [0.98]

        isig = 0
        for sig_key in sig_keys:
            if ("vbf" in sig_key) == vbf_in_sig_key:
                continue
            rocs = postprocessing.make_rocs(
                events_combined, scores_keys[sig_key], "weight", sig_key, bkg_keys
            )
            pths = {th: [[], []] for th in plot_thresholds}
            for th in plot_thresholds:
                idx = find_nearest(rocs["merged"]["thresholds"], th)
                pths[th][0].append(rocs["merged"]["tpr"][idx])
                pths[th][1].append(rocs["merged"]["fpr"][idx])
            for k, th in enumerate(plot_thresholds):
                if isig == 0:
                    ax.scatter(
                        *pths[th],
                        marker="o",
                        s=40,
                        label=rf"BDT > {th}",
                        color=th_colours[k],
                        zorder=100,
                    )
                else:
                    ax.scatter(
                        *pths[th],
                        marker="o",
                        s=40,
                        color=th_colours[k],
                        zorder=100,
                    )

            ax.plot(
                rocs["merged"]["tpr"],
                rocs["merged"]["fpr"],
                linewidth=2,
                color=plotting.color_by_sample[sig_key],
                label=plotting.label_by_sample[sig_key],
            )
            isig = isig + 1
        ax.set_xlim([0.0, 0.6])
        ax.set_ylim([1e-5, 1e-1])
        ax.set_yscale("log")
        if vbf_in_sig_key:
            ax.set_title("ggF BDT ROC Curve")
        else:
            ax.set_title("VBF BDT ROC Curve")
        ax.set_xlabel("Signal efficiency")
        ax.set_ylabel("Background efficiency")
        ax.xaxis.grid(True, which="major")
        ax.yaxis.grid(True, which="major")

        ax.legend(
            title=legtitle,
            bbox_to_anchor=(1.03, 1),
            loc="upper left",
        )
        fig.tight_layout()
        if vbf_in_sig_key:
            fig.savefig(plot_dir / f"GGF_hh4b_allroc{_jshift}.png", bbox_inches="tight")
            fig.savefig(plot_dir / f"GGF_hh4b_allroc{_jshift}.pdf", bbox_inches="tight")
        else:
            fig.savefig(plot_dir / f"VBF_hh4b_allroc{_jshift}.png", bbox_inches="tight")
            fig.savefig(plot_dir / f"VBF_hh4b_allroc{_jshift}.pdf", bbox_inches="tight")
        plt.close()

        # plot scores too
        fig, ax = plt.subplots(1, 1, figsize=(18, 12))
        for sig_key in sig_keys:
            if ("vbf" in sig_key) == vbf_in_sig_key:
                continue
            hep.histplot(
                h_bdt[{"cat": sig_key}],
                ax=ax,
                label=plotting.label_by_sample[sig_key],
                color=plotting.color_by_sample[sig_key],
                histtype="step",
                linewidth=1.5,
                density=True,
                flow="none",
            )
        ax.legend()
        fig.tight_layout()
        if vbf_in_sig_key:
            fig.savefig(plot_dir / f"GGF_hh4b_allbdt{_jshift}.png", bbox_inches="tight")
            fig.savefig(plot_dir / f"GGF_hh4b_allbdt{_jshift}.pdf", bbox_inches="tight")
        else:
            fig.savefig(plot_dir / f"VBF_hh4b_allbdt{_jshift}.png", bbox_inches="tight")
            fig.savefig(plot_dir / f"VBF_hh4b_allbdt{_jshift}.pdf", bbox_inches="tight")
        plt.close()


def calculate_trigger_weights(
    events_dict: pd.DataFrame,
    key: str,
    year: str,
    txbb: str,
    trigger_region: str,
    n_events: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # calculates triggerWeight
    trigger_weight = np.ones(n_events)
    trigger_weight_up = np.ones(n_events)
    trigger_weight_dn = np.ones(n_events)
    if key != "data":
        # per-event SF and its statistical uncertainty (both jets, data and MC efficiencies)
        trigger_weight, trigger_unc, _, _ = corrections.trigger_SF(
            year, events_dict, txbb_strings[txbb], trigger_region
        )
        trigger_weight_up = trigger_weight + trigger_unc
        trigger_weight_dn = np.maximum(trigger_weight - trigger_unc, 0)

    return trigger_weight, trigger_weight_up, trigger_weight_dn


def calculate_txbb_weights(
    bdt_events: pd.DataFrame,
    key: str,
    txbb_sf: dict,
    TXbb_wps,  # TODO: fill in datatype (dict?)
    TXbb_pt_corr_bins,  # TODO: fill in datatype (dict?)
    n_events: int,
):
    txbb_sf_weight = np.ones(n_events)
    all_txbb_bins = ak.Array([TXbb_wps[wp] for wp in TXbb_wps])
    all_pt_bins = ak.Array([TXbb_pt_corr_bins[wp] for wp in TXbb_pt_corr_bins])
    txbb_range = [ak.min(all_txbb_bins), ak.max(all_txbb_bins)]
    pt_range = [ak.min(all_pt_bins), ak.max(all_pt_bins)]
    for ijet in get_jets_for_txbb_sf(key):
        txbb_sf_weight *= corrections.restrict_SF(
            txbb_sf["nominal"],
            bdt_events[f"H{ijet}TXbb"].to_numpy(),
            bdt_events[f"H{ijet}Pt"].to_numpy(),
            txbb_range,
            pt_range,
        )
    return txbb_sf_weight


# TEMPORARY(mc-sharing) -- delete once 2025 has MC of its own.
class MCSplitConfig(NamedTuple):
    """How one year's MC is drawn from a (possibly shared) source sample."""

    source_year: str  # year whose MC is read from disk
    split_half: int | None  # parity half to keep; None keeps every event
    weight_scale: float  # factor applied to the MC weight columns


# TEMPORARY(mc-sharing) -- delete once 2025 has MC of its own.
def get_mc_split_config(year: str, split_shared_mc: bool = False) -> MCSplitConfig:
    """Resolve which MC a year is built from, and how its weights must be rescaled.

    2025 has no MC of its own. With ``split_shared_mc`` it is built from the 2024 sample,
    split 50/50 by event parity so that the 2024 and 2025 templates stay statistically
    independent when they enter the same fit. Each half is scaled by 2 to recover the full
    2024 yield, and 2025 is then rescaled to its own luminosity.

    Without ``split_shared_mc``, 2024 uses its full sample and 2025 cannot be built at all.
    """
    if year == "2025":
        if not split_shared_mc:
            raise ValueError(
                "2025 has no MC of its own. Pass --split-shared-mc to build the 2025 "
                "templates from half of the 2024 MC (2024 then uses the other half), "
                "or drop 2025 from --years."
            )
        source_year = "2024"
        target_lumi = hh_vars.LUMI.get(year)
        if target_lumi is None:
            target_lumi = sum(v for k, v in hh_vars.LUMI.items() if k.startswith("2025"))
        # x2 recovers the full 2024 yield from the half we keep; the luminosity ratio then
        # rescales those 2024-normalized weights to 2025.
        return MCSplitConfig(source_year, 1, 2.0 * target_lumi / hh_vars.LUMI[source_year])

    if year == "2024" and split_shared_mc:
        # half the events are reserved for 2025, so x2 recovers the full 2024 yield
        return MCSplitConfig(year, 0, 2.0)

    return MCSplitConfig(year, None, 1.0)


# TEMPORARY(mc-sharing) -- delete once 2025 has MC of its own.
def mc_split_mask(run, luminosity_block, event, split_half: int) -> np.ndarray:
    """Deterministic 50/50 partition of MC events by (run + lumi + event) parity.

    Each field is reduced mod 2 before summing, so the arithmetic stays in range for the
    skimmer's dtypes (run/lumi uint32, event uint64) with no cast at all. Non-integer ids
    are rejected rather than coerced: event numbers run past 2**53, so a float column has
    already lost exactly the low bit this depends on, and splitting on it would silently
    produce a wrong -- but entirely plausible-looking -- partition.
    """
    parity = 0
    for name, raw in (("run", run), ("luminosityBlock", luminosity_block), ("event", event)):
        ids = np.asarray(raw)
        if not np.issubdtype(ids.dtype, np.integer):
            raise TypeError(f"{name} must have an integer dtype for the MC split, got {ids.dtype}")
        parity = parity + (ids % 2)
    return parity % 2 == split_half


def get_txbb_presel(txbb: str) -> float:
    """TXbb preselection on the higher-TXbb jet, ``H1TXbb >= get_txbb_presel(txbb)``."""
    if txbb == "pnet-legacy":
        return 0.8
    if txbb in ["glopart-v2", "pnet-v12", "glopart-v3"]:
        return 0.65  # HH4b sync: H1 TXbb > 0.65
    raise ValueError(f"no TXbb preselection defined for {txbb}")


def get_vjets_stitch(args) -> PtqqStitch | None:
    """``--vjets-stitch`` settings for ``utils.load_samples``; None without the flag.

    The TXbb load filter on the Bin-PTQQ samples is max(TXbb_0, TXbb_1) >= the H1 TXbb
    preselection. Every region used downstream (pass bins, fail, FOM ABCD regions incl. the
    low-TXbb anti-region) is built after ``mask_presel``, which requires exactly that (H1 is the
    higher-TXbb jet after ``reorder_txbb``, and TXbb has no JEC/JMSR variation), so the filter
    removes no event any region can use. There is no H2 TXbb preselection: the fail region has no
    floor by default and the FOM anti-region is H2TXbb < 0.3, so a min(TXbb) filter would cut into
    them; ``--vjets-stitch-txbb-min`` adds one only as a region-restricted stitch (see PtqqStitch).

    ``--vjets-stitch-mode range``: LHE-V-pT range stitch instead (``utils.ptqq_range_norm``; needs
    the LHE-pT re-skim, e.g. via ``--override-tag``), with the same TXbb load filter.
    """
    if not getattr(args, "vjets_stitch", False):
        return None
    txbb_min = getattr(args, "vjets_stitch_txbb_min", -1.0)
    return PtqqStitch(
        txbb_presel=get_txbb_presel(args.txbb),
        txbb_min=txbb_min if txbb_min >= 0 else None,
        mode=getattr(args, "vjets_stitch_mode", "effective-lumi"),
    )


def get_override_dir(args) -> str | None:
    """``--override-tag`` skim directory for ``utils.load_samples(override_dir=...)``, or None."""
    override_tag = getattr(args, "override_tag", None)
    return f"{args.data_dir}/{override_tag}" if override_tag else None


def get_zz4b_replace(args) -> ZZ4bReplace | None:
    """``--zz4b-tag`` settings for ``utils.load_samples(zz4b_replace=...)``; None without the flag.

    The tag holds the ZZto4B-1Jets skim (2024; 2025 reads it through --split-shared-mc). The zz
    label then reads ``hh_vars.zz4b_replace_selectors`` with that tag as a further override
    directory, and ``utils.load_samples`` takes ZZ->bbbb in the ZZto4B MadSpin window from ZZto4B
    alone (dropping those inclusive ZZ events) in every year that has both. Other years load the zz
    label as before.
    """
    if not getattr(args, "zz4b_tag", None):
        return None
    return ZZ4bReplace()


def zz4b_suffix(args, source_year: str) -> str:
    """FOM slim-cache token of the ZZto4B replacement for an MC source year: "__zz4b-<tag>" if
    --zz4b-tag has a ZZto4B-1Jets directory for it, else ""."""
    zz4b_tag = getattr(args, "zz4b_tag", None)
    if (
        not zz4b_tag
        or not (Path(args.data_dir) / zz4b_tag / source_year / hh_vars.ZZ4B_SAMPLE).is_dir()
    ):
        return ""
    return f"__zz4b-{zz4b_tag}"


def glopartv3_jmsr_on(args) -> bool:
    """Whether MC gets the load-time JMS/JMR of the glopart-v3 mass (``--glopartv3-jmsr``).

    The v15 skimmer applies JMS/JMR only to the glopart-v2 mass, so for glopart-v3 PostProcess
    applies the ``hh_vars.jmsr_values`` numbers itself (``postprocessing.jmsr_correct_mass``).
    getattr: callers that build their own args without the flag keep the uncorrected mass.
    """
    return args.txbb == "glopart-v3" and getattr(args, "glopartv3_jmsr", False)


def mreg_str(args) -> str:
    """Regressed-mass branch of the fit mass and the BDT inputs (``--mass-branch``).

    ``hh_vars.mreg_strings[args.txbb]`` unless --mass-branch overrides it (e.g. the GloParT-v3
    generic mass bbFatJetParT3massGeneric in place of X2p). getattr: callers that build their own
    args without the flag keep the default mass.
    """
    return getattr(args, "mass_branch", None) or mreg_strings[args.txbb]


def fom_cache_tag(args, year: str) -> str:
    """Key of a year in the slim FOM cache (``fom_cache``).

    ``args.tag``, plus "__vjstitch..." if --vjets-stitch changes that year's V+jets, i.e. if its MC
    source year holds open-ended Bin-PTQQ samples (2024, and 2025, which borrows the 2024 MC). All
    other years load identically with and without the flag, so they share the plain cache.

    Plus "__jmsr<hash of the JMS/JMR values>" when the glopart-v3 JMS/JMR correction is on
    (``glopartv3_jmsr_on``): the cache stores the MC mass and the BDT features built from it, so
    corrected, uncorrected and differently corrected frames never share a key.

    ``--vjets-stitch-mode range`` gives "__vjrange" instead of "__vjstitch...", and
    ``--override-tag T`` adds "__ovr-T" to every year whose MC source year T has a directory for.

    Plus "__wxshalf" (before any "__jmsr...") for every year whose MC source year is 2022-2023BPix
    (``utils.W_XSEC_CORRECTION_ERAS``): their V+jets holds the 2022-2023 W samples whose cross
    sections are halved (x0.5 since 2026-09-25; xsecs.py "/ 2" since 2026-09-28, with
    ``utils._apply_w_xsec_correction`` rescaling the skims made with the 2x XSDB values), so a
    cache built without it (doubled W, key without the suffix) is never read again. 2024 and 2025
    (2024 MC) keep their keys: their frames are unchanged.

    Plus "__hbb1prod" (after "__wxshalf") for every year whose MC source year has its own ttH(bb) or
    VBF H(bb) selector (``hh_vars.tthtobb_era_selectors``, ``hh_vars.novhhtobb_era_selectors``:
    2022, 2022EE): each loads one production instead of the two the common selectors summed (since
    2026-09-27), so a cache with the doubled ttH/VBF H (key without the suffix) is never read again.
    The other years' frames are unchanged.

    Plus "__dibosonexact" (after "__hbb1prod") for every year whose MC source year is in
    ``DIBOSON_EXACT_ERAS`` (2022-2023BPix): their skims hold the decay-specific ZZ/WW/WZ samples next
    to the inclusive ones, and the exact diboson selectors (``hh_vars.common_samples_bg``, since the
    origin/main merge) load only the inclusive ones instead of the sum, so a cache with the summed
    diboson (key without the suffix) is never read again. 2024 and 2025 (2024 MC) have only the
    inclusive samples and keep their keys.

    Plus "__lumi<hash>" (after "__hbb1prod" and "__dibosonexact") for every year (since
    2026-10-24): its data are the golden events the skims hold and its MC is scaled to their
    luminosity (``utils._apply_golden_json``, ``HH4b.data_lumi``), and the MC split factor depends
    on LUMI; the hash covers the year's golden JSON, ``<tag>/lumi_<year>.json`` and the LUMI of the
    year and of its MC source year, so a cache of other data or luminosities is never read again.

    Plus "__ttbdtsf" at the end of every key (since 2026-09-29): the ttbar frame stores the ttbar
    BDT-shape SF of its weights (``TTBAR_BDTSF_COL``), which ``fom_cache_rescore`` re-evaluates
    with the scanned model. Caches without it (ttbar weights with the SF of the model that built
    them, key without the suffix) are never read again.

    Plus "__trigedge" just before "__ttbdtsf" in every key (since 2026-10-24): the MC weights carry
    the trigger SF with the jets outside the efficiency maps at the edge bins
    (``corrections.trigger_SF``), where they had SF = 1 before.

    Plus "__zz4b-<tag>" (before any "__jmsr...") for every year whose MC source year has a
    ZZto4B-1Jets directory in --zz4b-tag (``zz4b_suffix``): its zz frame holds ZZto4B in place of
    the inclusive ZZ -> bbbb events. The other years keep their keys.

    Plus "__m-<mass>" (e.g. "__m-ParT3massGeneric", just before any "__jmsr...") when the fit mass
    (``mreg_str``) is not the tagger's original default: the cache stores the fit mass and the BDT
    features built from it. For glopart-v3 that original default is X2p (the default is the generic
    mass since 2026-12, and both have the same JMS/JMR placeholders, so the "__jmsr" hash alone
    would not keep them apart); X2p caches keep their keys.
    """
    tail = FOM_CACHE_TRIG_SUFFIX + FOM_CACHE_TTSF_SUFFIX
    if glopartv3_jmsr_on(args):
        vals = json.dumps(hh_vars.jmsr_values[mreg_str(args)], sort_keys=True)
        tail = "__jmsr" + hashlib.sha1(vals.encode()).hexdigest()[:8] + tail

    original_default = (
        "bbFatJetParT3massX2p" if args.txbb == "glopart-v3" else mreg_strings[args.txbb]
    )
    if mreg_str(args) != original_default:
        tail = "__m-" + mreg_str(args).removeprefix("bbFatJet") + tail

    try:
        split = get_mc_split_config(year, split_shared_mc=getattr(args, "split_shared_mc", False))
        source_year = split.source_year
    except ValueError:
        source_year = year
    tail = zz4b_suffix(args, source_year) + tail
    if getattr(args, "ak4away_assignment", "exclusive") == "shared":
        tail = "__ak4shared" + tail
    xsec_suffix = FOM_CACHE_XSEC_SUFFIX if source_year in W_XSEC_CORRECTION_ERAS else ""
    if (
        source_year in hh_vars.tthtobb_era_selectors
        or source_year in hh_vars.novhhtobb_era_selectors
    ):
        xsec_suffix += FOM_CACHE_TTH_SUFFIX
    if source_year in DIBOSON_EXACT_ERAS:
        xsec_suffix += FOM_CACHE_DIBOSON_SUFFIX
    golden = hh_vars.GOLDEN_JSON.get(year)
    golden_md5 = golden and hashlib.md5((GOLDEN_JSON_DIR / golden).read_bytes()).hexdigest()
    skim_lumi = data_lumi.lumi_corrections(Path(args.data_dir) / args.tag, year)
    lumi = json.dumps([golden_md5, skim_lumi, hh_vars.LUMI[year], hh_vars.LUMI[source_year]])
    xsec_suffix += FOM_CACHE_LUMI_PREFIX + hashlib.sha1(lumi.encode()).hexdigest()[:8]
    stitch = get_vjets_stitch(args)
    override_tag = getattr(args, "override_tag", None)
    if stitch is None and not override_tag:
        return args.tag + xsec_suffix + tail
    skim_dirs = [Path(args.data_dir) / args.tag / source_year]
    override_suffix = ""
    if override_tag and (Path(args.data_dir) / override_tag / source_year).is_dir():
        override_suffix = f"__ovr-{override_tag}"
        skim_dirs.append(Path(args.data_dir) / override_tag / source_year)
    if stitch is None or not any(
        ptqq_open_threshold(p.name) is not None
        for skim_dir in skim_dirs
        if skim_dir.is_dir()
        for p in skim_dir.iterdir()
    ):
        return args.tag + override_suffix + xsec_suffix + tail
    suffix = "__vjrange" if stitch.mode == "range" else "__vjstitch"
    if stitch.txbb_min is not None:
        suffix += f"-txbbmin{stitch.txbb_min:g}".replace(".", "p")
    return args.tag + suffix + override_suffix + xsec_suffix + tail


class TtbarBDTShapeSFs(NamedTuple):
    """ttbar BDT-shape SF tables of a BDT model and their decorrelation bins."""

    ggf: object  # correctionlib correction of bdt_score
    vbf: object  # ... of bdt_score_vbf, used in the VBF category (--correct-vbf-bdt-shape)
    ggf_bins: list
    vbf_bins: list | None  # None without --correct-vbf-bdt-shape


def load_ttbar_bdtshape_sfs(args) -> TtbarBDTShapeSFs:
    """ttbar BDT-shape SFs of ``args.bdt_model``, or of 25Feb5_v13_glopartv2_rawmass if it has none."""
    default = "25Feb5_v13_glopartv2_rawmass"
    return TtbarBDTShapeSFs(
        ggf=corrections._load_ttbar_bdtshape_sfs(
            "cat5",
            args.bdt_model if args.bdt_model in ttbarsfs_decorr_ggfbdt_bins else default,
            "bdt_score",
        ),
        vbf=corrections._load_ttbar_bdtshape_sfs(
            "cat5",
            args.bdt_model if args.bdt_model in ttbarsfs_decorr_vbfbdt_bins else default,
            "bdt_score_vbf",
        ),
        ggf_bins=ttbarsfs_decorr_ggfbdt_bins.get(
            args.bdt_model, ttbarsfs_decorr_ggfbdt_bins[default]
        ),
        vbf_bins=(
            ttbarsfs_decorr_vbfbdt_bins.get(args.bdt_model, ttbarsfs_decorr_vbfbdt_bins[default])
            if args.correct_vbf_bdt_shape
            else None
        ),
    )


def ttbar_sf_vbf_mask(args, events: pd.DataFrame):
    """Events whose ttbar BDT-shape SF is the VBF one: the VBF category at args' working points."""
    if not args.vbf:
        # if no VBF region, set all events to "fail VBF"
        return np.zeros(len(events), dtype=bool)
    mask_vbf = (events["bdt_score_vbf"] > args.vbf_bdt_wp) & (events["H2TXbb"] > args.vbf_txbb_wp)
    if not args.vbf_priority:
        mask_bin1 = (events["H2TXbb"] > args.txbb_wps[0]) & (events["bdt_score"] > args.bdt_wps[0])
        # prioritize bin 1 i.e. veto events in VBF region that pass the bin 1 selection
        mask_vbf = mask_vbf & ~(mask_bin1)
    return mask_vbf


def ttbar_bdtshape_sf(args, events: pd.DataFrame, mask_vbf, sfs: TtbarBDTShapeSFs) -> np.ndarray:
    """Nominal ttbar BDT-shape SF per event: the ggF SF of bdt_score, with
    --correct-vbf-bdt-shape the VBF SF of bdt_score_vbf in ``mask_vbf`` (``ttbar_sf_vbf_mask``)."""
    # inclusive bdt shape correction
    bdtsf, _, _ = corrections.ttbar_SF(sfs.ggf, events, "bdt_score")
    # use bdt_vbf correction for vbf category if it exists
    if args.correct_vbf_bdt_shape:
        vbfbdtsf, _, _ = corrections.ttbar_SF(sfs.vbf, events, "bdt_score_vbf")
        bdtsf[mask_vbf] = vbfbdtsf[mask_vbf]
    return bdtsf


def ttbar_bdtshape_sf_shifts(
    args, events: pd.DataFrame, mask_vbf, sfs: TtbarBDTShapeSFs
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per-bin up/down variations of the ttbar BDT-shape SF, {weight column: (shifted SF, SF)}.

    Each column is the corrected weight x shifted SF / SF. The ggF bins act outside ``mask_vbf``
    and the VBF bins inside it; both exist only with --correct-vbf-bdt-shape.
    """
    shifts = {}
    if not args.correct_vbf_bdt_shape:
        return shifts
    for label, table, score, bins, unused in (
        ("ggF", sfs.ggf, "bdt_score", sfs.ggf_bins, mask_vbf),
        ("VBF", sfs.vbf, "bdt_score_vbf", sfs.vbf_bins, ~mask_vbf),
    ):
        for i in range(len(bins) - 1):
            sf, sf_up, sf_dn = corrections.ttbar_SF(table, events, score, bins[i : i + 2])
            # only use this correction/uncertainty where it applies
            for arr in (sf, sf_up, sf_dn):
                arr[unused] = np.ones(np.sum(unused))
            name = f"weight_ttbarSF_{label}_BDT_bin_{bins[i]}_{bins[i+1]}"
            shifts[f"{name}Up"] = (sf_up, sf)
            shifts[f"{name}Down"] = (sf_dn, sf)
    return shifts


def fom_cache_rescore(args, events: dict[str, pd.DataFrame], year: str, model, feats) -> None:
    """Score the slim FOM cache frames of ``year`` with ``model`` (``args.bdt_model``), in place.

    The cached ttbar weights carry the ttbar BDT-shape SF of the model and working points that built
    the cache (``TTBAR_BDTSF_COL``). It is re-evaluated with the new scores and args' working points
    as in ``load_process_run3_samples``, every ttbar weight column is rescaled by new / old SF and
    the per-bin BDT-shape variations are rebuilt, so the weights equal those of a direct load.
    """
    for df in events.values():
        feat_order = _add_year_features(df, feats, year)
        add_bdt_scores(
            df,
            model.predict_proba(df[feat_order] if feat_order is not None else df),
            "",
            weight_ttbar=args.weight_ttbar_bdt,
            bdt_disc=args.bdt_disc,
        )
    tt = events.get("ttbar")
    if tt is None:
        return
    if TTBAR_BDTSF_COL not in tt:
        raise ValueError(f"{year} slim-cache ttbar frame has no {TTBAR_BDTSF_COL}: rebuild it")
    sfs = load_ttbar_bdtshape_sfs(args)
    mask_vbf = ttbar_sf_vbf_mask(args, tt)
    bdtsf = ttbar_bdtshape_sf(args, tt, mask_vbf, sfs)
    ratio = bdtsf / tt[TTBAR_BDTSF_COL].to_numpy()
    weight_cols = [
        col
        for col in tt.columns
        if col == "weight" or col.startswith(("weight_", "scale_weights_", "pdf_weights_"))
    ]
    for col in weight_cols:
        tt[col] = tt[col].to_numpy() * ratio
    for col, (sf_shift, sf) in ttbar_bdtshape_sf_shifts(args, tt, mask_vbf, sfs).items():
        tt[col] = tt["weight"] * sf_shift / sf
    tt[TTBAR_BDTSF_COL] = bdtsf


def load_process_run3_samples(
    args,
    year,
    bdt_training_keys,
    control_plots,
    plot_dir,
    mass_window,
    rerun_inference=False,
    only_keys=None,
):
    plot_dir = Path(plot_dir)
    # define BDT model
    if rerun_inference:
        bdt_model = xgb.XGBClassifier()
        bdt_model.load_model(
            fname=f"{HH4B_DIR}/src/HH4b/boosted/bdt_trainings_run3/{args.bdt_model}/trained_bdt.model"
        )

    # load tt corrections
    tt_ptjj_sf = corrections._load_ttbar_sfs(year, "PTJJ", args.txbb)
    tt_xbb_sf = corrections._load_ttbar_sfs(year, "Xbb", args.txbb)
    tt_tau32_sf = corrections._load_ttbar_sfs(year, "Tau3OverTau2", args.txbb)
    tt_bdtshape_sfs = load_ttbar_bdtshape_sfs(args)

    # get dictionary bins from keys
    # add defaults so that these do not fail
    ttsf_xbb_bins = ttbarsfs_decorr_txbb_bins.get(
        args.txbb, ttbarsfs_decorr_txbb_bins["glopart-v2"]
    )
    TXbb_pt_corr_bins = txbbsfs_decorr_pt_bins.get(args.txbb, txbbsfs_decorr_pt_bins["glopart-v2"])
    TXbb_wps = txbbsfs_decorr_txbb_wps.get(args.txbb, txbbsfs_decorr_txbb_wps["glopart-v2"])

    # load TXbb SFs
    if args.an184_txbb_sfs and args.txbb == "glopart-v3":
        # Real glopart-v3 calibration: AN-23-184's measured GloParT-v3 Zbb SFs. Our glopart-v2 WP
        # bands (defaulted above for v3) coincide with AN-184's purity edges, so WP1<->VHP(>0.99),
        # WP2<->HP([0.975,0.99]), WP3<->MP([0.95,0.975]); WP4([0.3,0.95]) has no AN-184 measurement
        # (SF=1, 2x-MP uncertainty). Reads corrections/data/txbb_sfs/glopart-v3/{2022,2023}/
        # sf_an184_zbb.json. Replaces the dummy/borrow stopgaps with real v3 numbers.
        txbb_sf = corrections._load_txbb_sfs(
            year,
            "sf_an184_zbb",
            TXbb_wps,
            TXbb_pt_corr_bins,
            "glopart-v3",
        )
    elif args.borrow_txbb_sfs and args.txbb == "glopart-v3":
        # Proxy calibration for glopart-v3 (no v3 TXbb SFs measured yet): borrow the measured
        # glopart-v2 Zbb SFs. TXbb_wps / TXbb_pt_corr_bins already default to the glopart-v2
        # definitions above, so the SF-file keys match; the v2 WP bands are applied to the
        # ParT3TXbb score. Stopgap (mirrors the v2-borrowed ttbar SFs), NOT a real v3 calibration.
        txbb_sf = corrections._load_txbb_sfs(
            year,
            "sf_glopart-v2_zbb",
            TXbb_wps,
            TXbb_pt_corr_bins,
            "glopart-v2",
        )
    elif args.dummy_txbb_sfs or args.txbb not in ["pnet-legacy", "glopart-v2"]:
        txbb_sf = corrections._load_dummy_txbb_sfs(
            TXbb_wps,
            TXbb_pt_corr_bins,
            sf=1.0,
            sf_unc=0.15,
        )
    elif args.txbb == "pnet-legacy":
        txbb_sf = corrections._load_txbb_sfs(
            year,
            "sf_txbbv11_Jul3_freezeSFs_combinedWPs",
            TXbb_wps,
            TXbb_pt_corr_bins,
            args.txbb,
        )
    elif args.txbb == "glopart-v2":
        txbb_sf = corrections._load_txbb_sfs(
            year,
            "sf_glopart-v2_zbb",
            TXbb_wps,
            TXbb_pt_corr_bins,
            args.txbb,
        )

    # get function
    make_bdt_dataframe = importlib.import_module(
        f".{args.bdt_config}", package="HH4b.boosted.bdt_trainings_run3"
    )

    # define cutflows
    samples_year = list(samples_run3[year].keys())

    # TEMPORARY(mc-sharing) -- delete once 2025 has MC of its own.
    # 2025 has no dedicated MC; under --split-shared-mc it is built from half of the 2024
    # sample, with 2024 taking the other half. Data always comes from the year itself.
    # getattr: overlap/eventlist.py and Scaling_Toys.py build their own args without
    # this flag. They never build 2025, so defaulting to no sharing preserves their
    # behaviour exactly (full 2024 MC, weights untouched).
    mc_split = get_mc_split_config(year, split_shared_mc=getattr(args, "split_shared_mc", False))

    # QCD MC (control plots, ROC): only the HT bins >= 400, for every tagger; the bins below are
    # in the trigger turn-on (few events with huge weights). The QCD subsample naming differs
    # between skims and eras ('QCD-4Jets_HT-*' in the v15 2022-2023BPix skims, 'QCD_HT-*' in the
    # v15 2024 and the older skims), so both spellings are listed, as in
    # hh_vars.common_samples_bg["qcd"]; each era's skim has only one of them. Also set for the MC
    # source year (2025 reads the 2024 MC under --split-shared-mc).
    qcd_ht400 = [
        f"{prefix}{ht}"
        for prefix in ["QCD-4Jets_HT-", "QCD_HT-"]
        for ht in [
            "400to600",
            "600to800",
            "800to1000",
            "1000to1200",
            "1200to1500",
            "1500to2000",
            "2000",
        ]
    ]
    for _year in dict.fromkeys([year, mc_split.source_year]):
        samples_run3[_year]["qcd"] = qcd_ht400

    if mc_split.source_year != year:
        samples_year = [hh_vars.data_key] + [
            k for k in samples_run3[mc_split.source_year] if k != hh_vars.data_key
        ]

    if not control_plots and not args.bdt_roc and "qcd" in samples_year:
        samples_year.remove("qcd")
    # chunked cache build: restrict to the requested sample groups (e.g. just
    # "data") so a heavy year (2024) can be built in smaller memory chunks.
    if only_keys is not None:
        samples_year = [k for k in samples_year if k in only_keys]
        logger.info(f"Restricting to sample groups: {samples_year}")
    cutflow = pd.DataFrame(index=samples_year)
    cutflow_dict = {}

    # region in which QCD trigger weights were extracted
    trigger_region = "QCD"

    events_dict_postprocess = {}
    columns_by_key = {}
    # if year == "2024":
    #    samples_year.remove("qcd")
    for key in samples_year:
        logger.info(f"Load samples {key}")

        # TEMPORARY(mc-sharing): MC keys for a shared year read from the source year's
        # sample (e.g. 2025 MC <- 2024 disk); data always comes from the year itself.
        source_year = year
        if mc_split.source_year != year and key != hh_vars.data_key:
            source_year = mc_split.source_year

        samples_to_process = {source_year: {key: samples_run3[source_year][key]}}
        # --vjets-stitch (opt-in): all four open-ended 2024 Bin-PTQQ samples, stitched in
        # utils.load_samples; without it (default) only Bin-PTQQ-100 is read for 2024.
        ptqq_stitch = get_vjets_stitch(args) if key == "vjets" else None
        if ptqq_stitch is not None:
            samples_to_process = {source_year: {key: hh_vars.vjets_stitch_selectors}}
            logger.info(f"vjets: stitching the open-ended Bin-PTQQ samples with {ptqq_stitch}")
        # --zz4b-tag (opt-in): ZZto4B-1Jets from that skim tag, combined with the inclusive ZZ in
        # utils.load_samples wherever both exist (2024, and 2025 from the 2024 MC)
        zz4b_replace = get_zz4b_replace(args) if key == "zz" else None
        override_dirs = [d for d in [get_override_dir(args)] if d is not None]
        if zz4b_replace is not None:
            samples_to_process = {source_year: {key: hh_vars.zz4b_replace_selectors}}
            override_dirs.append(f"{args.data_dir}/{args.zz4b_tag}")
            logger.info(f"zz: ZZto4B replacement {zz4b_replace} with {args.zz4b_tag}")

        _loaded = load_run3_samples(
            f"{args.data_dir}/{args.tag}",
            source_year,
            samples_to_process,
            reorder_txbb=True,
            # JEC/JMR systematic shift columns are only needed for templates;
            # skip them for a nominal FOM scan (and avoids missing-column errors
            # when a skimmer lacks them, e.g. glopart-v3 v15 signal skimmer).
            # --no-systematics also skips them (nominal-only templates).
            load_systematics=args.templates and args.systematics,
            txbb_version=args.txbb,
            scale_and_smear=args.scale_smear,
            mass_str=mreg_str(args),
            bdt_version=args.bdt_model,
            ptqq_stitch=ptqq_stitch,
            # glopart-v3: JMS/JMR of the MC mass at load time (before the MC split, so a shared
            # year's two halves come from one set of draws), with the values of `year` (2025 MC is
            # read from the 2024 skim)
            jmsr_correct=glopartv3_jmsr_on(args),
            jmsr_year=year,
            # --override-tag (opt-in): that skim's sample directories replace --tag's
            # (--zz4b-tag: also the ZZto4B-1Jets skim, zz label only)
            override_dir=override_dirs or None,
            zz4b_replace=zz4b_replace,
            ak4away_assignment=getattr(args, "ak4away_assignment", "exclusive"),
            # TODO(mc-sharing): the year the (shared 2024) MC is used for
            mc_year=year,
        )
        # Safety net: if a sample has no events in the skimmer for this year
        # (e.g. a background absent in some era), skip it instead of crashing
        # on the missing key.  Minor backgrounds dropping in a year is a small,
        # consistent-across-models effect for a FOM comparison.
        if key not in _loaded:
            logger.warning(f"Sample {key} absent for {source_year}; skipping.")
            continue
        events_dict = _loaded[key]

        # TEMPORARY(mc-sharing) -- delete once 2025 has MC of its own.
        # Keep this year's parity half of the shared 2024 MC and divide by the half's actual
        # generator-weight fraction f (exact for any split imbalance); weight_scale / 2 is the
        # 2024->2025 lumi factor (1 for 2024).
        if mc_split.split_half is not None and key != hh_vars.data_key:
            _mask = mc_split_mask(
                events_dict["run"].to_numpy().squeeze(),
                events_dict["luminosityBlock"].to_numpy().squeeze(),
                events_dict["event"].to_numpy().squeeze(),
                mc_split.split_half,
            )
            _wcol = (
                "finalWeight"
                if "finalWeight" in events_dict.columns.get_level_values(0)
                else "weight"
            )
            _w = np.asarray(events_dict[_wcol]).astype(float).squeeze()
            _f = _w[_mask].sum() / _w.sum()
            lumi_factor = mc_split.weight_scale / 2.0
            # exact recovery 1/f; fall back to the assumed x2 only if f is degenerate
            recover = (1.0 / _f) if _f > 0 else 2.0
            split_scale = recover * lumi_factor
            logger.info(
                f"{key} {year}: split half {mc_split.split_half} genweight fraction f={_f:.4f} "
                f"-> recover 1/f={recover:.4f} (assumed 2.0), lumi_factor={lumi_factor:.4f}, "
                f"scale={split_scale:.4f}"
            )
            events_dict = events_dict.loc[_mask].copy()

            weight_cols = [
                col
                for col in events_dict.columns.get_level_values(0).unique()
                if col in {"weight", "finalWeight", "scale_weights", "pdf_weights"}
                or (col.startswith("weight_") and "noxsec" not in col and "nonorm" not in col)
            ]
            for col in weight_cols:
                events_dict[col] = events_dict[col] * split_scale

        # inference and assign score
        jshifts = [""]
        # JEC/JMR shifts only matter for templates; for a nominal FOM scan the
        # shifted columns aren't loaded (load_systematics above), so stay
        # nominal-only to avoid missing-column errors.  --no-systematics same.
        if args.templates and args.systematics:
            if key in hh_vars.syst_keys:
                jshifts += hh_vars.jec_shifts
            if key in hh_vars.jmsr_keys:
                jshifts += hh_vars.jmsr_shifts
        logger.info(f"JEC shifts {jshifts}")

        logger.info("Add BDT scores")
        bdt_events = {}
        chunk_size = args.bdt_inference_chunk_size
        for jshift in jshifts:
            if rerun_inference:
                logger.info("Re-run inference")
            else:
                # assert bdt_disc is true
                if not args.bdt_disc:
                    raise ValueError("only BDT discriminant available from skimmer")
            bdt_events[jshift] = _build_and_score_bdt_events(
                events_dict,
                make_bdt_dataframe,
                get_var_mapping(jshift),
                rerun_inference=rerun_inference,
                bdt_model=bdt_model if rerun_inference else None,
                chunk_size=chunk_size,
                weight_ttbar=args.weight_ttbar_bdt,
                bdt_disc=args.bdt_disc,
                jshift=jshift,
                year=year,
                bdt_model_name=args.bdt_model,
            )

            # redefine VBF variables
            key_map = get_var_mapping(jshift)
            vbf1_pt = events_dict[(key_map("VBFJetPt"), 0)]
            vbf2_pt = events_dict[(key_map("VBFJetPt"), 1)]
            mask_negative_vbf = (vbf1_pt < 0) | (vbf2_pt < 0)
            bdt_events[jshift].loc[mask_negative_vbf, key_map("VBFjjMass")] = -1
            bdt_events[jshift].loc[mask_negative_vbf, key_map("VBFjjDeltaEta")] = -1

            # redefine AK4Away variables
            ak4away1_pt = events_dict[(key_map("AK4JetAwayPt"), 0)]
            ak4away2_pt = events_dict[(key_map("AK4JetAwayPt"), 1)]
            mask_negative_ak4away1 = ak4away1_pt < 0
            mask_negative_ak4away2 = ak4away2_pt < 0
            bdt_events[jshift].loc[mask_negative_ak4away1, key_map("H1AK4JetAway1dR")] = -1
            bdt_events[jshift].loc[mask_negative_ak4away1, key_map("H1AK4JetAway1mass")] = -1
            bdt_events[jshift].loc[mask_negative_ak4away2, key_map("H2AK4JetAway2dR")] = -1
            bdt_events[jshift].loc[mask_negative_ak4away2, key_map("H2AK4JetAway2mass")] = -1

        if len(jshifts) == 1:
            bdt_events = bdt_events[jshifts[0]]
        else:
            bdt_events = pd.concat([bdt_events[jshift] for jshift in jshifts], axis=1)
            # remove duplicates (shared nominal columns appear in every per-shift DataFrame)
            bdt_events = bdt_events.loc[:, ~bdt_events.columns.duplicated()].copy()
        nevents = len(bdt_events.index)

        # add more variables for control plots
        # using dictionary batching to avoid repeated memory allocation with pd.DataFrame
        more_vars = {
            "H1Pt": events_dict["bbFatJetPt"][0],
            "H2Pt": events_dict["bbFatJetPt"][1],
            "H1Msd": events_dict["bbFatJetMsd"][0],
            "H2Msd": events_dict["bbFatJetMsd"][1],
            "H1TXbb": events_dict[txbb_strings[args.txbb]][0],
            "H1DiscTXbb": discretize_var(
                events_dict[txbb_strings[args.txbb]][0], bins=[0, 0.8, 0.9, 0.94, 0.97, 0.99, 1]
            ),
            "H2TXbb": events_dict[txbb_strings[args.txbb]][1],
            "H2DiscTXbb": discretize_var(
                events_dict[txbb_strings[args.txbb]][1], bins=[0, 0.8, 0.9, 0.94, 0.97, 0.99, 1]
            ),
            "H1PNetMass": events_dict[mreg_str(args)][0],
            "H2PNetMass": events_dict[mreg_str(args)][1],
        }
        if args.templates and args.systematics and key in hh_vars.jmsr_keys:
            more_vars.update(
                {
                    f"H{jet + 1}PNetMass_{jshift}": events_dict[f"{mreg_str(args)}_{jshift}"][jet]
                    for jshift in hh_vars.jmsr_shifts
                    for jet in [0, 1]
                }
            )

        # add HLTs
        more_vars.update(
            {
                "hlt": np.any(
                    np.array(
                        [
                            events_dict[trigger].to_numpy()[:, 0]
                            for trigger in postprocessing.HLTs[year]
                            if trigger in events_dict
                        ]
                    ),
                    axis=0,
                )
            }
        )

        # finalWeight: includes genWeight, puWeight
        more_vars.update({"weight": events_dict["finalWeight"].to_numpy()})
        # scale, pdf weights (theory unc — loaded only with systematics, i.e. templates:
        # load_systematics=args.templates, so the v15 signal skimmer omits them on FOM scans).
        # Adopt main's memory-efficient .to_numpy()[:, i].copy() pattern.
        n_pdf_weights = 0
        if args.templates and args.systematics:
            if key in hh_vars.sig_keys + ["ttbar"]:
                scale_np = events_dict["scale_weights"].to_numpy()
                more_vars.update({f"scale_weights_{i}": scale_np[:, i].copy() for i in range(6)})
            if key in hh_vars.sig_keys:
                n_pdf_weights = events_dict["pdf_weights"].shape[1]
                pdf_np = events_dict["pdf_weights"].to_numpy()
                more_vars.update(
                    {f"pdf_weights_{i}": pdf_np[:, i].copy() for i in range(n_pdf_weights)}
                )
        # gen-level couplings + kinematics (from main; name-based / missing-safe helpers,
        # so safe on non-template FOM runs -> kept ungated to match main's behaviour).
        if key in hh_vars.sig_keys:
            kl, k2v = _parse_signal_couplings(key)
            more_vars.update(
                {
                    "kl": np.full(nevents, kl),
                    "k2v": np.full(nevents, k2v),
                }
            )
            for source, target in [
                ("single_weight_genweight", "genWeight"),
                ("lumiwgt", "lumiwgt"),
                ("xsecWeight", "xsecWeight"),
            ]:
                values = _get_column_array(events_dict, source)
                if values is not None:
                    more_vars[target] = values
            for column in ["Pt", "Eta", "Phi", "Mass"]:
                source = f"GenHiggs{column}"
                first = _get_indexed_column_array(events_dict, source, 0)
                second = _get_indexed_column_array(events_dict, source, 1)
                if first is not None and second is not None:
                    more_vars[f"{source}1"] = first
                    more_vars[f"{source}2"] = second
        pileup_ps_weights = [
            "weight_pileupUp",
            "weight_pileupDown",
            "weight_ISRPartonShowerUp",
            "weight_ISRPartonShowerDown",
            "weight_FSRPartonShowerUp",
            "weight_FSRPartonShowerDown",
        ]
        if key != "data":
            more_vars.update(
                {w: events_dict[w].squeeze() for w in pileup_ps_weights if w in events_dict}
            )

        # add event, run, lumi
        more_vars.update(
            {
                "run": events_dict["run"].squeeze(),
                "event": events_dict["event"].squeeze(),
                "luminosityBlock": events_dict["luminosityBlock"].squeeze(),
            }
        )

        # triggerWeights
        trigger_weight, trigger_weight_up, trigger_weight_dn = calculate_trigger_weights(
            events_dict, key, year, args.txbb, trigger_region, nevents
        )

        # Assign more_vars columns directly to avoid creating intermediate DataFrames.
        # Some columns (e.g. H1Pt, H2Pt) already exist from bdt_dataframe; skip them.
        for col, vals in more_vars.items():
            if col not in bdt_events.columns:
                bdt_events[col] = vals

        # TXbbWeight
        txbb_sf_weight = calculate_txbb_weights(
            bdt_events, key, txbb_sf, TXbb_wps, TXbb_pt_corr_bins, nevents
        )

        # remove training events if asked
        if (
            args.training_years is not None
            and year in args.training_years
            and key in bdt_training_keys
        ):
            bdt_events["event"] = events_dict["event"][0]
            inferences_dir = Path(
                f"../boosted/bdt_trainings_run3/{args.bdt_model}/inferences/{year}"
            )

            evt_list = np.load(inferences_dir / f"evt_{key}.npy")
            events_to_keep = bdt_events["event"].isin(evt_list)
            fraction = np.sum(events_to_keep.to_numpy() == 1) / bdt_events["event"].shape[0]
            logger.info(f"Keep {fraction}% of {key} for year {year}")
            bdt_events = bdt_events[events_to_keep]
            bdt_events["weight"] *= 1 / fraction  # divide by BDT test / train ratio

        # Release the raw parquet DataFrame; all needed data is now in bdt_events.
        del events_dict

        cutflow_dict[key] = OrderedDict([("Skimmer Preselection", np.sum(bdt_events["weight"]))])

        # tt corrections
        ttbar_weight = np.ones(nevents)
        mask_vbf = ttbar_sf_vbf_mask(args, bdt_events)

        if key == "ttbar":
            ptjjsf, _, _ = corrections.ttbar_SF(tt_ptjj_sf, bdt_events, "HHPt")
            tau32j1sf, tau32j1sf_up, tau32j1sf_dn = corrections.ttbar_SF(
                tt_tau32_sf, bdt_events, "H1T32"
            )
            tau32j2sf, tau32j2sf_up, tau32j2sf_dn = corrections.ttbar_SF(
                tt_tau32_sf, bdt_events, "H2T32"
            )
            tau32sf = tau32j1sf * tau32j2sf
            tau32sf_up = tau32j1sf_up * tau32j2sf_up
            tau32sf_dn = tau32j1sf_dn * tau32j2sf_dn

            # inclusive xbb correction
            tempw1, _, _ = corrections.ttbar_SF(tt_xbb_sf, bdt_events, "H1TXbb")
            tempw2, _, _ = corrections.ttbar_SF(tt_xbb_sf, bdt_events, "H2TXbb")
            txbbsf = tempw1 * tempw2

            # inclusive bdt shape correction (ggF, or VBF in the VBF category)
            bdtsf = ttbar_bdtshape_sf(args, bdt_events, mask_vbf, tt_bdtshape_sfs)

            # total ttbar correction
            ttbar_weight = ptjjsf * tau32sf * txbbsf * bdtsf
            if args.fom_cache:
                # the slim FOM cache keeps it: fom_cache_rescore re-evaluates it per model
                bdt_events[TTBAR_BDTSF_COL] = bdtsf

        # save corrected weights
        weights_to_correct = (
            ["weight"]
            + [f"scale_weights_{i}" for i in range(6)]
            + [f"pdf_weights_{i}" for i in range(n_pdf_weights)]
            + pileup_ps_weights
        )
        for w in weights_to_correct:
            if w in bdt_events:
                bdt_events[w] *= trigger_weight * ttbar_weight * txbb_sf_weight

        # using dictionary batching to avoid repeated memory allocation with pd.DataFrame
        variation_vars = {}
        # uncorrelated signal xbb up/dn variations in bins
        for wp in TXbb_wps:
            for j in range(len(TXbb_pt_corr_bins[wp]) - 1):
                nominal = np.ones(nevents)
                stat_up = np.ones(nevents)
                stat_dn = np.ones(nevents)
                for ijet in get_jets_for_txbb_sf(key):
                    # Cache array conversions: same columns are used for nominal/up/dn.
                    txbb_arr = bdt_events[f"H{ijet}TXbb"].to_numpy()
                    pt_arr = bdt_events[f"H{ijet}Pt"].to_numpy()
                    pt_range = TXbb_pt_corr_bins[wp][j : j + 2]
                    nominal *= corrections.restrict_SF(
                        txbb_sf["nominal"], txbb_arr, pt_arr, TXbb_wps[wp], pt_range
                    )
                    stat_up *= corrections.restrict_SF(
                        txbb_sf["stat_up"], txbb_arr, pt_arr, TXbb_wps[wp], pt_range
                    )
                    stat_dn *= corrections.restrict_SF(
                        txbb_sf["stat_dn"], txbb_arr, pt_arr, TXbb_wps[wp], pt_range
                    )
                variation_vars.update(
                    {
                        f"weight_TXbbSF_uncorrelated_{wp}_pT_bin_{TXbb_pt_corr_bins[wp][j]}_{TXbb_pt_corr_bins[wp][j+1]}Up": (
                            bdt_events["weight"] * stat_up / nominal
                        ),
                        f"weight_TXbbSF_uncorrelated_{wp}_pT_bin_{TXbb_pt_corr_bins[wp][j]}_{TXbb_pt_corr_bins[wp][j+1]}Down": (
                            bdt_events["weight"] * stat_dn / nominal
                        ),
                    }
                )

        if key == "ttbar":
            # ttbar xbb up/dn variations in bins'
            for i in range(len(ttsf_xbb_bins) - 1):
                tempw1, tempw1_up, tempw1_dn = corrections.ttbar_SF(
                    tt_xbb_sf, bdt_events, "H1TXbb", ttsf_xbb_bins[i : i + 2]
                )
                tempw2, tempw2_up, tempw2_dn = corrections.ttbar_SF(
                    tt_xbb_sf, bdt_events, "H2TXbb", ttsf_xbb_bins[i : i + 2]
                )
                variation_vars.update(
                    {
                        f"weight_ttbarSF_Xbb_bin_{ttsf_xbb_bins[i]}_{ttsf_xbb_bins[i+1]}Up": (
                            bdt_events["weight"] * tempw1_up * tempw2_up / (tempw1 * tempw2)
                        ),
                        f"weight_ttbarSF_Xbb_bin_{ttsf_xbb_bins[i]}_{ttsf_xbb_bins[i+1]}Down": (
                            bdt_events["weight"] * tempw1_dn * tempw2_dn / (tempw1 * tempw2)
                        ),
                    }
                )

            # bdt up/dn variations in bins
            variation_vars.update(
                {
                    col: bdt_events["weight"] * sf_shift / sf
                    for col, (sf_shift, sf) in ttbar_bdtshape_sf_shifts(
                        args, bdt_events, mask_vbf, tt_bdtshape_sfs
                    ).items()
                }
            )

        if key != "data":
            variation_vars.update(
                {
                    "weight_triggerUp": bdt_events["weight"] * trigger_weight_up / trigger_weight,
                    "weight_triggerDown": bdt_events["weight"] * trigger_weight_dn / trigger_weight,
                }
            )

        if key == "ttbar":
            variation_vars.update(
                {
                    "weight_ttbarSF_pTjjUp": bdt_events["weight"] * ptjjsf,
                    "weight_ttbarSF_pTjjDown": bdt_events["weight"] / ptjjsf,
                    "weight_ttbarSF_tau32Up": bdt_events["weight"] * tau32sf_up / tau32sf,
                    "weight_ttbarSF_tau32Down": bdt_events["weight"] * tau32sf_dn / tau32sf,
                }
            )
        # Assign variation columns directly; all are new so no duplicate guard needed.
        for col, vals in variation_vars.items():
            bdt_events[col] = vals
        bdt_events = bdt_events.reset_index(drop=True)

        # HLT selection
        mask_hlt = bdt_events["hlt"] == 1
        bdt_events = bdt_events[mask_hlt]
        cutflow_dict[key]["HLT"] = np.sum(bdt_events["weight"].to_numpy())

        txbb_presel = get_txbb_presel(args.txbb)

        for jshift in jshifts:
            logger.info(f"Inference and selection for jshift {jshift}")
            h1pt = check_get_jec_var("H1Pt", jshift)
            h2pt = check_get_jec_var("H2Pt", jshift)
            h1msd = check_get_jec_var("H1Msd", jshift)
            h1mass = check_get_jec_var(args.mass.replace("H2", "H1"), jshift)
            h2mass = check_get_jec_var(args.mass, jshift)
            category = check_get_jec_var("Category", jshift)
            bdt_score = check_get_jec_var("bdt_score", jshift)

            mask_presel = (
                (bdt_events[h1msd] >= 50)  # FIXME: replace by jet matched to trigger object
                & (bdt_events[h1pt] >= args.pt_first)
                & (bdt_events[h2pt] >= args.pt_second)
                & (bdt_events["H1TXbb"] >= txbb_presel)
                & (bdt_events["H2TXbb"] > 0.05)
                & (bdt_events[h2mass] >= 50)
                & (bdt_events[h2mass] <= 200)
                & (bdt_events[h1mass] >= 50)
                & (bdt_events[h1mass] <= 200)
            )
            bdt_events = bdt_events[mask_presel]

            ###### FINISH pre-selection
            mass_str = f"[{mass_window[0]}-{mass_window[1]}]"
            mask_mass = (bdt_events[h2mass] >= mass_window[0]) & (
                bdt_events[h2mass] <= mass_window[1]
            )

            # define category
            bdt_events[category] = 5  # all events

            # QCD CR (fail): txbb below the band. A lower TXbb floor (--fail-txbb-floor,
            # default 0.0 = no floor) restricts it to a narrow [floor, band) sideband so the
            # data-driven QCD sits kinematically close to the pass regions.
            mask_fail = (
                (bdt_events["H2TXbb"] < args.txbb_wps[1])
                & (bdt_events["H2TXbb"] >= args.fail_txbb_floor)
                & (bdt_events[bdt_score] > args.bdt_wps[2])
            )
            bdt_events.loc[mask_fail, category] = 4

            if args.vbf:
                bdt_score_vbf = check_get_jec_var("bdt_score_vbf", jshift)
                mask_vbf = (bdt_events[bdt_score_vbf] > args.vbf_bdt_wp) & (
                    bdt_events["H2TXbb"] > args.vbf_txbb_wp
                )
            else:
                # if no VBF region, set all events to "fail VBF"
                mask_vbf = np.zeros(len(bdt_events), dtype=bool)

            mask_bin1 = (bdt_events["H2TXbb"] > args.txbb_wps[0]) & (
                bdt_events[bdt_score] > args.bdt_wps[0]
            )

            if args.vbf_priority:
                # prioritize VBF region i.e. veto events in bin1 that pass the VBF selection
                mask_bin1 = mask_bin1 & ~(mask_vbf)
            else:
                # prioritize bin 1 i.e. veto events in VBF region that pass the bin 1 selection
                mask_vbf = mask_vbf & ~(mask_bin1)

            bdt_events.loc[mask_vbf, category] = 0

            bdt_events.loc[mask_bin1, category] = 1

            mask_corner = (bdt_events["H2TXbb"] < args.txbb_wps[0]) & (
                bdt_events[bdt_score] < args.bdt_wps[0]
            )
            # Bin2/Bin3 TXbb can be decoupled from the fail edge (txbb_wps[1]) via
            # --txbb-wp-bin2/--txbb-wp-bin3 (beyond-AN "scan above 0.85"); default (-1)
            # keeps the AN behavior (Bin2/Bin3 TXbb = txbb_wps[1] = fail edge). `fail`
            # (mask_fail above) always uses txbb_wps[1], so its control region is frozen.
            txbb_bin2 = args.txbb_wp_bin2 if args.txbb_wp_bin2 >= 0 else args.txbb_wps[1]
            txbb_bin3 = args.txbb_wp_bin3 if args.txbb_wp_bin3 >= 0 else args.txbb_wps[1]
            mask_bin2 = (
                (bdt_events["H2TXbb"] > txbb_bin2)
                & (bdt_events[bdt_score] > args.bdt_wps[1])
                & ~(mask_bin1)
                & ~(mask_corner)
                & ~(mask_vbf)
            )
            bdt_events.loc[mask_bin2, category] = 2

            mask_bin3 = (
                (bdt_events["H2TXbb"] > txbb_bin3)
                & (bdt_events[bdt_score] > args.bdt_wps[2])
                & ~(mask_bin1)
                & ~(mask_bin2)
                & ~(mask_vbf)
            )
            bdt_events.loc[mask_bin3, category] = 3

        # save cutflows for nominal variables
        cutflow_dict[key][f"H1Msd > 40 & H2Pt > {args.pt_second} & H1Pt > {args.pt_first}"] = (
            np.sum(bdt_events["weight"].to_numpy())
        )

        cutflow_dict[key]["BDT > min"] = np.sum(
            bdt_events["weight"][bdt_events["bdt_score"] > args.bdt_wps[2]].to_numpy()
        )

        cutflow_dict[key][f"Bin VBF {mass_str}"] = np.sum(
            bdt_events["weight"][mask_vbf & mask_mass].to_numpy()
        )
        cutflow_dict[key]["Bin VBF"] = np.sum(bdt_events["weight"][mask_vbf].to_numpy())
        cutflow_dict[key][f"Bin VBF {mass_str}"] = np.sum(
            bdt_events["weight"][mask_vbf & mask_mass].to_numpy()
        )

        cutflow_dict[key]["Bin 1"] = np.sum(bdt_events["weight"][mask_bin1].to_numpy())
        cutflow_dict[key][f"Bin 1 {mass_str}"] = np.sum(
            bdt_events["weight"][mask_bin1 & mask_mass].to_numpy()
        )

        cutflow_dict[key]["VBF & Bin 1 overlap"] = np.sum(
            bdt_events["weight"][
                (bdt_events["H2TXbb"] > args.txbb_wps[0])
                & (bdt_events["bdt_score"] > args.bdt_wps[0])
                & mask_vbf
            ].to_numpy()
        )

        cutflow_dict[key]["Bin 2"] = np.sum(bdt_events["weight"][mask_bin2].to_numpy())
        cutflow_dict[key][f"Bin 2 {mass_str}"] = np.sum(
            bdt_events["weight"][mask_bin2 & mask_mass].to_numpy()
        )

        cutflow_dict[key]["Bin 3"] = np.sum(bdt_events["weight"][mask_bin3].to_numpy())
        cutflow_dict[key][f"Bin 3 {mass_str}"] = np.sum(
            bdt_events["weight"][mask_bin3 & mask_mass].to_numpy()
        )

        # save year as column
        bdt_events["year"] = year

        # keep some (or all) columns
        columns = [
            "Category",
            "H2Msd",
            "bdt_score",
            "H2TXbb",
            "H2PNetMass",
            "H1Pt",
            "H2Pt",
            "weight",
            "event",
            "run",
            "luminosityBlock",
            "year",
        ]
        for jshift in jshifts:
            columns += [
                check_get_jec_var("Category", jshift),
                check_get_jec_var("bdt_score", jshift),
                check_get_jec_var("H2Msd", jshift),
                check_get_jec_var("H2PNetMass", jshift),
            ]
        if "bdt_score_vbf" in bdt_events:
            columns += [check_get_jec_var("bdt_score_vbf", jshift) for jshift in jshifts]
        if key in hh_vars.sig_keys + ["ttbar"]:
            for i in range(6):
                columns += [f"scale_weights_{i}"]
        if key == "ttbar":
            columns += [column for column in bdt_events.columns if "weight_ttbarSF" in column]
        if key in hh_vars.sig_keys + [
            "vhtobb",
            "zz",
            "novhhtobb",
            "tthtobb",
            "vjets",
            "nozzdiboson",
        ]:
            columns += [column for column in bdt_events.columns if "weight_TXbbSF" in column]
        if key in hh_vars.sig_keys:
            for i in range(n_pdf_weights):
                columns += [f"pdf_weights_{i}"]
            columns += [
                "lumiwgt",
                "xsecWeight",
                "genWeight",
                "kl",
                "k2v",
                "GenHiggsPt1",
                "GenHiggsEta1",
                "GenHiggsPhi1",
                "GenHiggsMass1",
                "GenHiggsPt2",
                "GenHiggsEta2",
                "GenHiggsPhi2",
                "GenHiggsMass2",
            ]
        if key != "data":
            columns += ["weight_triggerUp", "weight_triggerDown"] + pileup_ps_weights
        if args.fom_cache:
            # retain BDT *input features* so a cached (model-independent) frame can
            # be re-scored by any model without reloading raw data.  Our candidate
            # BDTs share the same feature set (glopart-v3 / v13), so one model's
            # feature list is representative.
            _feats = model_feature_names(args.bdt_model)
            if _feats:
                columns += [f for f in _feats if f in bdt_events.columns]
            if key == "ttbar":
                columns += [TTBAR_BDTSF_COL]
        columns = list(dict.fromkeys(columns))  # deduplicate while preserving order

        if control_plots:
            bdt_events = bdt_events.rename(
                columns={
                    "H1T32": "H1T32top",
                    "H2T32": "H2T32top",
                    "H1Pt/H2Pt": "H1Pt_H2Pt",
                    "H1AK4JetAway1dR": "H1dRAK4r",
                    "H2AK4JetAway2dR": "H2dRAK4r",
                    "H1AK4JetAway1mass": "H1AK4mass",
                    "H2AK4JetAway2mass": "H2AK4mass",
                },
            )
            events_dict_postprocess[key] = bdt_events
            columns_by_key[key] = columns
        else:
            # keep only columns actually present: systematic-weight columns
            # (scale/pdf/pileup/PS/trigger variations) are absent for a nominal
            # FOM run (load_systematics off) and aren't needed by the scan.
            _present = [c for c in columns if c in bdt_events.columns]
            events_dict_postprocess[key] = bdt_events[_present]

        # blind!!
        if key == "data":
            # get sideband estimate instead
            logger.info(f"Data cutflow in {mass_str} is taken from sideband estimate!")
            cutflow_dict[key][f"Bin VBF {mass_str}"] = get_nevents_data(
                bdt_events, mask_vbf, args.mass, mass_window
            )
            cutflow_dict[key][f"Bin 1 {mass_str}"] = get_nevents_data(
                bdt_events, mask_bin1, args.mass, mass_window
            )
            cutflow_dict[key][f"Bin 2 {mass_str}"] = get_nevents_data(
                bdt_events, mask_bin2, args.mass, mass_window
            )
            cutflow_dict[key][f"Bin 3 {mass_str}"] = get_nevents_data(
                bdt_events, mask_bin3, args.mass, mass_window
            )
    # end of loop over samples
    """
    if control_plots:
        make_control_plots(events_dict_postprocess, plot_dir, year, args.txbb)
        for key in events_dict_postprocess:
            events_dict_postprocess[key] = events_dict_postprocess[key][columns_by_key[key]]
    """

    """
    if "hh4b" in cutflow_dict:
        for cut in cutflow_dict["hh4b"]:
            cutflow[cut] = [
                cutflow_dict[key][cut].round(4) if cut in cutflow_dict[key] else -1.0
                for key in events_dict_postprocess
            ]

    logger.info(f"\nCutflow {cutflow}")
    """
    return events_dict_postprocess, cutflow


def get_nevents_data(events, cut, mass, mass_window):
    mw_size = mass_window[1] - mass_window[0]

    # get yield in left sideband
    cut_mass_0 = (events[mass] < mass_window[0]) & (events[mass] > (mass_window[0] - mw_size / 2))

    # get yield in right sideband
    cut_mass_1 = (events[mass] < mass_window[1] + mw_size / 2) & (events[mass] > mass_window[1])

    return np.sum((cut_mass_0 | cut_mass_1) & cut)


def get_nevents_signal(events, cut, mass, mass_window):
    cut_mass = (events[mass] >= mass_window[0]) & (events[mass] <= mass_window[1])

    # get yield in Higgs mass window
    return np.sum(events["weight"][cut & cut_mass])


def get_nevents_nosignal(events, cut, mass, mass_window):
    cut_mass = ((events[mass] >= 50) & (events[mass] <= mass_window[0])) | (
        (events[mass] >= mass_window[1]) & (events[mass] <= 200)
    )

    # get yield NOT in Higgs mass window
    return np.sum(events["weight"][cut & cut_mass])


def fom_classic(
    s, b, abcd=None  # noqa: ARG001
):  # abcd accepted+ignored (scan_fom always passes 3)
    return 2 * np.sqrt(b) / s if s > 0 and b > 0 else np.nan


def fom_asimov(s, b, abcd=None):  # abcd accepted+ignored (scan_fom always passes 3)  # noqa: ARG001
    # Median expected significance (Asimov): Z_A = sqrt(2[(s+b)ln(1+s/b) - s]).
    # Returned as 1/Z_A so scan_fom's argmin (lower=better) MAXIMIZES significance,
    # matching fom_classic's "lower=better" convention (and staying >0 for the filter).
    # Use only where s ~ b (e.g. ggF Bin-1, s/b ~ 0.3-0.6): there the classic
    # 2*sqrt(b)/s assumes s << b (Poisson unc ~ sqrt(b)) and is ~5-12% optimistic.
    # For s << b (VBF s/b~0.01, ggF Bin-2/3 s/b~0.03-0.08) Z_A -> s/sqrt(b), so 2*sqrt(b)/s
    # is equivalent (<2% diff) and fom_classic is kept there.
    if s > 0 and b > 0:
        za = np.sqrt(2 * ((s + b) * np.log1p(s / b) - s))
        return 1.0 / za if za > 0 else np.nan
    return np.nan


def fom_update(s, b, abcd=None):
    if abcd is None:
        return fom_classic(s, b)
    return (
        2 * np.sqrt(b + b * b * (1 / abcd[1] + 1 / abcd[2] + 1 / abcd[3])) / s
        if s > 0 and b > 0
        else np.nan
    )


def scan_fom(
    method: str,
    events_combined: pd.DataFrame,
    get_cut: Callable,
    get_anti_cut: Callable,
    xbb_cuts: np.ArrayLike,
    bdt_cuts: np.ArrayLike,
    mass_window: list[float],
    plot_dir: str,
    plot_name: str,
    bg_keys: list[str],
    sig_keys: list[str],
    fom: Callable,
    mass: str = "H2Msd",
):
    """Generic FoM scan for given region, defined in the ``get_cut`` function."""
    h_sb = hist.Hist(
        hist.axis.Variable(list(bdt_cuts) + [1.0], name="bdt_cut"),
        hist.axis.Variable(list(xbb_cuts) + [1.0], name="xbb_cut"),
    )

    h_b = hist.Hist(
        hist.axis.Variable(list(bdt_cuts) + [1.0], name="bdt_cut"),
        hist.axis.Variable(list(xbb_cuts) + [1.0], name="xbb_cut"),
    )

    h_b_unc = hist.Hist(
        hist.axis.Variable(list(bdt_cuts) + [1.0], name="bdt_cut"),
        hist.axis.Variable(list(xbb_cuts) + [1.0], name="xbb_cut"),
    )

    h_sideband = hist.Hist(
        hist.axis.Variable(list(bdt_cuts) + [1.0], name="bdt_cut"),
        hist.axis.Variable(list(xbb_cuts) + [1.0], name="xbb_cut"),
    )

    print(f"Scanning {fom} with {method}")
    all_s = []
    all_b = []
    all_b_unc = []
    all_sideband_events = []
    all_xbb_cuts = []
    all_bdt_cuts = []
    all_fom = []
    for xbb_cut in xbb_cuts:
        for bdt_cut in bdt_cuts:
            if method == "abcd":
                nevents_sig, nevents_bkg, nevents_abcd = abcd(
                    events_combined,
                    get_cut,
                    get_anti_cut,
                    xbb_cut,
                    bdt_cut,
                    mass,
                    mass_window,
                    bg_keys,
                    sig_keys,
                )
            else:
                nevents_sig, nevents_bkg = sideband(
                    events_combined, get_cut, xbb_cut, bdt_cut, mass, mass_window, sig_keys
                )
                nevents_abcd = None

            # number of events in data in sideband
            cut = get_cut(events_combined["data"], xbb_cut, bdt_cut)
            nevents_sideband = get_nevents_nosignal(events_combined["data"], cut, mass, mass_window)

            figure_of_merit = fom(nevents_sig, nevents_bkg, nevents_abcd)

            # if nevents_sig > 0.5 and nevents_bkg >= 2 and nevents_sideband >= 12:
            # save all cuts for finetuning constraint after
            h_sb.fill(bdt_cut, xbb_cut, weight=figure_of_merit)
            h_b.fill(bdt_cut, xbb_cut, weight=nevents_bkg)
            h_b_unc.fill(bdt_cut, xbb_cut, weight=np.sqrt(nevents_bkg))
            h_sideband.fill(bdt_cut, xbb_cut, weight=nevents_sideband)
            all_b.append(nevents_bkg)
            all_b_unc.append(np.sqrt(nevents_bkg))
            all_s.append(nevents_sig)
            all_sideband_events.append(nevents_sideband)
            all_xbb_cuts.append(xbb_cut)
            all_bdt_cuts.append(bdt_cut)
            all_fom.append(figure_of_merit)

    all_fom = np.array(all_fom)
    all_b = np.array(all_b)
    all_b_unc = np.array(all_b_unc)
    all_s = np.array(all_s)
    all_sideband_events = np.array(all_sideband_events)
    all_xbb_cuts = np.array(all_xbb_cuts)
    all_bdt_cuts = np.array(all_bdt_cuts)

    # save all arrays to plot_dir
    name = f"{plot_name}_{args.method}_mass{mass_window[0]}-{mass_window[1]}"
    print(f"Saving FOM scan: {plot_dir}/{name}_fom_arrays \n")
    np.savez(
        f"{plot_dir}/{name}_fom_arrays.npz",
        all_fom=all_fom,
        all_b=all_b,
        all_b_unc=all_b_unc,
        all_s=all_s,
        all_sideband_events=all_sideband_events,
        all_xbb_cuts=all_xbb_cuts,
        all_bdt_cuts=all_bdt_cuts,
    )

    # plot fom scan
    print(f"Plotting FOM scan: {plot_dir}/{name} \n")
    plotting.plot_fom(h_sb, plot_dir, name=name, fontsize=2.0)
    plotting.plot_fom(h_b, plot_dir, name=f"{name}_bkg", fontsize=2.0)
    plotting.plot_fom(h_b_unc, plot_dir, name=f"{name}_bkgunc", fontsize=2.0)
    plotting.plot_fom(h_sideband, plot_dir, name=f"{name}_sideband", fontsize=2.0)

    # Optimal working point = argmin(FOM).  Returned so subsequent (nested) scans
    # can veto at this cut, not a fixed anchor.
    #
    # BASELINE (default): no reliability filter -- argmin over all finite, positive
    # FOM points, matching the previous by-eye-off-the-heatmap procedure.  NOTE this
    # can land on a near-empty ABCD bin (b->0, few sideband events) whose FOM is a
    # statistical fluke (this is the origin of the spuriously-low "82.8" VBF value).
    # Opt into --fom-reliability-filter to require enough sideband data + non-degenerate
    # background (sideband>=12 & b>0.5): region-agnostic (no s cut, so VBF's tiny s is
    # kept), rejecting those flukes.
    finite = np.isfinite(all_fom) & (all_fom > 0)
    if args.fom_reliability_filter:
        valid = finite & (all_sideband_events >= 12) & (all_b > 0.5)
        if valid.sum() == 0:
            valid = finite & (all_b > 0)
    else:
        valid = finite
    idx = np.where(valid)[0]
    if len(idx):
        iopt = idx[np.argmin(all_fom[idx])]
    else:
        # no finite/valid FOM point (e.g. empty selection or all-NaN) -> argmin would
        # silently return an arbitrary corner; warn so the bad WP isn't taken as real.
        iopt = int(np.argmin(all_fom))
        logger.warning(
            f"[{plot_name}] no valid FOM points under the filter; "
            f"falling back to an arbitrary WP (idx {iopt}) -- check the inputs."
        )
    xbb_opt, bdt_opt = float(all_xbb_cuts[iopt]), float(all_bdt_cuts[iopt])
    print(
        f"  [{plot_name}] optimal WP: TXbb>{xbb_opt:.4f}, BDT>{bdt_opt:.4f} "
        f"(FOM={all_fom[iopt]:.4f}, s={all_s[iopt]:.3f}, b={all_b[iopt]:.3f})\n"
    )
    return xbb_opt, bdt_opt


def get_anti_cuts(args, region: str):
    # Default FOM anti (ABCD "C/D") region: low TXbb, low BDT — QCD-pure, well-separated
    # from the SR. With --fom-fail-match the TXbb part instead MATCHES the datacard QCD CR
    # band [fail_txbb_floor, txbb_wps[1]) so the FOM b-estimate sees the same fail band as
    # the fit. The BDT anti-cut stays low (ABCD orthogonality requirement, not matched).
    def _anti_xbb(events):
        if getattr(args, "fom_fail_match", False):
            return (events["H2TXbb"] >= args.fail_txbb_floor) & (
                events["H2TXbb"] < args.txbb_wps[1]
            )
        return events["H2TXbb"] < 0.8 if args.txbb == "pnet-legacy" else events["H2TXbb"] < 0.3

    def anti_cut_vbf(events):
        return _anti_xbb(events) & (events["bdt_score_vbf"] < 0.6)

    def anti_cut_ggf(events):
        return _anti_xbb(events) & (events["bdt_score"] < 0.6)

    if region == "vbf":
        return anti_cut_vbf
    else:
        return anti_cut_ggf


def get_cuts(args, region: str):
    xbb_cut_bin1 = args.txbb_wps[0]
    bdt_cut_bin1 = args.bdt_wps[0]

    def _veto_box(events, txbb_wp, bdt_wp, bdt_col):
        """A (TXbb, BDT) box used as a veto of a higher-priority category.
        A negative WP means 'unspecified' (not yet resolved to a prior bin's
        optimum) -> no veto (all-False), so an un-run prior scan never vetoes
        everything."""
        if txbb_wp is None or bdt_wp is None or txbb_wp < 0 or bdt_wp < 0:
            return np.zeros(len(events), dtype=bool)
        return (events["H2TXbb"] > txbb_wp) & (events[bdt_col] > bdt_wp)

    # VBF region
    def get_cut_vbf(events, xbb_cut, bdt_cut):
        cut_xbb = events["H2TXbb"] > xbb_cut
        cut_bdt = events["bdt_score_vbf"] > bdt_cut
        return cut_xbb & cut_bdt

    def get_cut_novbf(events, xbb_cut, bdt_cut):  # noqa: ARG001
        return np.zeros(len(events), dtype=bool)

    # VBF with bin1 veto (bin1 box from txbb_wps[0]/bdt_wps[0], or its scan optimum)
    def get_cut_vbf_vetobin1(events, xbb_cut, bdt_cut):
        cut_bin1 = _veto_box(events, xbb_cut_bin1, bdt_cut_bin1, "bdt_score")
        cut_xbb = events["H2TXbb"] > xbb_cut
        cut_bdt = events["bdt_score_vbf"] > bdt_cut
        return cut_xbb & cut_bdt & (~cut_bin1)

    # bin 1 with VBF region veto
    def get_cut_bin1_vetovbf(events, xbb_cut, bdt_cut):
        vbf_cut = _veto_box(events, args.vbf_txbb_wp, args.vbf_bdt_wp, "bdt_score_vbf")
        cut_xbb = events["H2TXbb"] > xbb_cut
        cut_bdt = events["bdt_score"] > bdt_cut
        return cut_xbb & cut_bdt & (~vbf_cut)

    # bin 1 region
    def get_cut_bin1(events, xbb_cut, bdt_cut):
        cut_xbb = events["H2TXbb"] > xbb_cut
        cut_bdt = events["bdt_score"] > bdt_cut
        return cut_xbb & cut_bdt

    def _corner(events):
        # low-TXbb low-BDT corner below bin1 (excluded from bin2); if the bin1 WP
        # is unspecified (-1), there is no corner to exclude.
        if xbb_cut_bin1 is None or bdt_cut_bin1 is None or xbb_cut_bin1 < 0 or bdt_cut_bin1 < 0:
            return np.zeros(len(events), dtype=bool)
        return (events["H2TXbb"] < xbb_cut_bin1) & (events["bdt_score"] < bdt_cut_bin1)

    # bin 2 with VBF region veto (bin1 + VBF boxes = their scan optima or pins)
    def get_cut_bin2_vetovbf(events, xbb_cut, bdt_cut):
        vbf_cut = _veto_box(events, args.vbf_txbb_wp, args.vbf_bdt_wp, "bdt_score_vbf")
        cut_bin1 = _veto_box(events, xbb_cut_bin1, bdt_cut_bin1, "bdt_score")
        return (
            (events["H2TXbb"] > xbb_cut)
            & (events["bdt_score"] > bdt_cut)
            & ~cut_bin1
            & ~_corner(events)
            & ~vbf_cut
        )

    # bin 2 without VBF region veto
    def get_cut_bin2(events, xbb_cut, bdt_cut):
        cut_bin1 = _veto_box(events, xbb_cut_bin1, bdt_cut_bin1, "bdt_score")
        return (
            (events["H2TXbb"] > xbb_cut)
            & (events["bdt_score"] > bdt_cut)
            & ~cut_bin1
            & ~_corner(events)
        )

    # bin 3 (pinned catch-all): TXbb>band & bdt>floor, minus bin1, bin2, VBF -- mirrors the
    # sequential category assignment in postprocess_run3 (bin3 has NO corner veto). Used only
    # for the opt-in --fom-scan-bin3 point-eval; never scanned, never alters resolved WPs.
    def get_cut_bin3(events, xbb_cut, bdt_cut):
        cut_bin1 = _veto_box(events, xbb_cut_bin1, bdt_cut_bin1, "bdt_score")
        bin2_fn = get_cut_bin2_vetovbf if args.vbf else get_cut_bin2
        cut_bin2 = bin2_fn(events, args.txbb_wps[1], args.bdt_wps[1])
        vbf_cut = (
            _veto_box(events, args.vbf_txbb_wp, args.vbf_bdt_wp, "bdt_score_vbf")
            if args.vbf
            else np.zeros(len(events), dtype=bool)
        )
        return (
            (events["H2TXbb"] > xbb_cut)
            & (events["bdt_score"] > bdt_cut)
            & ~cut_bin1
            & ~cut_bin2
            & ~vbf_cut
        )

    if region == "vbf":
        if args.vbf and args.vbf_priority:
            return get_cut_vbf
        elif args.vbf and not args.vbf_priority:
            return get_cut_vbf_vetobin1
        else:
            # if no VBF region, set all events to "fail VBF"
            return get_cut_novbf
    elif region == "bin1":
        return get_cut_bin1_vetovbf if (args.vbf and args.vbf_priority) else get_cut_bin1
    elif region == "bin2":
        return get_cut_bin2_vetovbf if args.vbf else get_cut_bin2
    elif region == "bin3":
        return get_cut_bin3
    else:
        raise ValueError("Invalid region")


def make_control_plots(events_dict, plot_dir, year, txbb_version):

    if txbb_version == "pnet-legacy":
        txbb_label = "PNet Legacy"
    elif txbb_version == "pnet-v12":
        txbb_label = "PNet 103X"
    elif txbb_version == "glopart-v2":
        txbb_label = "GloParTv2"
    elif txbb_version == "glopart-v3":
        txbb_label = "GloParTv3"
    else:
        txbb_label = txbb_version

    control_plot_vars = [
        ShapeVar(var="bdt_score", label=r"BDT score ggF", bins=[30, 0, 1], blind_window=[0.8, 1.0]),
        ShapeVar(
            var="bdt_score_vbf", label=r"BDT score VBF", bins=[30, 0, 1], blind_window=[0.8, 1.0]
        ),
        ShapeVar(var="H1Msd", label=r"$m_{SD}^{1}$ (GeV)", bins=[30, 0, 300]),
        ShapeVar(var="H2Msd", label=r"$m_{SD}^{2}$ (GeV)", bins=[30, 0, 300]),
        ShapeVar(var="H1TXbb", label=r"Xbb$^{1}$ " + txbb_label, bins=[30, 0, 1]),
        ShapeVar(var="H1DiscTXbb", label=r"Discretized Xbb$^{1}$ " + txbb_label, bins=[6, 1, 7]),
        ShapeVar(var="H2TXbb", label=r"Xbb$^{2}$ " + txbb_label, bins=[30, 0, 1]),
        ShapeVar(var="H2DiscTXbb", label=r"Discretized Xbb$^{2}$ " + txbb_label, bins=[6, 1, 7]),
        ShapeVar(var="H1PNetMass", label=r"$m_{reg}^{1}$ (GeV) " + txbb_label, bins=[30, 0, 300]),
        ShapeVar(var="H2PNetMass", label=r"$m_{reg}^{2}$ (GeV) " + txbb_label, bins=[30, 0, 300]),
        ShapeVar(var="HHPt", label=r"HH $p_{T}$ (GeV)", bins=[30, 0, 4000]),
        ShapeVar(var="HHeta", label=r"HH $\eta$", bins=[30, -5, 5]),
        ShapeVar(var="HHmass", label=r"HH mass (GeV)", bins=[30, 0, 1500]),
        ShapeVar(var="MET", label=r"MET (GeV)", bins=[30, 0, 600]),
        ShapeVar(var="H1T32top", label=r"$\tau_{32}^{1}$", bins=[30, 0, 1]),
        ShapeVar(var="H2T32top", label=r"$\tau_{32}^{2}$", bins=[30, 0, 1]),
        ShapeVar(var="H1Pt", label=r"H $p_{T}^{1}$ (GeV)", bins=[30, 200, 1000]),
        ShapeVar(var="H2Pt", label=r"H $p_{T}^{2}$ (GeV)", bins=[30, 200, 1000]),
        ShapeVar(var="H1eta", label=r"H $\eta^{1}$", bins=[30, -4, 4]),
        ShapeVar(var="H1Pt_HHmass", label=r"H$^1$ $p_{T}/mass$", bins=[30, 0, 1]),
        ShapeVar(var="H2Pt_HHmass", label=r"H$^2$ $p_{T}/mass$", bins=[30, 0, 0.7]),
        ShapeVar(var="H1Pt_H2Pt", label=r"H$^1$/H$^2$ $p_{T}$ (GeV)", bins=[30, 0.5, 1]),
        ShapeVar(var="VBFjjMass", label=r"VBF jj mass (GeV)", bins=[30, 0.0, 1000]),
        ShapeVar(var="VBFjjDeltaEta", label=r"VBF jj $\Delta \eta$", bins=[30, 0, 5]),
        ShapeVar(var="H1dRAK4r", label=r"$\Delta R$(H1,J1)", bins=[30, 0, 5]),
        ShapeVar(var="H2dRAK4r", label=r"$\Delta R$(H2,J2)", bins=[30, 0, 5]),
        ShapeVar(var="H1AK4mass", label=r"(H1 + J1) mass (GeV)", bins=[30, 80, 600]),
        ShapeVar(var="H2AK4mass", label=r"(H2 + J2) mass (GeV)", bins=[30, 80, 600]),
        # these are not used for BDT
        ShapeVar(var="H1Msd", label=r"$m_{SD}^{1}$ (GeV)", bins=[40, 0, 300]),
        ShapeVar(var="H2Msd", label=r"$m_{SD}^{2}$ (GeV)", bins=[30, 0, 300]),
        ShapeVar(var="H1QCDb", label=r"QCDb$^{2}$", bins=[30, 0, 1]),
        ShapeVar(var="H1QCDbb", label=r"QCDbb$^{2}$", bins=[30, 0, 1]),
        ShapeVar(var="H1QCDothers", label=r"QCDothers$^{1}$", bins=[30, 0, 1]),
    ]

    (plot_dir / f"control/{year}").mkdir(exist_ok=True, parents=True)

    # Find the normalization needed to reweight QCD
    qcd_norm = 1.0
    available_keys = set(events_dict.keys())
    control_sig_keys = [k for k in ["hh4b", "vbfhh4b", "vbfhh4b-k2v0"] if k in available_keys]
    control_bg_keys = [k for k in bg_keys if k in available_keys]

    hists = {}
    for i, shape_var in enumerate(control_plot_vars):
        if shape_var.var not in hists:
            hists[shape_var.var] = singleVarHist(
                events_dict,
                shape_var,
                weight_key="weight",
            )

            qcd_norm_tmp = plotting.ratioHistPlot(
                hists[shape_var.var],
                year,
                control_sig_keys,
                control_bg_keys,
                name=f"{plot_dir}/control/{year}/{shape_var.var}",
                show=False,
                log=True,
                plot_significance=False,
                significance_dir=shape_var.significance_dir,
                ratio_ylims=[0.2, 1.8],
                bg_err_mcstat=True,
                reweight_qcd=True,
                qcd_norm=qcd_norm if i != 0 else None,
            )

            # pick the normalization weight chosen for the first variable
            qcd_norm = qcd_norm_tmp


def sideband(events_dict, get_cut, txbb_cut, bdt_cut, mass, mass_window, sig_keys):
    nevents_bkg = get_nevents_data(
        events_dict["data"],
        get_cut(events_dict["data"], txbb_cut, bdt_cut),
        mass,
        mass_window,
    )
    nevents_sig = 0
    for sig_key in sig_keys:
        nevents_sig += get_nevents_signal(
            events_dict[sig_key],
            get_cut(events_dict[sig_key], txbb_cut, bdt_cut),
            mass,
            mass_window,
        )
    return nevents_sig, nevents_bkg


def abcd(
    events_dict,
    get_cut,
    get_anti_cut,
    txbb_cut,
    bdt_cut,
    mass,
    mass_window,
    bg_keys_all,
    sig_keys,
):
    available_keys = set(events_dict.keys())
    bg_keys = [k for k in bg_keys_all if k in available_keys]
    if "qcd" in bg_keys:
        bg_keys.remove("qcd")
    sig_keys = [k for k in sig_keys if k in available_keys]

    dicts = {"data": [], **{key: [] for key in bg_keys}}

    s = 0
    for key in sig_keys + ["data"] + bg_keys:
        if key not in events_dict:
            continue
        events = events_dict[key]
        cut = get_cut(events, txbb_cut, bdt_cut)

        if key in sig_keys:
            s += get_nevents_signal(events, cut, mass, mass_window)
            continue

        # region A
        if key == "data":
            dicts[key].append(0)
        else:
            dicts[key].append(get_nevents_signal(events, cut, mass, mass_window))

        # region B
        dicts[key].append(get_nevents_nosignal(events, cut, mass, mass_window))

        cut = get_anti_cut(events)

        # region C
        dicts[key].append(get_nevents_signal(events, cut, mass, mass_window))
        # region D
        dicts[key].append(get_nevents_nosignal(events, cut, mass, mass_window))

    # other backgrounds (bg_tots[0] is in region A)
    bg_tots = np.sum([dicts[key] for key in bg_keys], axis=0)
    # subtract other backgrounds
    dmt = np.array(dicts["data"]) - bg_tots
    # A = B * C / D
    bqcd = dmt[1] * dmt[2] / dmt[3]

    background = bqcd + bg_tots[0] if bg_keys else bqcd
    return s, background, dmt


def _compute_all_hist_samples(
    sample_keys: list[str],
    sig_keys: list[str],
    weight_shifts: dict,
) -> list[str]:
    """Pre-compute all histogram sample names including weight-shift variations.

    Used for per-sample template generation so all calls share the same StrCategory
    axis, enabling histogram accumulation via addition.
    """
    hist_samples = list(sample_keys)
    for shift in ["down", "up"]:
        for sig_key in sig_keys:
            hist_samples.append(f"{sig_key}_txbb_{shift}")
        for wshift, wsyst in weight_shifts.items():
            for wsample in wsyst.samples:
                if wsample in sample_keys:
                    hist_samples.append(f"{wsample}_{wshift}_{shift}")
    return hist_samples


EVENTLIST_BASE_COLUMNS = [
    "event",
    "bdt_score",
    "bdt_score_vbf",
    "H2TXbb",
    "H2Msd",
    "run",
    "Category",
    "H2PNetMass",
    "luminosityBlock",
]


def _decode_coupling_value(value: str) -> float:
    if value.startswith("m"):
        sign = -1.0
        value = value[1:]
    else:
        sign = 1.0
    return sign * float(value.replace("p", "."))


def _parse_signal_couplings(sample_key: str) -> tuple[float, float]:
    if sample_key.startswith("hh4b"):
        if "-kl" in sample_key:
            return _decode_coupling_value(sample_key.split("-kl", 1)[1]), 1.0
        return 1.0, 1.0

    if sample_key.startswith("vbfhh4b"):
        kl = 1.0
        k2v = 1.0
        for token in sample_key.split("-")[1:]:
            if token.startswith("k2v"):
                k2v = _decode_coupling_value(token.removeprefix("k2v"))
            elif token.startswith("kl"):
                kl = _decode_coupling_value(token.removeprefix("kl"))
        return kl, k2v

    raise ValueError(f"Unsupported signal key for coupling parsing: {sample_key}")


def _get_column_array(events: pd.DataFrame, column: str) -> np.ndarray | None:
    for key in (column, (column, 0)):
        if key in events.columns:
            return np.asarray(events[key]).reshape(-1)
    return None


def _get_indexed_column_array(events: pd.DataFrame, column: str, index: int) -> np.ndarray | None:
    for key in ((column, index), f"{column}{index + 1}"):
        if key in events.columns:
            return np.asarray(events[key]).reshape(-1)
    return None


def _add_ordered_gen_higgs_columns(event_list: pd.DataFrame, tree_df: pd.DataFrame) -> None:
    gen_higgs = {}
    for kin in ["Pt", "Eta", "Phi", "Mass"]:
        for idx in [0, 1]:
            values = _get_indexed_column_array(tree_df, f"GenHiggs{kin}", idx)
            if values is None:
                return
            gen_higgs[f"GenHiggs{kin}{idx + 1}"] = values

    higgs1_leads = gen_higgs["GenHiggsPt1"] >= gen_higgs["GenHiggsPt2"]
    ordered_columns = {}
    for kin, first, second in [
        ("pt", "GenHiggsPt1", "GenHiggsPt2"),
        ("eta", "GenHiggsEta1", "GenHiggsEta2"),
        ("phi", "GenHiggsPhi1", "GenHiggsPhi2"),
        ("m", "GenHiggsMass1", "GenHiggsMass2"),
    ]:
        first_values = gen_higgs[first]
        second_values = gen_higgs[second]
        ordered_columns[f"genp_H1_FC_{kin}"] = np.where(higgs1_leads, first_values, second_values)
        ordered_columns[f"genp_H2_FC_{kin}"] = np.where(higgs1_leads, second_values, first_values)

    for column in [
        "genp_H1_FC_pt",
        "genp_H1_FC_eta",
        "genp_H1_FC_phi",
        "genp_H1_FC_m",
        "genp_H2_FC_pt",
        "genp_H2_FC_eta",
        "genp_H2_FC_phi",
        "genp_H2_FC_m",
    ]:
        event_list[column] = ordered_columns[column]


def _build_event_list_frame(tree_df: pd.DataFrame, *, key: str) -> pd.DataFrame:
    event_list = tree_df[EVENTLIST_BASE_COLUMNS].copy()
    categories = tree_df["Category"].to_numpy()
    event_list["ggf_category"] = np.where(np.isin(categories, [1, 2, 3]), categories, 0)
    event_list["VBF_CATEGORY"] = categories == 0

    if key in hh_vars.sig_keys:
        for column in ["lumiwgt", "xsecWeight", "genWeight", "kl", "k2v"]:
            if column in tree_df.columns:
                event_list[column] = tree_df[column].to_numpy()
        _add_ordered_gen_higgs_columns(event_list, tree_df)
        for idx in [0, 1]:
            values = _get_indexed_column_array(tree_df, "GenHiggsMass", idx)
            if values is not None:
                event_list[f"GenHiggsMass{idx + 1}"] = values
    return event_list


def _get_mass_windows(args) -> tuple[dict, dict]:
    """Return FoM and blinding windows for the chosen mass variable and tagger."""
    fom = {"H2Msd": [110, 140]}
    blind = {"H2Msd": [110, 140]}
    pnet_windows = {
        "pnet-legacy": (105, 150, 110, 140),
        "pnet-v12": (120, 150, 120, 150),
        "glopart-v2": (110, 155, 110, 140),
        "glopart-v3": (110, 155, 110, 140),
    }
    if args.txbb in pnet_windows:
        fl, fh, bl, bh = pnet_windows[args.txbb]
        fom["H2PNetMass"] = [fl, fh]
        blind["H2PNetMass"] = [bl, bh]
    return fom, blind


def _setup_shape_var(args, blind_window_by_mass: dict) -> ShapeVar:
    """Build the ShapeVar used for template fitting."""
    n_mass_bins = int((200 - 60) / args.mass_bins)
    return ShapeVar(
        args.mass,
        label_by_mass[args.mass],
        [n_mass_bins, 60, 200],
        reg=True,
        blind_window=blind_window_by_mass[args.mass],
    )


def _load_samples(args, plot_dir: Path, mass_window) -> tuple[dict, dict]:
    """Load and process per-year parquet samples; return (events_dict, cutflows)."""
    try:
        bdt_training_keys = get_bdt_training_keys(args.bdt_model)
    except FileNotFoundError:
        print("File with training events is not available")
        bdt_training_keys = []

    events_dict: dict = {}
    cutflows: dict = {}
    _cache_model = None  # lazily-loaded xgb model for re-scoring slim cached years
    _cache_feats = None
    for year in args.years:
        print(f"\n{year}")
        # slim-cache key of this year (args.tag, or its own key when --vjets-stitch changes it)
        _cache_tag = fom_cache_tag(args, year)
        # build-only: load+cache each year then FREE it (no accumulation, no
        # combine/scan) -> a single command builds the whole shared cache with a
        # peak of one year's memory.  Safe even for the 187 GB 2024 data.
        if args.fom_cache_build_only:
            _keys = args.fom_cache_keys  # None -> all sample groups for the year
            # whole-year skip only when building the full year (no key chunking)
            if (
                _keys is None
                and not args.fom_cache_rebuild
                and fom_cache.exists(args.fom_cache_dir, _cache_tag, args.txbb, year)
            ):
                print(
                    f"{year}: slim cache already present, skipping (--fom-cache-rebuild to force)"
                )
                continue
            events, cutflow = load_process_run3_samples(
                args,
                year,
                bdt_training_keys,
                args.control_plots,
                plot_dir,
                mass_window,
                args.rerun_inference,
                only_keys=_keys,
            )
            # chunked builds merge into the same year dir; full builds overwrite
            n = fom_cache.save(
                events,
                cutflow,
                args.fom_cache_dir,
                _cache_tag,
                args.txbb,
                year,
                merge=_keys is not None,
            )
            _what = f"chunk {sorted(events.keys())}" if _keys is not None else "full year"
            print(f"{year}: cached {_what} -> {n} samples total in cache (model-independent)")
            del events, cutflow
            continue
        _use_cache = (
            args.fom_cache
            and not args.fom_cache_rebuild
            and fom_cache.exists(args.fom_cache_dir, _cache_tag, args.txbb, year)
        )
        if _use_cache:
            print(f"{year}: loading model-independent slim FOM cache")
            events, cutflow = fom_cache.load(args.fom_cache_dir, _cache_tag, args.txbb, year)
        else:
            events, cutflow = load_process_run3_samples(
                args,
                year,
                bdt_training_keys,
                args.control_plots,
                plot_dir,
                mass_window,
                args.rerun_inference,
            )
            if args.fom_cache:
                n = fom_cache.save(events, cutflow, args.fom_cache_dir, _cache_tag, args.txbb, year)
                print(f"{year}: wrote slim cache ({n} samples; scores dropped, model-independent)")
        # The slim cache stores the BDT *features* but not the model-specific score,
        # so (re)run THIS model's inference per event when caching is on (and re-evaluate the
        # ttbar BDT-shape SF with it).  This is the only per-model work; loading/building
        # each year happens once and is shared.
        if args.fom_cache:
            if _cache_model is None:
                _cache_model = xgb.XGBClassifier()
                _cache_model.load_model(
                    fname=f"{HH4B_DIR}/src/HH4b/boosted/bdt_trainings_run3/{args.bdt_model}/trained_bdt.model"
                )
                _cache_feats = model_feature_names(args.bdt_model)
                if _cache_feats is None:
                    # no metrics.json (e.g. TrainBDT models): take the training feature order from
                    # the BDT config, otherwise the whole cached frame (incl. non-feature columns
                    # such as the string `year`) would be passed to xgboost
                    _cache_feats = getattr(
                        importlib.import_module(
                            f".{args.bdt_config}", package="HH4b.boosted.bdt_trainings_run3"
                        ),
                        "FEATURES",
                        None,
                    )
                _nf = _cache_model.get_booster().num_features()
                if _cache_feats is None or len(_cache_feats) != _nf:
                    raise ValueError(
                        f"cannot determine the {_nf} input features of {args.bdt_model} for the "
                        f"FOM cache path (got {_cache_feats})"
                    )
            fom_cache_rescore(args, events, year, _cache_model, _cache_feats)
        events_dict[year] = events
        cutflows[year] = cutflow
        if getattr(args, "save_ntuples", False):
            # per-event inference ntuples (post reorder/presel/inference/categorization) so any
            # downstream ROC / mass / category plot reuses them without re-loading + re-inferring.
            ntup_dir = (
                Path(HH4B_DIR) / "src/HH4b/postprocessing/ntuples" / args.templates_tag / year
            )
            ntup_dir.mkdir(parents=True, exist_ok=True)
            for _k, _df in events.items():
                _df.to_parquet(ntup_dir / f"{_k}.parquet")
            print(f"{year}: saved {len(events)} inference ntuples -> {ntup_dir}")

    print("Loaded all years")
    return events_dict, cutflows


def _combine_years(
    args, events_dict: dict, processes: list, bg_keys_combined: list
) -> tuple[dict, dict, dict]:
    """Combine per-year DataFrames, scaling MC to the full luminosity of all years.

    Returns (events_combined, scaled_by, scaled_by_years).  When only one year
    is requested, scaled_by and scaled_by_years are empty dicts.
    """
    if len(args.years) == 1:
        # Shallow copy so per-sample deletion in the template loop does not affect
        # events_dict (needed by the event_list section below).
        return dict(events_dict[args.years[0]]), {}, {}

    # eras with their OWN native MC (2024 MC now produced; 2025 borrows 2024 MC).
    # A requested year listed here contributes its real events; any year NOT here
    # (e.g. 2025 without --split-shared-mc) has the available MC lumi-scaled up to cover it.
    mc_eras = ["2022", "2022EE", "2023", "2023BPix", "2024"]
    # TEMPORARY(mc-sharing) -- delete once 2025 has MC of its own.
    # With --split-shared-mc, 2025 carries the ORTHOGONAL half of the 2024 MC (parity
    # half-1, already lumi-normalized to 2025 in the year loop; 2024 keeps half-0).  That
    # makes 2025 a native-like year, so list it here: combine then concatenates it at
    # scale 1.0 -- keeping the 2024/2025 MC-stat decorrelated -- instead of lumi-inflating
    # 2022-2024 to cover 2025 (which would non-orthogonally reuse 2024's own half and
    # over-credit the signal).  Harmless if 2025 isn't requested (filtered by args.years).
    if getattr(args, "split_shared_mc", False):
        mc_eras = mc_eras + ["2025"]
    available = [y for y in mc_eras if y in args.years]
    missing = [y for y in args.years if y not in mc_eras]
    if missing:
        print(f"WARNING: no native MC for {missing}; scaling MC from {available} to full lumi")
    else:
        print(f"Using native MC from {available} (full requested lumi, no scale-up)")
    scaled_by_years: dict = dict.fromkeys(
        ["ttbar", "novhhtobb", "vhtobb", "tthtobb", "zz", "nozzdiboson", "vjets", "qcd"], available
    )
    for sig_key in args.sig_keys:
        scaled_by_years[sig_key] = available

    events_combined, scaled_by = combine_run3_samples(
        events_dict,
        processes,
        bg_keys=bg_keys_combined,
        scale_processes=scaled_by_years,
        years_run3=args.years,
    )
    print("Combined years")
    return events_combined, scaled_by, scaled_by_years


def _build_combined_cutflow(
    args,
    events_combined: dict,
    cutflows: dict,
    scaled_by: dict,
    scaled_by_years: dict,
    mass_window,
    bg_keys: list,
) -> pd.DataFrame | None:
    """Compute the combined cutflow table across all years; return None if no years."""
    if not args.years:
        return None

    cutflow_combined = pd.DataFrame(index=list(events_combined.keys()))

    s_bin1, b_bin1, _ = abcd(
        events_combined,
        get_cuts(args, "bin1"),
        get_anti_cuts(args, "bin1"),
        args.txbb_wps[0],
        args.bdt_wps[0],
        args.mass,
        mass_window,
        bg_keys,
        ["hh4b"],
    )
    _s_binVBF, b_binVBF, _ = abcd(
        events_combined,
        get_cuts(args, "vbf"),
        get_anti_cuts(args, "vbf"),
        args.txbb_wps[0],
        args.bdt_wps[0],
        args.mass,
        mass_window,
        bg_keys,
        ["hh4b"],
    )

    year_0 = "2022EE" if "2022EE" in args.years else args.years[0]
    samples = list(events_combined.keys())
    for cut in cutflows[year_0]:
        yield_b = 0
        for s in samples:
            if s in scaled_by:
                cutflow_sample = 0.0
                for year in args.years:
                    if (
                        cut in cutflows[year]
                        and s in cutflows[year][cut].index
                        and year in scaled_by_years.get(s, [])
                    ):
                        cutflow_sample += cutflows[year][cut].loc[s]
                cutflow_sample *= scaled_by[s]
                print(f"Scaling combined cutflow for {s} by {scaled_by[s]}")
            else:
                cutflow_sample = np.sum(
                    [
                        (
                            cutflows[year][cut].loc[s]
                            if cut in cutflows[year] and s in cutflows[year][cut].index
                            else 0.0
                        )
                        for year in args.years
                    ]
                )
            if s == "data":
                yield_b = cutflow_sample
            cutflow_combined.loc[s, cut] = f"{cutflow_sample:.4f}"

        if "VBF [" in cut:
            cutflow_combined.loc["B ABCD", cut] = f"{b_binVBF:.4f}"
        if "Bin 1 [" in cut and yield_b > 0:
            cutflow_combined.loc["B ABCD", cut] = f"{b_bin1:.3f}"
            cutflow_combined.loc["S/B ABCD", cut] = f"{s_bin1/b_bin1:.3f}"

    print(f"\n Combined cutflow TXbb:{args.txbb_wps} BDT: {args.bdt_wps}")
    print(cutflow_combined)
    return cutflow_combined


def _run_fom_scans(args, events_combined: dict, mass_window, plot_dir: Path, bg_keys: list) -> None:
    """Run figure-of-merit scans if requested."""
    if not args.fom_scan:
        return

    # Nested/sequential optimisation.  Priority order (ggF Bin1 highest, i.e.
    # --no-vbf-priority):  ggF Bin1 -> VBF -> ggF Bin2 ; Bin3 inherits Bin2.
    # Each category vetoes the PRIOR ones at their *scan optimum*: a WP left at
    # its default (-1) is filled with the just-scanned argmin so the next scan
    # vetoes at the real cut, not a fixed anchor.  A pinned WP (>=0) is kept.
    def _resolve(cur, opt):
        return opt if (cur is None or cur < 0) else cur

    # --fom-fast: vectorized nested scan (same math as the serial blocks below, but
    # O(N_events+N_grid) and skipping pinned bins).  It mutates args.txbb_wps/bdt_wps/
    # vbf_* in place exactly like the serial path, so the rest of postprocess is
    # unchanged.  VALIDATE with fom_fast.validate_against_serial before trusting.
    if (args.fom_bin1_bdt_min != 0.9 or args.fom_vbf_bdt_min != 0.9) and not args.fom_fast:
        raise NotImplementedError(
            "--fom-bin1-bdt-min / --fom-vbf-bdt-min are implemented in --fom-fast only"
        )
    if args.fom_fast:
        from HH4b.postprocessing import fom_fast  # noqa: PLC0415

        summary = fom_fast.run_nested_fom_fast(
            args,
            events_combined,
            get_cuts,
            get_anti_cuts,
            mass_window,
            bg_keys,
            plot_dir=str(plot_dir),
        )
        print(f"[fom-fast] nested scan summary: {summary}")
        print(
            f"  => resolved WPs: Bin1 TXbb>{args.txbb_wps[0]}, BDT>{args.bdt_wps[0]} | "
            f"VBF TXbb>{args.vbf_txbb_wp}, BDT>{args.vbf_bdt_wp} | "
            f"Bin2 TXbb>{args.txbb_wps[1]}, BDT>{args.bdt_wps[1]}"
        )

    # 1) ggF Bin 1 — top priority, no veto (with --no-vbf-priority)
    if args.fom_scan_bin1 and not args.fom_fast:
        print("Scanning Bin 1 (top priority, no veto)")
        xbb, bdt = scan_fom(
            args.method,
            events_combined,
            get_cuts(args, "bin1"),
            get_anti_cuts(args, "bin1"),
            np.arange(0.9, 0.999, 0.0025),
            np.arange(0.9, 0.999, 0.0025),
            mass_window,
            plot_dir,
            "fom_bin1",
            # Bin-1 is the only region where s ~ b (s/b ~ 0.3-0.6), so the classic
            # 2*sqrt(b)/s is ~5-12% optimistic; opt into the Asimov Z_A objective here.
            fom=fom_asimov if args.fom_bin1_asimov else fom_classic,
            bg_keys=bg_keys,
            sig_keys=args.fom_ggf_samples,
            mass=args.mass,
        )
        args.txbb_wps[0] = _resolve(args.txbb_wps[0], xbb)
        args.bdt_wps[0] = _resolve(args.bdt_wps[0], bdt)
        print(f"  => Bin 1 veto WP: TXbb>{args.txbb_wps[0]:.4f}, BDT>{args.bdt_wps[0]:.4f}")

    # 2) VBF — vetoes Bin 1 at its resolved WP
    if args.fom_scan_vbf and args.vbf and not args.fom_fast:
        if args.vbf_priority:
            print("Scanning VBF WPs (VBF priority)")
        else:
            print(f"Scanning VBF, vetoing Bin1 (TXbb>{args.txbb_wps[0]}, BDT>{args.bdt_wps[0]})")
        print(f"Using bg keys {bg_keys}")
        xbb, bdt = scan_fom(
            args.method,
            events_combined,
            get_cuts(args, "vbf"),
            get_anti_cuts(args, "vbf"),
            np.arange(
                max(0.8, args.txbb_wps[1]) if args.fom_vbf_floor_at_band else 0.8, 0.999, 0.0025
            ),  # opt-in: floor VBF TXbb at the band
            np.arange(0.9, 0.999, 0.0025),
            mass_window,
            plot_dir,
            "fom_vbf",
            bg_keys=bg_keys,
            sig_keys=args.fom_vbf_samples,
            mass=args.mass,
            fom=fom_classic,
        )
        args.vbf_txbb_wp = _resolve(args.vbf_txbb_wp, xbb)
        args.vbf_bdt_wp = _resolve(args.vbf_bdt_wp, bdt)
        print(f"  => VBF veto WP: TXbb>{args.vbf_txbb_wp:.4f}, BDT>{args.vbf_bdt_wp:.4f}")

    # 3) ggF Bin 2 — vetoes Bin 1 + VBF at their resolved WPs
    if args.fom_scan_bin2 and not args.fom_fast:
        _v = f" + VBF (TXbb>{args.vbf_txbb_wp}, BDT>{args.vbf_bdt_wp})" if args.vbf else ""
        print(f"Scanning Bin 2, vetoing Bin1 (TXbb>{args.txbb_wps[0]}, BDT>{args.bdt_wps[0]}){_v}")
        xbb, bdt = scan_fom(
            args.method,
            events_combined,
            get_cuts(args, "bin2"),
            get_anti_cuts(args, "bin2"),
            np.arange(0.5, 0.9, 0.005),  # coarser than bin1/vbf: 80x80 vs 25600 pts
            np.arange(0.5, args.fom_bin2_bdt_max, 0.005),
            mass_window,
            plot_dir,
            "fom_bin2",
            fom=fom_classic,
            bg_keys=bg_keys,
            sig_keys=args.fom_ggf_samples,
            mass=args.mass,
        )
        args.txbb_wps[1] = _resolve(args.txbb_wps[1], xbb)
        args.bdt_wps[1] = _resolve(args.bdt_wps[1], bdt)
        print(f"  => Bin 2 WP: TXbb>{args.txbb_wps[1]:.4f}, BDT>{args.bdt_wps[1]:.4f}")
        print(f"  => Bin 3 = Bin 2 TXbb>{args.txbb_wps[1]:.4f} with BDT floor {args.bdt_wps[2]}")


def _save_cutflows(args, templ_dir: Path, cutflows: dict, cutflow_combined) -> None:
    """Write per-year and combined cutflow CSVs."""
    for year in args.years:
        cutflows[year].round(4).to_csv(templ_dir / "cutflows" / f"preselection_cutflow_{year}.csv")
    if cutflow_combined is not None:
        cutflow_combined.round(4).to_csv(
            templ_dir / "cutflows" / "preselection_cutflow_combined.csv"
        )


def _save_event_lists(args, events_dict: dict, mass_window) -> None:
    """Write per-year event list ROOT files and a JSON manifest."""
    eventlist_folder = Path(args.event_list_dir)
    eventlist_folder.mkdir(parents=True, exist_ok=True)

    for year, year_dict in events_dict.items():
        file_path = eventlist_folder / f"eventlist_boostedHH4b_{year}.root"
        for key, tree_df in year_dict.items():
            if not ("data" in key or "hh4b" in key or "vbfhh4b" in key):
                continue
            event_list = _build_event_list_frame(tree_df, key=key)
            array_to_save = {col: event_list[col].to_numpy() for col in event_list.columns}
            open_fn = uproot.update if file_path.exists() else uproot.recreate
            with open_fn(file_path) as f:
                f[key] = array_to_save

    write_eventlist_manifest(
        eventlist_folder / "eventlist_manifest.json",
        args,
        mass_window,
    )


def _make_templates(
    args,
    events_combined: dict,
    templ_dir: Path,
    fit_shape_var,
    weight_shifts,
    bg_keys_combined: list,
) -> None:
    """Build and save per-year histogram templates."""
    if not args.vbf:
        selection_regions.pop("pass_vbf")

    # individual templates per year
    # --no-systematics -> nominal-only: no JEC/JMSR jshifts, no weight variations.
    jshifts_templates = (
        [""] + hh_vars.jec_shifts + hh_vars.jmsr_shifts if args.systematics else [""]
    )
    templates_weight_shifts = weight_shifts if args.systematics else {}
    for year in args.years:
        all_hist_samples = _compute_all_hist_samples(
            list(events_combined.keys()), args.sig_keys, templates_weight_shifts
        )
        templates = {}
        for sample_key in list(events_combined.keys()):
            print(f"Creating templates for sample: {sample_key}")
            for jshift in jshifts_templates:
                events_by_year = {
                    sample_key: events_combined[sample_key][
                        events_combined[sample_key]["year"] == year
                    ]
                }
                ttemps = postprocessing.get_templates(
                    events_by_year,
                    year=year,
                    sig_keys=args.sig_keys,
                    plot_sig_keys=["hh4b", "vbfhh4b", "vbfhh4b-k2v0"],
                    selection_regions=selection_regions,
                    shape_vars=[fit_shape_var],
                    systematics={},
                    template_dir="",
                    bg_keys=bg_keys_combined,
                    plot_dir="",
                    weight_key="weight",
                    weight_shifts=templates_weight_shifts,
                    plot_shifts=False,
                    show=False,
                    energy=13.6,
                    jshift=jshift,
                    blind=args.blind,
                    all_hist_samples=all_hist_samples,
                )
                for key, h in ttemps.items():
                    templates[key] = templates[key] + h if key in templates else h
            # free each sample after the LAST year only: deleting it inside an earlier year
            # leaves every later year of a multi-year run with empty templates
            if year == args.years[-1]:
                del events_combined[sample_key]

        postprocessing.save_templates(
            templates, templ_dir / f"{year}_templates.pkl", fit_shape_var, blind=args.blind
        )


def postprocess_run3(args):
    global bg_keys  # noqa: PLW0603

    # ── 1. Configure mass windows and fit variable ────────────────────────────
    fom_window_by_mass, blind_window_by_mass = _get_mass_windows(args)
    mass_window = np.array(fom_window_by_mass[args.mass])
    fit_shape_var = _setup_shape_var(args, blind_window_by_mass)
    weight_shifts = get_weight_shifts(args.txbb, args.bdt_model)

    plot_dir = Path(f"{HH4B_DIR}/plots/PostProcess/{args.templates_tag}")
    plot_dir.mkdir(exist_ok=True, parents=True)

    # ── 2. Load per-year samples ──────────────────────────────────────────────
    events_dict, cutflows = _load_samples(args, plot_dir, mass_window)

    if args.fom_cache_build_only:
        print("Cache build complete (build-only mode); exiting before combine/scan.")
        return

    # ── 3. Combine years and resolve process/bg key lists ────────────────────
    processes = ["data"] + args.sig_keys + bg_keys
    bg_keys_combined = bg_keys.copy()
    if not args.control_plots and not args.bdt_roc:
        for lst in (processes, bg_keys, bg_keys_combined):
            if "qcd" in lst:
                lst.remove("qcd")
    print("BKG keys ", bg_keys)

    # Drop any samples that were not loaded (no matching directories in data_dir).
    loaded = set(events_dict[args.years[0]])
    processes = [p for p in processes if p in loaded]
    bg_keys = [k for k in bg_keys if k in loaded]
    bg_keys_combined = [k for k in bg_keys_combined if k in loaded]

    events_combined, scaled_by, scaled_by_years = _combine_years(
        args, events_dict, processes, bg_keys_combined
    )

    if args.control_plots:
        make_control_plots(events_combined, plot_dir, "2024", args.txbb)
    if args.bdt_roc:
        print("Making BDT ROC curve")
        bdt_roc(events_combined, plot_dir, args.txbb)

    # ── 4. Build combined cutflow ─────────────────────────────────────────────
    cutflow_combined = _build_combined_cutflow(
        args, events_combined, cutflows, scaled_by, scaled_by_years, mass_window, bg_keys
    )

    # ── 5. FoM scans ─────────────────────────────────────────────────────────
    # --fom-window: the scan's own m(H2) window (sidebands = [50, lo] and [hi, 200]); default = the tagger's FOM window
    fom_window = np.array(args.fom_window) if args.fom_window is not None else mass_window
    _run_fom_scans(args, events_combined, fom_window, plot_dir, bg_keys)

    # ── 6. Save outputs (args, cutflows) ─────────────────────────────────────
    templ_dir = Path("templates") / args.templates_tag
    for year in args.years:
        (templ_dir / "cutflows" / year).mkdir(parents=True, exist_ok=True)
        (templ_dir / year).mkdir(parents=True, exist_ok=True)
    with (templ_dir / "args.txt").open("w") as f:
        pprint.PrettyPrinter(stream=f, indent=4).pprint(vars(args))
    _save_cutflows(args, templ_dir, cutflows, cutflow_combined)

    # ── 7. Save event lists ───────────────────────────────────────────────────
    if args.event_list:
        _save_event_lists(args, events_dict, mass_window)

    if not args.templates:
        return

    # ── 8. Build and save templates ───────────────────────────────────────────
    _make_templates(
        args, events_combined, templ_dir, fit_shape_var, weight_shifts, bg_keys_combined
    )
    # combined templates
    # skip for time
    """
    if len(args.years) > 0:
        (templ_dir / "cutflows" / "2022-2023").mkdir(parents=True, exist_ok=True)
        (templ_dir / "2022-2023").mkdir(parents=True, exist_ok=True)
        templates = postprocessing.get_templates(
            events_combined,
            year="2022-2023",
            sig_keys=args.sig_keys,
            selection_regions=selection_regions,
            shape_vars=[fit_shape_var],
            systematics={},
            template_dir=templ_dir,
            bg_keys=bg_keys_combined,
            plot_dir=Path(f"{templ_dir}/2022-2023"),
            weight_key="weight",
            weight_shifts=weight_shifts,
            plot_shifts=False,
            show=False,
            energy=13.6,
            jshift="",
        )
        postprocessing.save_templates(templates, templ_dir / "2022-2023_templates.pkl", fit_shape_var)
    """


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--templates-tag",
        type=str,
        required=True,
        help="output pickle directory of hist.Hist templates inside the ./templates dir",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="path to skimmer output directory (e.g. /ceph/cms/store/user/<user>/bbbb/skimmer/)",
    )
    parser.add_argument(
        "--mass-bins",
        type=int,
        default=10,
        choices=[10, 15, 20],
        help="width of mass bins",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="24Sep25_v12v2_private_signal",
        help="tag for input ntuples",
    )
    parser.add_argument(
        "--years",
        type=str,
        nargs="+",
        default=hh_vars.years,
        choices=hh_vars.years,
        help="years to postprocess",
    )
    parser.add_argument(
        "--training-years",
        nargs="+",
        choices=hh_vars.years,
        help="years used in training",
    )
    parser.add_argument(
        "--mass",
        type=str,
        default="H2PNetMass",
        choices=["H2Msd", "H2PNetMass"],
        help="mass variable to make template",
    )
    parser.add_argument(
        "--bdt-model",
        type=str,
        default="25Feb5_v13_glopartv2_rawmass",
        help="BDT model to load",
    )
    parser.add_argument(
        "--bdt-config",
        type=str,
        default="v13_glopartv2",
        help="BDT model to load",
    )
    parser.add_argument(
        "--txbb",
        type=str,
        default="glopart-v2",
        choices=["pnet-legacy", "pnet-v12", "glopart-v2", "glopart-v3"],
        help="version of TXbb tagger/mass regression to use",
    )
    parser.add_argument(
        "--mass-branch",
        type=str,
        default=None,
        choices=sorted({*mreg_strings.values(), "bbFatJetParT3massGeneric"}),
        help="regressed-mass branch of the fit mass (H1/H2PNetMass) and of the JMS/JMR, in place "
        "of the --txbb default (hh_vars.mreg_strings; glopart-v3: bbFatJetParT3massGeneric). Pair "
        "bbFatJetParT3massGeneric with --bdt-config v13_glopartv3gen. Adds '__m-<mass>' to the "
        "FOM-cache key.",
    )
    parser.add_argument(
        "--txbb-wps",
        type=float,
        nargs=2,
        default=[-1, -1],
        help="TXbb Bin 1, Bin 2 WPs. -1 (default) = auto: use that bin's FOM-scan "
        "optimum (nested veto). Pin a value to fix it. Templates need explicit WPs.",
    )

    parser.add_argument(
        "--bdt-wps",
        type=float,
        nargs=3,
        default=[-1, -1, 0.03],
        help="BDT Bin 1, Bin 2, Fail WPs. -1 = auto (use FOM-scan optimum); Fail (Bin 3) "
        "floor kept fixed (0.03).",
    )
    parser.add_argument(
        "--fail-txbb-floor",
        type=float,
        default=0.0,
        help="Lower TXbb bound of the QCD CR (fail) region; the fail region becomes "
        "[floor, txbb_wps[1]). Default 0.0 = no floor (fail = TXbb < band). Set 0.75 for a "
        "narrow sideband kinematically close to the pass regions.",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="abcd",
        choices=["abcd", "sideband"],
        help="method for scanning",
    )

    parser.add_argument(
        "--vbf-txbb-wp", type=float, default=-1, help="TXbb VBF WP (-1 = auto: FOM-scan optimum)"
    )
    parser.add_argument(
        "--vbf-bdt-wp", type=float, default=-1, help="BDT VBF WP (-1 = auto: FOM-scan optimum)"
    )
    parser.add_argument(
        "--txbb-wp-bin2",
        type=float,
        default=-1,
        help="ggF Bin2 TXbb WP, decoupled from the fail edge (-1 = use txbb_wps[1], i.e. AN band). "
        "Set >=0.85 to scan Bin2's TXbb above the frozen fail region (beyond-AN); fail stays TXbb<txbb_wps[1].",
    )
    parser.add_argument(
        "--txbb-wp-bin3",
        type=float,
        default=-1,
        help="ggF Bin3 TXbb WP, decoupled from the fail edge (-1 = use txbb_wps[1], i.e. AN band). "
        "Set >=0.85 to scan Bin3's TXbb above the frozen fail region; events in txbb_wps[1]<TXbb<this "
        "(buffer) are dropped from both pass and fail.",
    )

    parser.add_argument(
        "--weight-ttbar-bdt", type=float, default=1.0, help="Weight TTbar discriminator on VBF BDT"
    )

    parser.add_argument(
        "--sig-keys",
        type=str,
        nargs="+",
        default=hh_vars.sig_keys,
        choices=hh_vars.sig_keys,
        help="sig keys for which to make templates",
    )
    parser.add_argument("--pt-first", type=float, default=300, help="pt threshold for leading jet")
    parser.add_argument(
        "--pt-second", type=float, default=250, help="pt threshold for subleading jet"
    )
    parser.add_argument(
        "--fom-vbf-samples",
        type=str,
        nargs="+",
        default=["vbfhh4b-k2v0"],
        help="Samples to use for FOM scan for VBF category",
        choices=["hh4b", "vbfhh4b", "vbfhh4b-k2v0"],
    )
    parser.add_argument(
        "--fom-ggf-samples",
        type=str,
        nargs="+",
        default=["hh4b"],
        help="Samples to use for FOM scan for ggF categories",
        choices=["hh4b", "vbfhh4b"],
    )
    parser.add_argument(
        "--fom-b-floor",
        type=float,
        default=0.5,
        help="Minimum data-driven background per bin a FOM WP must have to be eligible "
        "(default 0.5 = AN convention). Raise (e.g. 2.0) to keep the scan out of the "
        "ultra-tight <b> regime at high luminosity.",
    )
    parser.add_argument(
        "--fom-bin2-bdt-max",
        type=float,
        default=0.9,
        help="Upper end (exclusive) of the Bin 2 BDT scan grid, step 0.005 from 0.5 (default 0.9). "
        "Raise it when the Bin 2 optimum sits at the edge of the range.",
    )
    run_utils.add_bool_arg(
        parser,
        "bdt-disc",
        default=True,
        help="use BDT discriminant defined as BDT_ggF/VBF = P_ggF/VBF / (P_ggF/VBF + P_bkg), otherwise use P_ggF/VBF",
    )
    run_utils.add_bool_arg(
        parser,
        "event-list",
        default=False,
        help="generates event list that passes boosted selection for the purpose of overlap removal",
    )
    parser.add_argument(
        "--event-list-dir",
        type=str,
        default="event_lists",
        help="folder to save the event list for each year",
    )
    # TEMPORARY(mc-sharing) -- delete once 2025 has MC of its own.
    run_utils.add_bool_arg(
        parser,
        "split-shared-mc",
        default=False,
        help=(
            "split the 2024 MC 50/50 between the 2024 and 2025 templates. Required to "
            "build 2025, which has no MC of its own. Needed whenever 2024 and 2025 will "
            "be combined in the same fit, so that their MC statistics stay independent"
        ),
    )
    run_utils.add_bool_arg(
        parser,
        "vjets-stitch",
        default=False,
        help=(
            "stitch the four open-ended 2024 V+jets samples "
            "{W,Z}to2Q-2Jets_Bin-PTQQ-{100,200,400,600} in GenVPt (also for 2025, which borrows "
            "the 2024 MC): effective-luminosity weights, a sample trusted from its threshold + 50 "
            "GeV (utils._stitch_open_ptqq), load filter max(TXbb_0, TXbb_1) >= the H1 TXbb "
            "preselection, which drops no event any region can use. Off (default): Bin-PTQQ-100 "
            "only. Years with stitched V+jets get their own FOM slim-cache key (<tag>__vjstitch)"
        ),
    )
    parser.add_argument(
        "--vjets-stitch-txbb-min",
        type=float,
        default=-1.0,
        help=(
            "with --vjets-stitch: read the Bin-PTQQ-200/400/600 samples only where "
            "min(TXbb_0, TXbb_1) >= this (saves memory) and stitch only there; below it the "
            "V+jets is Bin-PTQQ-100 alone, as without the flag (unbiased). -1 (default): off"
        ),
    )
    parser.add_argument(
        "--vjets-stitch-mode",
        type=str,
        default="effective-lumi",
        choices=["effective-lumi", "range"],
        help=(
            "with --vjets-stitch: 'effective-lumi' (default) = the GenVPt stitch above; 'range' = "
            "each Bin-PTQQ-X sample keeps only LHE V pT in [X, next threshold) (the highest "
            "sample: >= X) and is normalised to sigma_X x its generator-weight fraction there "
            "(Z: 100/200/400/600, W: 100/200/400; utils.ptqq_range_norm). Needs a skim with "
            "GenVLHEPt and the per-LHE-V-pT-bin totals (e.g. --override-tag "
            "20260820_glopartv3_reskim_v15_signal). FOM cache key <tag>__vjrange"
        ),
    )
    parser.add_argument(
        "--zz4b-tag",
        type=str,
        default=None,
        help=(
            "optional skim tag under --data-dir holding ZZto4B-1Jets (2024 NanoAODv15; 2025 via "
            "--split-shared-mc): the zz process then takes ZZ->bbbb with both Z masses in the "
            "ZZto4B MadSpin window [53.755, 128.552] GeV from it alone (utils.ZZ4bReplace), in every year "
            "whose MC has it; other years unchanged. FOM cache key suffix __zz4b-<tag>. "
            "Default: none"
        ),
    )
    parser.add_argument(
        "--ak4away-assignment",
        type=str,
        default="exclusive",
        choices=["exclusive", "shared"],
        help=(
            '"exclusive" (default): the skim\'s AK4 jets away from the bb jets, one per bb jet; '
            '"shared": the second bb jet gets the AK4 jet the skimmer chose before it stopped '
            "sharing one between the two bb jets (rebuilt from the skim, "
            "utils.ak4away_shared_assignment). FOM cache key token __ak4shared"
        ),
    )
    parser.add_argument(
        "--override-tag",
        type=str,
        default=None,
        help=(
            "optional second skim tag under --data-dir: its sample directories replace the "
            "same-named ones of --tag, per year (e.g. 20260820_glopartv3_reskim_v15_signal: the "
            "2024 V+jets with GenVLHEPt and the per-LHE-V-pT-bin totals, and the 2024 SM ggHH); "
            "everything else still comes from --tag. Years whose MC comes from it get the FOM "
            "cache key suffix __ovr-<tag>. Default: none"
        ),
    )
    run_utils.add_bool_arg(parser, "bdt-roc", default=False, help="make BDT ROC curve")
    run_utils.add_bool_arg(parser, "control-plots", default=False, help="make control plots")
    run_utils.add_bool_arg(parser, "fom-scan", default=False, help="run figure of merit scans")
    run_utils.add_bool_arg(
        parser,
        "fom-cache",
        default=False,
        help="use/build a model-independent per-year slim cache (scalable, slim-once)",
    )
    parser.add_argument(
        "--fom-cache-dir",
        default=f"{HH4B_DIR}/plots/PostProcess/fom_cache",
        help="directory for the per-year slim FOM cache",
    )
    run_utils.add_bool_arg(
        parser, "fom-cache-rebuild", default=False, help="rebuild the slim cache even if present"
    )
    run_utils.add_bool_arg(
        parser,
        "fom-cache-build-only",
        default=False,
        help="build the per-year slim cache then exit (one year of memory at a time; no scan)",
    )
    parser.add_argument(
        "--fom-cache-keys",
        nargs="+",
        default=None,
        help="restrict the cache build to these sample groups (e.g. 'data') to chunk a heavy year",
    )
    run_utils.add_bool_arg(
        parser,
        "fom-bin1-asimov",
        default=False,
        help="ggF Bin-1 objective: use Asimov Z_A (1/Z_A) instead of 2*sqrt(b)/s. "
        "Motivated because Bin-1 has s~b (s/b~0.3-0.6), where the classic FOM assumes "
        "s<<b and is ~5-12%% optimistic. Off by default (keeps 2*sqrt(b)/s everywhere).",
    )
    run_utils.add_bool_arg(
        parser,
        "fom-reliability-filter",
        default=True,
        help="restrict the FOM argmin to reliable points (sideband>=12 & b>0.5), rejecting "
        "near-empty-bin flukes. On by default (a pure argmin runs off to empty corners; "
        "this reproduces a sensible by-eye pick). --no-fom-reliability-filter for raw argmin.",
    )
    run_utils.add_bool_arg(parser, "fom-scan-bin1", default=True, help="FOM scan for bin 1")
    run_utils.add_bool_arg(parser, "fom-scan-bin2", default=True, help="FOM scan for bin 2")
    run_utils.add_bool_arg(
        parser,
        "fom-scan-bin3",
        default=False,
        help="opt-in: point-evaluate Bin 3 (pinned catch-all) so the FOM summary reports its "
        "s/b/FOM. Never scanned; does not change resolved WPs. fom-fast path only.",
    )
    run_utils.add_bool_arg(
        parser,
        "save-ntuples",
        default=False,
        help="opt-in: dump per-event inference ntuples (parquet per sample/year) to "
        "postprocessing/ntuples/<templates-tag>/ for reuse in downstream plots without re-inference.",
    )
    run_utils.add_bool_arg(parser, "fom-scan-vbf", default=False, help="FOM scan for VBF bin")
    run_utils.add_bool_arg(
        parser,
        "fom-vbf-floor-at-band",
        default=False,
        help="Start the VBF TXbb FOM grid at the fail/pass band txbb_wps[1] instead of 0.8 "
        "(keeps the qqHH SR above the fail region). Default off = original AN behaviour.",
    )
    run_utils.add_bool_arg(
        parser,
        "fom-fail-match",
        default=False,
        help="Match the FOM b-estimate's anti (C/D) region TXbb to the datacard QCD CR band "
        "[fail_txbb_floor, txbb_wps[1]) instead of the default TXbb<0.3 low corner (BDT still low).",
    )
    parser.add_argument(
        "--fom-window",
        nargs=2,
        type=float,
        default=None,
        metavar=("LO", "HI"),
        help="m(H2) window of the FOM scan only (s and b counted in [LO, HI], b estimated from the sidebands "
        "[50, LO] and [HI, 200]); default = the tagger's FOM window (glopart-v3: 110 155). 110 140 = the "
        "fit's blinded window, so the scan uses the same sideband data as the fit.",
    )
    parser.add_argument(
        "--fom-bin1-bdt-min",
        type=float,
        default=0.9,
        help="--fom-fast only: lower edge of the Bin 1 BDT grid (default 0.9 = original). A BDT whose "
        "signal scores sit lower (0.9 = about 30%% signal efficiency for the data-driven QCD BDTs) "
        "needs a lower edge to reach a tight-TXbb, looser-BDT working point.",
    )
    parser.add_argument(
        "--fom-vbf-bdt-min",
        type=float,
        default=0.9,
        help="--fom-fast only: lower edge of the VBF BDT grid (default 0.9 = original).",
    )
    run_utils.add_bool_arg(
        parser,
        "fom-fast",
        default=False,
        help="use the vectorized FOM scan (fom_fast.run_nested_fom_fast): same result as the "
        "serial scan_fom (validate first), but O(N_events+N_grid) instead of O(N_grid*N_events), "
        "and it SKIPS any pinned bin (evaluates a single point) instead of scanning+discarding. "
        "Off by default; --fom-fast to enable.",
    )
    run_utils.add_bool_arg(parser, "templates", default=True, help="make templates")
    run_utils.add_bool_arg(
        parser,
        "systematics",
        default=True,
        help="load JEC/JMSR + weight systematics for templates. --no-systematics makes nominal-only "
        "templates (stat + normalization).",
    )
    run_utils.add_bool_arg(parser, "vbf", default=True, help="Add VBF region")
    run_utils.add_bool_arg(
        parser, "vbf-priority", default=False, help="Prioritize the VBF region over ggF Cat 1"
    )
    run_utils.add_bool_arg(
        parser, "correct-vbf-bdt-shape", default=True, help="Correct ttbar BDT_VBF shape"
    )
    run_utils.add_bool_arg(parser, "blind", default=True, help="Blind the analysis")
    run_utils.add_bool_arg(parser, "rerun-inference", default=True, help="Rerun BDT inference")
    parser.add_argument(
        "--bdt-inference-chunk-size",
        type=int,
        default=0,
        help="Chunk size for BDT predict_proba to reduce memory; 0 = no chunking (default: 0)",
    )
    run_utils.add_bool_arg(
        parser, "scale-smear", default=False, help="Rerun scaling and smearing of mass variables"
    )
    run_utils.add_bool_arg(
        parser,
        "glopartv3-jmsr",
        default=True,
        help="glopart-v3 only: apply JMS/JMR (hh_vars.jmsr_values, GloParT-v2 numbers) to the MC "
        "regressed mass at load time, with real JMS/JMR up/down variations and the BDT re-run on "
        "them; the v15 skim leaves this mass uncorrected. --no-glopartv3-jmsr reproduces the "
        "earlier uncorrected results. Changes the slim FOM cache key.",
    )
    run_utils.add_bool_arg(
        parser, "dummy-txbb-sfs", default=False, help="use dummy TXbb SFs = 1+/-0.15"
    )
    run_utils.add_bool_arg(
        parser,
        "borrow-txbb-sfs",
        default=False,
        help="borrow measured glopart-v2 Zbb TXbb SFs for glopart-v3 (proxy calibration; overrides dummy)",
    )
    run_utils.add_bool_arg(
        parser,
        "an184-txbb-sfs",
        default=False,
        help="use AN-23-184's measured GloParT-v3 Zbb TXbb SFs (real v3 calibration; WP1/2/3<->VHP/HP/MP; glopart-v3 only; overrides borrow/dummy)",
    )

    args = parser.parse_args()

    # -1 working points mean "auto: resolve from the FOM scan optimum" (nested veto).
    # Template category masks are built at load time, BEFORE the scan resolves them,
    # so a --templates run needs explicit (>=0) WPs. Enforce it up-front.
    if args.templates and (
        min(args.txbb_wps) < 0
        or min(args.bdt_wps) < 0
        or args.vbf_txbb_wp < 0
        or args.vbf_bdt_wp < 0
    ):
        raise ValueError(
            "Templates require explicit working points, but some are -1 (auto). "
            "Run the FOM scan first (--fom-scan --no-templates) to get the optima, "
            "then pass them explicitly via --txbb-wps/--bdt-wps/--vbf-txbb-wp/--vbf-bdt-wp."
        )
    if args.vjets_stitch_txbb_min >= 0 and not args.vjets_stitch:
        raise ValueError("--vjets-stitch-txbb-min needs --vjets-stitch")
    if args.vjets_stitch_mode != "effective-lumi" and not args.vjets_stitch:
        raise ValueError("--vjets-stitch-mode needs --vjets-stitch")
    if args.vjets_stitch_mode == "range" and args.vjets_stitch_txbb_min >= 0:
        raise ValueError("--vjets-stitch-txbb-min is for --vjets-stitch-mode effective-lumi only")
    if args.override_tag and not (Path(args.data_dir) / args.override_tag).is_dir():
        raise ValueError(f"--override-tag: {Path(args.data_dir) / args.override_tag} not found")
    if args.zz4b_tag and not (Path(args.data_dir) / args.zz4b_tag).is_dir():
        raise ValueError(f"--zz4b-tag: {Path(args.data_dir) / args.zz4b_tag} not found")
    if args.scale_smear and glopartv3_jmsr_on(args):
        raise ValueError("--scale-smear re-derives the mass too: add --no-glopartv3-jmsr")
    cfg_mass = getattr(
        importlib.import_module(f".{args.bdt_config}", package="HH4b.boosted.bdt_trainings_run3"),
        "MASS_STR",
        None,
    )
    if cfg_mass is not None and cfg_mass != mreg_str(args):
        raise ValueError(
            f"--bdt-config {args.bdt_config} builds its features from {cfg_mass}, but the loaded "
            f"mass is {mreg_str(args)}: pass the matching --mass-branch / --bdt-config"
        )
    if glopartv3_jmsr_on(args):
        logger.info(
            f"glopart-v3 JMS/JMR on for the MC {mreg_str(args)} "
            "(--no-glopartv3-jmsr to turn off)"
        )

    print(args)
    postprocess_run3(args)
