"""
run_yang_eval.py – B5: Yang SAM-UNet Evaluation fuer alle 7 Aufnahmen (ein Lauf)
==================================================================================

Fuehrt evaluate_recording_cross_domain() fuer alle 7 Aufnahmen aus und speichert
die Ergebnisse als Summary-CSV (eine Zeile pro Aufnahme) sowie per-Frame-CSVs.

Verwendung (aus Projektstamm):
    python -m Validierung.run_yang_eval --run_index 1
    python -m Validierung.run_yang_eval --run_index 2
    python -m Validierung.run_yang_eval --run_index 3

APMT-Teacher auswerten (--method apmt, taggt alle Output-CSVs mit '_apmt'
damit nichts mit den Supervised-Ergebnissen kollidiert):
    python -m Validierung.run_yang_eval --run_index 1 --method apmt

Mit explizitem Checkpoint:
    python -m Validierung.run_yang_eval --run_index 1 --checkpoint <pfad>

Output (method=sup, Standard – unveraendert ggue. bisherigen Laeufen):
    MASK_DIR/yang_eval_summary_run{k}.csv          (alle 7 Aufnahmen, eine Zeile je)
    MASK_DIR/<aufnahme>/yang_eval_run{k}_perframe.csv  (per-Frame-Ergebnisse)

Output (method=apmt):
    MASK_DIR/yang_eval_summary_apmt_run{k}.csv
    MASK_DIR/<aufnahme>/yang_eval_apmt_run{k}_perframe.csv

Danach Aggregation ueber alle 3 Laeufe:
    python -m Validierung.aggregate_yang
"""

from __future__ import annotations

import sys
import csv
import argparse
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paths import MASK_DIR, RECORDINGS, get_output_dir
from Yang_Algorithmus.pipeline.evaluate import evaluate_recording_cross_domain
from Yang_Algorithmus.tools.crop_selector import load_crop_for_recording


# ─── Spalten der Summary-CSV (fix, Version 1) ──────────────────────────────
_SUMMARY_COLS = [
    "run_index", "recording", "eval_split", "n_frames",
    "accuracy", "precision", "recall", "f1", "iou",
    "centroid_dev_mean_px", "centroid_dev_std_px",
    "centroid_dev_mean_mm", "centroid_dev_std_mm",
    "inference_ms_mean", "pixel_to_mm",
]

# L->S-Zwilling: selbe Lagergröße L, gleiche Drehzahl, gleiche Last, nur Gehäuse S
_L2S_ZWILLING = "GMNS_6_5k_127N_noAir_norattle_001_OK"

# Method-Tag fuer Output-Dateinamen: 'sup' bleibt untagged (Rueckwaertskompat.
# zu bereits abgeschlossenen B5-Supervised-Laeufen), 'apmt' bekommt Suffix,
# damit Supervised- und APMT-CSVs sich nie gegenseitig ueberschreiben.
_EXPERIMENT_SUFFIX = {"sup": "supervised", "apmt": "apmt"}


def _tag(method: str) -> str:
    return "" if method == "sup" else f"_{method}"


# ===========================================================================
# CHECKPOINT-SUCHE
# ===========================================================================

def find_checkpoint(run_index: int, method: str = "sup") -> Path:
    """
    Sucht best_model.pt fuer run_index in
    Yang_Algorithmus/experiments/sam_unet_{supervised|apmt}/run{k}_seed{k}/checkpoints/.
    """
    exp_name = f"sam_unet_{_EXPERIMENT_SUFFIX[method]}"
    exp_base = (Path(__file__).resolve().parents[1]
                / "Yang_Algorithmus" / "experiments" / exp_name)

    # exakter Pfad gemaess DD#20 (init_seed == run_index)
    exact = exp_base / f"run{run_index}_seed{run_index}" / "checkpoints" / "best_model.pt"
    if exact.exists():
        return exact

    # Breitere Suche falls init_seed != run_index
    for p in sorted(exp_base.glob(f"run{run_index}_*/checkpoints/best_model.pt")):
        print(f"  [INFO] Checkpoint gefunden (abweichender seed): {p}")
        return p

    raise FileNotFoundError(
        f"Kein Checkpoint fuer run_index={run_index} (method={method!r}) in {exp_base}/\n"
        f"Erwartet: {exact}\n"
        f"Modell zuerst trainieren:\n"
        f"  python -m Yang_Algorithmus.run "
        f"--source_recording {RECORDINGS['A']['name']} --epochs 600 "
        f"--init_seed {run_index} --run_index {run_index} --skip-crop-confirm"
    )


# ===========================================================================
# TESTSET-FRAME_NRS FUER K1 (SOURCE)
# ===========================================================================

def _get_test_split(recording_dir: Path, out_dir: Path) -> set:
    """K1 Source-Testset-frame_nrs (Rest nach train_count=900 + 15% Val, split_seed=42, DD#3)."""
    from Yang_Algorithmus.tools.mittelpunkt_csv import _get_test_split_frames
    return _get_test_split_frames(recording_dir, out_dir, split_seed=42)


def _get_target_test_split(recording_dir: Path, out_dir: Path) -> set:
    """
    K3 Target-Testset-frame_nrs fuer APMT (Rest nach train_count=1000 + 30 Val,
    frame_selection_seed=42, T5/T9).

    Identisch zum Split, den training_apmt.py::build_target_val_loader() beim
    Training zurueckhaelt (self.target_test_image_ids) – notwendig, um Leckage
    bei der APMT-Auswertung zu vermeiden (DD#38): der APMT-Teacher hat die
    restlichen ~ Frames bereits als unlabeled Input trainiert, nicht aber
    diese Testmenge. Nutzt select_target_split() (T5) statt des vormaligen
    split_dataset()/split_seed-Ansatzes (Bugfix T9-Nachzug, siehe
    mittelpunkt_csv._get_target_test_split_frames()-Docstring).
    """
    from Yang_Algorithmus.tools.mittelpunkt_csv import _get_target_test_split_frames
    return _get_target_test_split_frames(recording_dir, out_dir)


# ===========================================================================
# EVAL EINER AUFNAHME
# ===========================================================================

def eval_recording(
    checkpoint_path: Path,
    recording_dir:   Path,
    eval_split:      str,   # "K1_source" | "K3_target"
    run_index:       int,
    method:          str = "sup",
) -> dict:
    """
    Wrapper um evaluate_recording_cross_domain() fuer eine Aufnahme.

    eval_split:
        "K1_source" → eval_frame_set = Testsplit (Rest nach train_count=900 + 15% Val, DD#3, split_seed=42)
        "K3_target" → method='sup':  eval_frame_set = None (alle validen Holland-Frames;
                                      Supervised-Checkpoint sieht Target nie, keine Leckage, DD#38)
                      method='apmt': eval_frame_set = Target-Testset (Rest nach train_count=1000 +
                                      30 Val, T5/T9 — vermeidet Leckage, da der APMT-Teacher die
                                      restlichen Frames bereits als unlabeled Input trainiert hat)
    """
    out_dir = get_output_dir('yang', recording_dir)
    crop_config, _ = load_crop_for_recording(recording_dir, out_dir)

    eval_frame_set = None
    if eval_split == "K1_source":
        print(f"  [K1] eval_frame_set: @test_split (split_seed=42) berechnen...")
        eval_frame_set = _get_test_split(recording_dir, out_dir)
        print(f"  [K1] Testset: {len(eval_frame_set)} Frames")
    elif eval_split == "K3_target" and method == "apmt":
        print(f"  [K3] method=apmt → eval_frame_set: @target_test_split "
              f"(train_count=1000, frame_selection_seed=42) berechnen, um Leckage zu vermeiden...")
        eval_frame_set = _get_target_test_split(recording_dir, out_dir)
        print(f"  [K3] Target-Testset: {len(eval_frame_set)} Frames")

    perframe_csv = out_dir / f"yang_eval{_tag(method)}_run{run_index}_perframe.csv"

    result = evaluate_recording_cross_domain(
        checkpoint_path=checkpoint_path,
        recording_dir=recording_dir,
        mask_root=MASK_DIR,
        eval_frame_set=eval_frame_set,
        crop_config=crop_config,
        out_csv=perframe_csv,
    )
    result["run_index"]  = run_index
    result["eval_split"] = eval_split
    return result


# ===========================================================================
# SUMMARY CSV
# ===========================================================================

def save_summary_csv(results: list[dict], path: Path) -> None:
    """Speichert Summary-CSV fuer einen Lauf (alle 7 Aufnahmen in einer Datei)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(_SUMMARY_COLS)
        for r in results:
            w.writerow([
                _fmt(r.get(c, "")) for c in _SUMMARY_COLS
            ])
    print(f"  Summary CSV gespeichert: {path}")


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.8f}" if not (v != v) else "nan"   # NaN check
    return str(v)


# ===========================================================================
# KONSOLENTABELLE
# ===========================================================================

def print_run_table(results: list[dict], run_index: int) -> None:
    hdr = (
        f"\n  {'Aufnahme':<44} {'Split':<9} {'L->S':<5}"
        f" {'IoU':>6} {'F1':>6} {'Dev px':>7} {'Dev mm':>7} {'ms/img':>7}"
    )
    print(f"\n  Yang SAM-UNet  Lauf {run_index}  –  Zusammenfassung")
    print(f"  {'='*85}")
    print(hdr)
    print(f"  {'-'*85}")
    for r in results:
        rec   = r.get("recording", "?")
        split = r.get("eval_split", "?")
        ls    = "L->S" if rec == _L2S_ZWILLING else ("conf" if split == "K3_target" else "")
        iou   = r.get("iou", float("nan"))
        f1    = r.get("f1",  float("nan"))
        dpx   = r.get("centroid_dev_mean_px", float("nan"))
        dmm   = r.get("centroid_dev_mean_mm", float("nan"))
        ms    = r.get("inference_ms_mean",    float("nan"))

        def _s(v, fmt=".4f"):
            return f"{v:{fmt}}" if v == v else "  nan "

        print(
            f"  {rec:<44} {split:<9} {ls:<5}"
            f" {_s(iou):>6} {_s(f1):>6} {_s(dpx,'.3f'):>7}"
            f" {_s(dmm,'.4f'):>7} {_s(ms,'.1f'):>7}"
        )
    print(f"  {'='*85}\n")


# ===========================================================================
# HAUPTPROGRAMM
# ===========================================================================

def main(args_list=None) -> list[dict]:
    parser = argparse.ArgumentParser(
        description="B5: Yang Eval aller 7 Aufnahmen fuer einen Lauf"
    )
    parser.add_argument(
        "--run_index", type=int, required=True, choices=[1, 2, 3],
        help="Lauf-Nummer (1/2/3) – bestimmt Checkpoint-Pfad und Output-Dateinamen"
    )
    parser.add_argument(
        "--method", type=str, default="sup", choices=["sup", "apmt"],
        help="Modelltyp (DD#35-Konvention). 'sup' (Standard) = unveraendert wie bisher "
             "(Rueckwaertskompat. zu bereits abgeschlossenen B5-Laeufen). "
             "'apmt' = laedt Teacher aus sam_unet_apmt/ und taggt alle Output-CSVs mit '_apmt', "
             "damit nichts mit Supervised-Ergebnissen kollidiert."
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Expliziter Checkpoint-Pfad (Standard: auto aus experiments/)"
    )
    parser.add_argument(
        "--only", type=str, default=None,
        help="Nur diese Aufnahme auswerten (Aufnahme-Name, z.B. GMNL_127N_6-5k_noAir_001_OK)"
    )
    args = parser.parse_args(args_list)

    run_index = args.run_index
    method    = args.method
    if args.checkpoint:
        ckpt = Path(args.checkpoint)
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint nicht gefunden: {ckpt}")
    else:
        ckpt = find_checkpoint(run_index, method)

    print(f"\n  {'='*70}")
    print(f"  Yang B5 Eval  –  Lauf {run_index}  –  method={method}")
    print(f"  Checkpoint : {ckpt}")
    print(f"  {'='*70}")

    all_results: list[dict] = []

    # ── K1 Source (Testsplit, DD#3: Rest nach train_count=900 + 15% Val) /
    #    K3 Targets (alle validen Frames) – Rollen aus RECORDINGS[letter]["role"] ──
    for idx, info in enumerate(RECORDINGS.values(), start=1):
        rec = info["name"]
        if args.only is not None and args.only != rec:
            continue
        if info["role"] == "source":
            print(f"\n[{idx}/7] K1 Source: {rec}")
            r = eval_recording(ckpt, info["path"], "K1_source", run_index, method)
        else:
            print(f"\n[{idx}/7] K3 Target: {rec}")
            r = eval_recording(ckpt, info["path"], "K3_target", run_index, method)
        all_results.append(r)

    if not all_results:
        print(f"  [WARN] Keine Ergebnisse (--only={args.only} passt zu keiner Aufnahme).")
        return []

    # ── Summary CSV ───────────────────────────────────────────────────────
    summary_csv = MASK_DIR / f"yang_eval_summary{_tag(method)}_run{run_index}.csv"
    save_summary_csv(all_results, summary_csv)

    # ── Konsolentabelle ───────────────────────────────────────────────────
    print_run_table(all_results, run_index)

    return all_results


if __name__ == "__main__":
    main()
