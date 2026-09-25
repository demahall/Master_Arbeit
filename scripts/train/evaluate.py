"""Eval-Runner für den Mixed-Ansatz Split-Kontrakt.

Wertet einen APMT- oder Supervised-Checkpoint auf den Test-Rollen-Frames
jedes kurz_id im materialisierten Split (datensplit.py::materialize()) aus
und schreibt Ellipsenparameter, Mittelpunkt-Abweichung und Segmentierungs-
Metriken als CSV.

Für jeden kurz_id mit Test-Rollen-Frames in split_manifest.csv:
    - Holland-Ellipsendaten werden FRISCH aus der .mat geladen
      (datensplit._load_holland_data() -> EvalParams.from_mat(), nie
      den rohen HDF5/MATLAB-Reader direkt) - keine Abhängigkeit von vorhandenen
      MASK_DIR/<name>/masks/-Dateien, die es für neue Mixed-Ansatz-
      Aufnahmen (z.B. L, M) nicht gibt. Funktioniert dadurch identisch für
      alte (A-G) und neue Aufnahmen.
    - Bad-Frame-Filterung VOR der Auswertung (dieselbe Funktion wie
      datensplit.py): Holland ist auf Bad Frames selbst fehlzentriert -
      ausgeschlossene Frames werden pro Ordner geloggt (Konsolenausgabe,
      keine eigene CSV-Spalte).
    - GT-Maske wird aus den Holland-Ellipsen generiert (generate_ring_mask),
      nicht aus einer vorhandenen Datei gelesen.
    - Inferenz (InferenceDataset aus kaefigdynamik.inference.dataset +
      _load_model_from_checkpoint aus kaefigdynamik.inference.model_loading)
      + Ellipsenfit für die Vorhersage; GT-Zentrum = Holland cage_outer.cx/cy.
    - Boundary IoU: boundary_iou() aus evaluate.py importiert (keine Kopie) -
      rechnet auf denselben GT-Masken (_gt_mask_512()), die auch die
      Pixel-IoU im Summary speisen. Bad Frames sind bereits vor der Inferenz
      ausgeschlossen (_filter_bad_frames()), betreffen daher weder Pixel-
      noch Boundary-IoU.
    - Ergebnis pro kurz_id via evaluate.SUMMARY_COLS/append_summary_row
      (inkl. 'boundary_iou_avg' und 'single_contour_pct') + eine
      Per-Frame-CSV (frame_nr, x_center, y_center, a, b, angle_deg,
      deviation_px, deviation_mm, inference_ms, boundary_iou,
      single_contour). single_contour ist Teil der Per-Frame-CSV, damit
      einzelne fragmentierte Frames identifizierbar sind, nicht nur als
      Summary-Prozentsatz (single_contour_pct bleibt zusätzlich in der
      Summary erhalten).

"Delta Supervised vs. APMT pro Ordner" wird bewusst NICHT hier berechnet,
sondern in Validierung/validierung.py (liest zwei mit diesem Skript erzeugte
Summary-CSVs, ein sup- und ein apmt-Lauf desselben Split-Ordners).

Diagnose-Entscheidungsdiagramm (für die Interpretation der Ergebnisse):
    Kollaps trotz Mixed-Training        -> APMT-Mechanik ist die Ursache
    kein Kollaps + gute Werte           -> das alte Transfer-Setting war die
                                            Ursache (Mixed-Ansatz behebt es)
    kein Kollaps, Supervised gleichauf  -> Mean-Teacher/Pseudo-Labels tragen
                                            nichts bei (Supervised reicht)

Pipeline step 7/8 (--method apmt): wertet den APMT-Checkpoint aus.
Pipeline step 8/8 (--method sup): wertet den Supervised-Checkpoint aus.

Usage
-----
    python -m scripts.train.evaluate --method apmt --checkpoint <ckpt.pt> \
        --split_dir <materialisierter Split-Ordner> --run_index 1

    python -m scripts.train.evaluate --method sup --checkpoint <ckpt.pt> \
        --split_dir <materialisierter Split-Ordner> --run_index 1

    # --recording (wiederholbar): nur die angegebenen kurz_ids auswerten,
    # statt aller kurz_ids mit Test-Rollen-Frames im Manifest:
    python -m scripts.train.evaluate --method apmt --checkpoint <ckpt.pt> \
        --split_dir <split_dir> --run_index 1 --recording C --recording F

Ausgabe (unter --out_dir, Default: split_dir):
    yang_eval_summary_{method}_run{k}.csv   (SUMMARY_COLS, eine Zeile je kurz_id)
    {kurz_id}_{method}_run{k}_perframe.csv  (frame_nr, x_center, y_center, a,
                                              b, angle_deg, deviation_px,
                                              deviation_mm, inference_ms,
                                              boundary_iou, single_contour)

Author: Danil Almahalli
Date: September 2026
"""
from __future__ import annotations

import argparse
import csv
import re
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

import kaefigdynamik.paths as paths
from kaefigdynamik.data.split import _load_holland_data, _filter_bad_frames
from kaefigdynamik.data.masks import generate_ring_mask, DEFAULT_IMAGE_SHAPE
from kaefigdynamik.evaluation.metrics import (
    compute_batch_metrics, aggregate_metrics,
    SUMMARY_COLS, append_summary_row, _centroid_512_to_1024,
    boundary_iou,
)
from kaefigdynamik.inference.centroid import extract_centroid_from_mask
from kaefigdynamik.inference.dataset import InferenceDataset, _parse_frame_nr
from kaefigdynamik.inference.model_loading import _load_model_from_checkpoint
from kaefigdynamik.data.crop import load_crop_for_recording


def _pick_device() -> torch.device:
    """Wählt CUDA > MPS > CPU, je nach Verfügbarkeit."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def _read_manifest_test_frames(manifest_path: Path) -> dict[str, set[int]]:
    """Liest split_manifest.csv und gruppiert Test-Rollen-Frames nach kurz_id.

    Parameters
    ----------
    manifest_path : Path
        Pfad zur split_manifest.csv.

    Returns
    -------
    by_kurz_id : dict of str to set of int
        kurz_id -> Menge der frame_nr-Werte mit rolle=='test'.
    """
    by_kurz_id: dict[str, set[int]] = {}
    with open(manifest_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["rolle"] != "test":
                continue
            m = re.search(r"(-?\d+)", row["neuer_name"])
            if m is None:
                continue
            by_kurz_id.setdefault(row["kurz_id"], set()).add(int(m.group(1)))
    return by_kurz_id


def _gt_mask_512(holland, crop_config: Optional[dict], image_size: int = 512) -> np.ndarray:
    """Rendert die Holland-Ellipsen als binäre Ringmaske im Modell-Input-Raum.

    Parameters
    ----------
    holland : HollandResult
        Holland-Referenzdaten eines Frames (inner_ellipse/outer_ellipse).
    crop_config : dict or None
        Crop-Konfiguration (crop_center_x/y, crop_width/height), oder None.
    image_size : int, optional
        Zielgröße nach Crop + Resize (Default 512).

    Returns
    -------
    mask : np.ndarray, shape (image_size, image_size)
        Binäre Maske (0/1, uint8) im selben Crop+Resize-Raum wie das
        Modell-Input.
    """
    mask = generate_ring_mask(DEFAULT_IMAGE_SHAPE, holland.inner_ellipse, holland.outer_ellipse)
    if crop_config:
        H, W = mask.shape[:2]
        ccx, ccy = crop_config['crop_center_x'], crop_config['crop_center_y']
        cw, ch = crop_config['crop_width'], crop_config['crop_height']
        x1 = max(0, ccx - cw // 2)
        y1 = max(0, ccy - ch // 2)
        mask = mask[y1:min(H, y1 + ch), x1:min(W, x1 + cw)]
    mask = cv2.resize(mask, (image_size, image_size), interpolation=cv2.INTER_NEAREST)
    return (mask > 127).astype(np.uint8)


@torch.no_grad()
def eval_recording_mixed(
    kurz_id: str,
    test_frame_nrs: set[int],
    checkpoint_path: Path,
    run_index: int,
    method: str,
    out_dir: Path,
    image_size: int = 512,
    batch_size: int = 8,
    num_workers: int = 4,
    device: Optional[torch.device] = None,
) -> dict:
    """Wertet einen Checkpoint (APMT-Teacher oder Supervised) auf den
    Test-Rollen-Frames eines kurz_id aus.

    Lädt Holland-Referenzdaten frisch aus der .mat, filtert Bad Frames,
    generiert die GT-Maske aus den Holland-Ellipsen, führt die Inferenz aus
    und schreibt eine Per-Frame-CSV mit Ellipsenparametern, Mittelpunkt-
    Abweichung und Boundary-IoU.

    Parameters
    ----------
    kurz_id : str
        Kurz-ID der Aufnahme (aufnahmen_registry.csv).
    test_frame_nrs : set of int
        frame_nr-Werte der Test-Rolle laut split_manifest.csv.
    checkpoint_path : Path
        Pfad zum Modell-Checkpoint.
    run_index : int
        Lauf-Nummer, fließt in die CSV-Dateinamen ein.
    method : str
        'sup' oder 'apmt', fließt in die CSV-Dateinamen ein.
    out_dir : Path
        Zielordner für Summary- und Per-Frame-CSV.
    image_size : int, optional
        Netzwerk-Eingabegröße (Default 512).
    batch_size : int, optional
        DataLoader-Batchgröße (Default 8).
    num_workers : int, optional
        DataLoader-Worker (Default 4).
    device : torch.device or None, optional
        Zielgerät; None wählt automatisch (CUDA > MPS > CPU).

    Returns
    -------
    result : dict
        Eine Zeile passend zu evaluate.SUMMARY_COLS (recording, n_frames,
        Segmentierungsmetriken, centroid_dev_*, inference_ms_mean,
        pixel_to_mm, boundary_iou_avg, single_contour_pct).
    """
    device = device or _pick_device()
    frames_dir, mat_path = paths.get_aufnahme(kurz_id)
    out_dir_yang = paths.get_output_dir('yang', frames_dir)
    crop_config, crop_source = load_crop_for_recording(frames_dir, out_dir_yang)

    # ── Holland-Daten + Bad-Frame-Filterung (dieselbe Funktion wie datensplit.py) ──
    holland_all = _load_holland_data(frames_dir, mat_path)
    holland_by_fnr = {h.frame_nr: h for h in holland_all}
    test_holland = [holland_by_fnr[fnr] for fnr in sorted(test_frame_nrs) if fnr in holland_by_fnr]

    n_test_total = len(test_frame_nrs)
    n_missing_holland = n_test_total - len(test_holland)
    if n_missing_holland:
        print(f"  [WARN] {kurz_id}: {n_missing_holland} Test-Frame(s) ohne "
              f"Holland-Eintrag (NaN/Inf-gefiltert) - nicht auswertbar.")

    good_holland = _filter_bad_frames(test_holland)
    n_bad_excluded = len(test_holland) - len(good_holland)
    n_evaluated_target = len(good_holland)

    print(f"\n  {kurz_id} ({frames_dir.name}): "
          f"{n_test_total} Test-Frames laut Manifest, "
          f"{n_bad_excluded} Bad Frames ausgeschlossen (Holland fehlzentriert), "
          f"{n_missing_holland} ohne Holland-Eintrag, "
          f"{n_evaluated_target} werden ausgewertet.")

    holland_lookup = {h.frame_nr: h for h in good_holland}
    good_fnrs = set(holland_lookup)

    if not good_fnrs:
        empty = {
            "recording": kurz_id, "n_frames": 0,
            "accuracy": float("nan"), "precision": float("nan"),
            "recall": float("nan"), "f1": float("nan"), "iou": float("nan"),
            "centroid_dev_mean_px": float("nan"), "centroid_dev_std_px": float("nan"),
            "centroid_dev_mean_mm": float("nan"), "centroid_dev_std_mm": float("nan"),
            "inference_ms_mean": float("nan"), "pixel_to_mm": float("nan"),
            "boundary_iou_avg": float("nan"), "single_contour_pct": float("nan"),
        }
        return empty

    model, ckpt_info = _load_model_from_checkpoint(checkpoint_path, device)
    print(f"  Checkpoint: {ckpt_info}")

    dataset = InferenceDataset(frames_dir, image_size=image_size,
                                crop_config=crop_config, eval_frame_set=good_fnrs)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                         num_workers=num_workers, pin_memory=(device.type == 'cuda'))

    # pixel_to_mm: identisch fuer alle Frames dieser Aufnahme (ein Kalibrierungsfaktor je .mat)
    from kaefigdynamik.io.eval_params import EvalParams
    _params = EvalParams.from_mat(mat_path)
    pixel_to_mm = float(_params.pixel_to_mm) if _params.pixel_to_mm else float("nan")
    _params.close()

    all_metrics = []
    dev_px_list = []
    infer_ms_list = []
    boundary_iou_list = []
    per_frame_rows = []
    n_evaluated = 0
    n_single_contour = 0   # Zähler für single_contour_pct (Summary)

    for batch in loader:
        images = batch['image'].to(device)
        image_ids = batch['image_id']
        B = images.shape[0]

        if device.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred = model(images)
        pred_bin = pred.argmax(dim=1)   # [B, H, W], DD#50
        if device.type == 'cuda':
            torch.cuda.synchronize()
        infer_ms_per_img = (time.perf_counter() - t0) * 1000.0 / B

        gt_masks = np.stack([
            _gt_mask_512(holland_lookup[_parse_frame_nr(iid)], crop_config, image_size)
            for iid in image_ids
        ])
        gt_masks_t = torch.from_numpy(gt_masks).to(device)

        bm = compute_batch_metrics(pred_bin, gt_masks_t)
        all_metrics.append(bm)

        pred_np = pred_bin.cpu().numpy().astype(np.uint8)
        for i in range(B):
            t_fit = time.perf_counter()
            cx_512, cy_512, a_512, b_512, angle_deg = extract_centroid_from_mask(pred_np[i])
            fit_ms = (time.perf_counter() - t_fit) * 1000.0
            total_ms = infer_ms_per_img + fit_ms
            infer_ms_list.append(total_ms)
            n_evaluated += 1

            # Boundary IoU: außerhalb des Timing-Blocks oben berechnet -
            # dieselbe GT-Maske (gt_masks[i]) wie für die Pixel-IoU oben,
            # keine zweite Masken-Erzeugung.
            b_iou, single_contour = boundary_iou(pred_np[i], gt_masks[i], d=1)
            if not np.isnan(b_iou):
                boundary_iou_list.append(b_iou)
            if single_contour:
                n_single_contour += 1

            fnr = _parse_frame_nr(image_ids[i])
            h = holland_lookup[fnr]
            # single_contour ist Teil der Per-Frame-CSV, damit einzelne
            # fragmentierte Frames identifizierbar sind, nicht nur als
            # Summary-Prozentsatz (single_contour_pct bleibt zusätzlich in
            # der Summary erhalten).
            row = {
                "frame_nr": fnr, "x_center": "", "y_center": "",
                "a": "", "b": "", "angle_deg": "",
                "deviation_px": "", "deviation_mm": "",
                "inference_ms": f"{total_ms:.4f}",
                "boundary_iou": f"{b_iou:.4f}" if not np.isnan(b_iou) else "",
                "single_contour": str(single_contour),
            }
            if cx_512 is not None:
                cx_1024, cy_1024 = _centroid_512_to_1024(
                    cx_512, cy_512, crop_config, orig_w=1024, orig_h=1024, image_size=image_size,
                )
                # Halbachsen-Skalierung 512 -> 1024 (crop quadratisch: act_w == act_h),
                # konsistent zu x_center/y_center (dieselbe _centroid_512_to_1024-Skala).
                if crop_config is not None:
                    _x1 = max(0, crop_config['crop_center_x'] - crop_config['crop_width'] // 2)
                    _actw = min(1024, _x1 + crop_config['crop_width']) - _x1
                    _scale = _actw / image_size
                else:
                    _scale = 1024 / image_size
                dev_px = float(np.hypot(cx_1024 - h.outer_ellipse.cx, cy_1024 - h.outer_ellipse.cy))
                dev_px_list.append(dev_px)
                row["x_center"] = f"{cx_1024:.4f}"
                row["y_center"] = f"{cy_1024:.4f}"
                row["a"] = f"{a_512 * _scale:.4f}"
                row["b"] = f"{b_512 * _scale:.4f}"
                row["angle_deg"] = f"{angle_deg:.4f}"
                row["deviation_px"] = f"{dev_px:.4f}"
                if not np.isnan(pixel_to_mm):
                    row["deviation_mm"] = f"{dev_px * pixel_to_mm:.6f}"
            per_frame_rows.append(row)

    assert n_evaluated + n_bad_excluded + n_missing_holland == n_test_total, (
        f"{kurz_id}: ausgewertete Frames ({n_evaluated}) + ausgeschlossene Bad "
        f"Frames ({n_bad_excluded}) + fehlende Holland-Eintraege ({n_missing_holland}) "
        f"!= Test-Gesamtzahl laut Manifest ({n_test_total})."
    )

    # ── Per-Frame CSV (Verteilung) ────────────────────────────────────────────
    perframe_csv = out_dir / f"{kurz_id}_{method}_run{run_index}_perframe.csv"
    perframe_csv.parent.mkdir(parents=True, exist_ok=True)
    _perframe_cols = ["frame_nr", "x_center", "y_center", "a", "b", "angle_deg",
                       "deviation_px", "deviation_mm", "inference_ms", "boundary_iou",
                       "single_contour"]
    with open(perframe_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(_perframe_cols)
        for row in per_frame_rows:
            w.writerow([row[c] for c in _perframe_cols])
    print(f"  Per-Frame CSV: {perframe_csv}")

    # ── Aggregation (SUMMARY_COLS) ────────────────────────────────────────────
    seg = aggregate_metrics(all_metrics)
    dev_arr = np.array(dev_px_list) if dev_px_list else np.array([float("nan")])
    dev_mean_px = float(np.mean(dev_arr))
    dev_std_px = float(np.std(dev_arr))
    dev_mean_mm = dev_mean_px * pixel_to_mm if not np.isnan(pixel_to_mm) else float("nan")
    dev_std_mm = dev_std_px * pixel_to_mm if not np.isnan(pixel_to_mm) else float("nan")
    infer_ms_mean = float(np.mean(infer_ms_list)) if infer_ms_list else float("nan")
    boundary_iou_avg = float(np.mean(boundary_iou_list)) if boundary_iou_list else float("nan")
    single_contour_pct = (n_single_contour / n_evaluated * 100.0) if n_evaluated else float("nan")

    result = {
        "recording": kurz_id,
        "n_frames": n_evaluated,
        **seg,
        "centroid_dev_mean_px": dev_mean_px,
        "centroid_dev_std_px": dev_std_px,
        "centroid_dev_mean_mm": dev_mean_mm,
        "centroid_dev_std_mm": dev_std_mm,
        "inference_ms_mean": infer_ms_mean,
        "pixel_to_mm": pixel_to_mm,
        "boundary_iou_avg": boundary_iou_avg,
        "single_contour_pct": single_contour_pct,
    }
    print(f"  {kurz_id}: IoU={result['iou']:.4f}  "
          f"CentroidDev={dev_mean_px:.3f}+/-{dev_std_px:.3f}px  "
          f"BoundaryIoU={boundary_iou_avg:.4f}  "
          f"SingleContour={single_contour_pct:.1f}%")
    return result


def _resolve_recording_filter(
    requested: Optional[list[str]],
    available: dict[str, set[int]],
) -> list[str]:
    """Löst --recording (wiederholbar) gegen die kurz_ids mit Test-Rolle im Manifest auf.

    Ohne --recording: alle verfügbaren kurz_ids (unverändertes Verhalten).
    Mit --recording: nur die angegebenen, dedupliziert + sortiert.

    Parameters
    ----------
    requested : list of str or None
        Werte von --recording (kurz_ids, ggf. mehrfach), oder None.
    available : dict of str to set of int
        kurz_id -> Test-Frame-Nummern laut Manifest.

    Returns
    -------
    kurz_ids : list of str
        Auszuwertende kurz_ids, sortiert.

    Raises
    ------
    ValueError
        Wenn eine angeforderte kurz_id nicht in available vorkommt.
    """
    if not requested:
        return sorted(available)

    requested_upper = [r.upper() for r in requested]
    unknown = sorted(set(requested_upper) - set(available))
    if unknown:
        raise ValueError(
            f"Unbekannte kurz_id(s) für --recording: {unknown}. "
            f"Gültige kurz_ids mit Test-Rolle im Manifest: {sorted(available)}."
        )
    return sorted(set(requested_upper))


def main(args_list=None) -> None:
    """Parst CLI-Argumente und wertet alle (oder gefilterten) kurz_ids aus.

    Liest split_manifest.csv, ermittelt die Test-Rollen-Frames je kurz_id,
    ruft eval_recording_mixed() für jede auszuwertende Aufnahme auf und
    hängt das Ergebnis an die gemeinsame Summary-CSV an.

    Parameters
    ----------
    args_list : list of str or None, optional
        Argumentliste für Tests; None liest sys.argv.
    """
    parser = argparse.ArgumentParser(description="APMT/Supervised Eval-Runner auf dem Split-Kontrakt")
    parser.add_argument("--method", choices=["sup", "apmt"], required=True)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--split_dir", required=True, type=Path,
                         help="Materialisierter Split-Ordner (enthaelt split_manifest.csv)")
    parser.add_argument("--run_index", required=True, type=int)
    parser.add_argument("--out_dir", type=Path, default=None,
                         help="Default: split_dir")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--recording", action="append", default=None,
                         help="kurz_id gezielt auswerten (wiederholbar: "
                              "--recording C --recording F). Ohne Angabe: alle "
                              "kurz_ids mit Test-Rolle im Manifest (unveraendert).")
    args = parser.parse_args(args_list)

    out_dir = args.out_dir or args.split_dir
    manifest_path = args.split_dir / "split_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"split_manifest.csv nicht gefunden: {manifest_path}")

    test_frames_by_kurz_id = _read_manifest_test_frames(manifest_path)
    if not test_frames_by_kurz_id:
        raise RuntimeError(f"Keine rolle=='test'-Zeilen in {manifest_path}.")

    kurz_ids_to_eval = _resolve_recording_filter(args.recording, test_frames_by_kurz_id)

    device = _pick_device()
    print(f"Geraet: {device}")
    print(f"Split-Ordner: {args.split_dir}")
    print(f"kurz_ids mit Test-Frames: {sorted(test_frames_by_kurz_id)}")
    if args.recording:
        print(f"--recording-Filter aktiv: {kurz_ids_to_eval}")

    summary_csv = out_dir / f"yang_eval_summary_{args.method}_run{args.run_index}.csv"

    for kurz_id in kurz_ids_to_eval:
        result = eval_recording_mixed(
            kurz_id=kurz_id,
            test_frame_nrs=test_frames_by_kurz_id[kurz_id],
            checkpoint_path=args.checkpoint,
            run_index=args.run_index,
            method=args.method,
            out_dir=out_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
        )
        append_summary_row(
            {**result, "run_index": args.run_index, "eval_split": "mixed_test"},
            summary_csv,
        )

    print(f"\nFertig. Summary: {summary_csv}")


if __name__ == "__main__":
    main()
