"""
diagnose_teacher.py – APMT Teacher Pseudo-Label-Diagnostik (DIAG-1)
=====================================================================

Diagnostiziert die Pseudo-Label-Qualitaet des APMT-Teachers auf der
Target-Domain, um die Ursache fuer das L_adapt-Plateau (siehe CLAUDE.md
DIAG-1) einzugrenzen:
    (A) Label-Qualitaet    – Pseudo-Labels sind inhaltlich falsch
    (B) Threshold-Filterung – tau_c filtert die Kaefig-Klasse fast komplett raus
    (C) Gradient-Kraft      – Signal ist brauchbar, aber L_adapt zu flach gewichtet

Implementierungsstand (siehe CLAUDE.md "DIAG-1: diagnose_teacher.py"):
    DIAG-1a  Checkpoint-Loading + tau_c-Rekonstruktion aus threshold_state (Gl. 7)  [ERLEDIGT]
    DIAG-1b  Target-Train-Frames laden via CageBearingDataset (frame_selection_seed) [ERLEDIGT]
    DIAG-1c  Teacher-Inferenz pro Checkpoint, Pseudo-Labels + mask_valid            [ERLEDIGT]
    DIAG-1d  Per-Klasse Precision/Recall (ungefiltert + gefiltert)                  [ERLEDIGT]
    DIAG-1e  tau_c + valid_ratio pro Klasse loggen                                  [ERLEDIGT]
    DIAG-1f  CSV-Output schreiben                                                   [ERLEDIGT]

T9 (Yang-Reproduktion, siehe CLAUDE.md T7-T9): Kompatibilität mit den seit
T1-T8 geänderten training_apmt.py-Interna verifiziert/nachgezogen:
    - DIAG-1b nutzt jetzt select_target_split()/frame_selection_seed (T5)
      statt split_dataset()/split_seed (identisches Ergebnis nur bei Läufen
      NACH T5 – siehe load_target_train_dataset()-Docstring).
    - --epochs-Default an checkpoint_every=10 über 600 Epochen angepasst
      (10 40 80 -> 10 100 300 600, T7).
    - Checkpoint-Dateiformat (teacher_state_dict/threshold_state/epoch) ist
      durch T1-T8 unverändert geblieben – kein Anpassungsbedarf in
      load_teacher_checkpoint().

Nicht anfassen: model.py, training_apmt.py, dataset.py – nur Imports nutzen.

T15 (DD#58-Migration, Mixed-Ansatz): bewusst NICHT auf target_test_manifest.csv
umgestellt, obwohl CLAUDE.md dieses Modul unter den "5 Konsumenten" auflistet.
load_target_train_dataset() rekonstruiert die TRAIN-Menge (1000 Frames, fuer
Pseudo-Label-Diagnostik auf Frames, die der Teacher tatsaechlich gesehen hat) –
nicht die Test-Menge, um die es bei DD#58 eigentlich ging. Ausserdem ist die
Funktion bewusst pro Checkpoint parametrisiert (frame_selection_seed/
n_target_val_frames aus run_config, mit Fallback-Pfad fuer Checkpoints aus
Laeufen vor T5) – ein einzelnes statisches Manifest wuerde diese Flexibilitaet
verlieren. select_target_split() wird hier bereits korrekt verwendet (T9-Fix);
es gibt keine Divergenz zu training_apmt.py zu schliessen.

Reine Analyse/Diagnostik – kein Unit-Test, keine Assertions. Laeuft auf
echten Checkpoints + echten Aufnahmen (nicht Teil von `python -m pytest
Yang_Algorithmus/tests/`).

Aufruf aus Projektwurzel (almahalli_thesis/):
    python -m Yang_Algorithmus.tools.diagnose_teacher \
        --run_dir Yang_Algorithmus/experiments/sam_unet_apmt/B_nach_A/run1_seed1 \
        --target_tif_dir "D:/Masterthesis/Ausgewertete_Bilder/GMNL_127N_6-5k_noAir_001_OK"

    Optionale Flags:
        --epochs 10 100 300 600   Checkpoint-Epochen (Default: 10 100 300 600,
                                   T9 – an checkpoint_every=10/600 Epochen des
                                   Yang-Repro-Umfangs angepasst, vormals 10 40 80
                                   fuer den alten 80-Epochen-Umfang)
        --output_csv <pfad>       Ziel-CSV (Default: <run_dir>/diagnose_teacher.csv)

    --target_tif_dir muss auf BASE_TIF_DIR/<target_recording> zeigen (siehe
    'target_recording' in <run_dir>/config.json) – sonst Split-Mismatch-Warnung.



    DEFINITION:

    valid_ratio_alle = alle Pixel in Training Target Domain auf ein Vektor sortiert.
    Vergleicht die Konfidenz mit dem tau_c_klasse. Jede Pixel weißt schon mit welchem Threshold verglichen werden
    Ist die Konfidenz über den ents. Thresholds, dann ist True , sonst falsch. Prozentual wird berechnet zwischen valide Pixels durch alle Pixels
    Drawback: Keine kräftige Aussage über die Güte der Segmentierung auf Käfig. Wenn der Threshold das Problem wäre, dann ist es ein Mull

    cage_pred_ratio = alle Pixel in Training Target Domain auf ein Vektor sortiert. 
    Über die Konfidenz wird durch argmax die maximalen Wert von beider Klassen genommen und sagen welche Käfigmaske sind.
    Prozentuell rechnet sich der Anteil der Pixels, die zum Käfig gehört durch alle Pixels. Durch Klassen Imbalance sind diese Auswertung ein Mull
    
    valid_ratio_klasse(bg auch cage) = alle Pixels in Training Target Domain auf ein Vektor sortiert. 
    Durch Konfidenz und argmax wird die Klasse zugeordnet. Vergleich mit Threshold ents.Klasse wird der Anteil der Pixels über den Threshold reingefiltert
    Anteil der gefilterte Pixels durch die Konfidenz pronzetual über alle Klasse-Pixels berechnet.

"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, Subset

from Yang_Algorithmus.pipeline.dataset import CageBearingDataset
from Yang_Algorithmus.pipeline.model import SAMUNet
from Yang_Algorithmus.pipeline.training_apmt import APMTTrainer, select_target_split
from Yang_Algorithmus.tools.crop_selector import load_crop_for_recording
from paths import BASE_TIF_DIR, get_output_dir


# ===========================================================================
# DIAG-1a: GERAET + RUN-CONFIG
# ===========================================================================

def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def load_run_config(run_dir: Path) -> dict:
    """
    Laedt config.json aus dem Run-Ordner (geschrieben von write_run_config,
    training_utils.py, DD#48). Liefert Architektur-Hyperparameter
    (n_classes, base_channels, use_sam) sowie source_recording/target_recording.
    """
    config_path = run_dir / 'config.json'
    if not config_path.exists():
        raise FileNotFoundError(
            f"config.json nicht gefunden in {run_dir}. "
            "Run-Ordner muss aus einem run.py --mode apmt/wsmt Lauf stammen "
            "(write_run_config() in training_utils.py, DD#48)."
        )
    with open(config_path, encoding='utf-8') as f:
        return json.load(f)


# ===========================================================================
# DIAG-1a: CHECKPOINT-LOADING + TAU_C-REKONSTRUKTION (Gl. 7)
# ===========================================================================

def reconstruct_tau_c(threshold_state: dict) -> torch.Tensor:
    """
    Rekonstruiert die adaptiven Per-Klassen-Thresholds tau^c_t aus dem in
    einem Checkpoint gespeicherten threshold_state (Gl. 7, siehe
    training_apmt.py APMTTrainer.update_thresholds):

        tau_c[c] = (p_c_t[c] / max_c(p_c_t)) * tau_t

    Reine Rekonstruktion aus einem bereits per EMA aktualisierten Zustand –
    im Gegensatz zu APMTTrainer.update_thresholds() wird hier KEIN neues
    EMA-Update durchgefuehrt (kein neuer Batch, nur der gespeicherte Stand).

    Parameter
    ---------
    threshold_state : dict mit 'tau_t' (float) und 'p_c_t' (Tensor[C])
                       – Format identisch zu APMTTrainer.threshold_state.

    Rueckgabe
    ---------
    tau_c : Tensor[C] auf CPU, float32
    """
    tau_t = float(threshold_state['tau_t'])
    p_c_t = threshold_state['p_c_t'].clone().float()
    return (p_c_t / p_c_t.max()) * tau_t


def load_teacher_checkpoint(
    checkpoint_path: Path,
    run_config: dict,
    device: torch.device,
) -> tuple[SAMUNet, dict, int | str]:
    """
    Laedt Teacher-Gewichte + Threshold-Zustand aus einem APMT-Checkpoint.

    Architektur-Hyperparameter (n_classes, base_channels, use_sam) kommen
    aus der Run-config.json (DD#48) statt aus dem Checkpoint selbst – ein
    APMT-Checkpoint speichert nur state_dicts + threshold_state + Metadaten
    (siehe training_apmt.py::_run_loop save_checkpoint-Aufrufe).

    Rueckgabe
    ---------
    (model, threshold_state, epoch) – model ist bereits .eval() auf device.
    """
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint nicht gefunden: {checkpoint_path}")

    ckpt = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    if 'teacher_state_dict' not in ckpt:
        raise KeyError(
            f"{checkpoint_path} enthaelt keinen 'teacher_state_dict' - "
            "kein APMT-Checkpoint (siehe training_apmt.py::save_checkpoint-Aufrufe)."
        )

    model = SAMUNet(
        in_channels=3,
        n_classes=int(run_config.get('n_classes', 2)),
        base=int(run_config.get('base_channels', 16)),
        use_sam=bool(run_config.get('use_sam', True)),
    ).to(device)
    model.load_state_dict(ckpt['teacher_state_dict'])
    model.eval()

    threshold_state = ckpt['threshold_state']
    epoch = ckpt.get('epoch', '?')
    return model, threshold_state, epoch


# ===========================================================================
# DIAG-1b: TARGET-TRAIN-FRAMES (CageBearingDataset, identischer split_seed)
# ===========================================================================

def load_target_train_dataset(
    run_config: dict,
    target_tif_dir: Path,
) -> tuple[CageBearingDataset, list[int]]:
    """
    Rekonstruiert exakt die Target-Train-Teilmenge (1000 Frames), die
    APMTTrainer.train() als unlabeled Pseudo-Label-Input verwendet hat
    (build_target_val_loader(), T1/T2/T5, training_apmt.py::train()):

        target_ds = CageBearingDataset(target_tif_dir, augment=False, crop_config=...)
        train_idx, val_idx, test_idx = select_target_split(
            len(target_ds), train_count=1000, val_count=n_target_val_frames,
            seed=frame_selection_seed)

    T9 (Kompatibilität mit T1–T7): vor T5 wurde hierfür split_dataset()
    (seed=split_seed) verwendet – select_target_split() zieht per
    rng.choice(N, size=N, replace=False) eine ANDERE Permutation als
    split_dataset()s rng.permutation(N), selbst bei identischem Seed-Wert
    (empirisch verifiziert: keine Übereinstimmung). Für Checkpoints aus
    Läufen VOR T5 (config.json ohne 'frame_selection_seed') fällt dieser
    Code auf split_seed als Selection-Seed zurück, rekonstruiert dann aber
    NICHT mehr exakt dieselbe historische Trainingsmenge – akzeptabel, da
    diagnose_teacher.py reine Diagnostik ist (kein Unit-Test, siehe Modul-
    Docstring) und der alte Split-Codepfad nicht dauerhaft parallel gepflegt
    werden soll. Für Checkpoints aus T10-Läufen (nach T5) ist die
    Rekonstruktion exakt.

    Im Gegensatz zu training_apmt.py (das fuer den unlabeled Input das
    maskenlose UnlabeledCageDataset nutzt) liefert CageBearingDataset hier
    zusaetzlich die Holland-GT-Maske je Frame – noetig fuer die Precision/
    Recall-Auswertung in DIAG-1d.

    Crop-Konfiguration: identisch zu run.py::main() – wird ueber die
    SOURCE-Aufnahme geladen (load_crop_for_recording(source_dir, ...), DD#29)
    und unveraendert auf das Target-Dataset angewendet. Das ist Bestands-
    verhalten aus run.py (nicht diagnose_teacher-spezifisch): die Crop-Region
    stammt aus einer globalen bzw. Source-spezifischen crop_config.json,
    nicht aus einer Target-eigenen.

    Parameter
    ---------
    run_config      : dict aus load_run_config() – liefert frame_selection_seed
                       (Fallback: split_seed), n_target_val_frames (Fallback: 30)
                       und source_recording (fuer die Crop-Auflösung)
    target_tif_dir  : Pfad zur Target-Aufnahme (TIF-Ordner)

    Rueckgabe
    ---------
    (target_ds, train_indices) – target_ds liefert je Sample
    {'image': [3,512,512], 'mask': [512,512], 'meta': {...}} im 512-Crop-Raum;
    train_indices sind die target_ds-Indices der 1000 Trainings-Frames
    (identisch zur Teacher-Trainingsmenge, sofern frame_selection_seed +
    Datenlage unveraendert sind).
    """
    frame_selection_seed = int(run_config.get('frame_selection_seed', run_config['split_seed']))
    n_target_val_frames = int(run_config.get('n_target_val_frames', 30))
    source_recording = run_config.get('source_recording')
    target_recording = run_config.get('target_recording')

    if target_recording and target_tif_dir.name != target_recording:
        print(
            f"  [WARN] --target_tif_dir ({target_tif_dir.name!r}) weicht von "
            f"run_config['target_recording'] ({target_recording!r}) ab. "
            "Der rekonstruierte Split entspricht dann NICHT der Trainingsmenge."
        )
    if 'frame_selection_seed' not in run_config:
        print(
            "  [WARN] 'frame_selection_seed' fehlt in config.json (Lauf vor T5) - "
            f"Fallback auf split_seed={frame_selection_seed}. Die rekonstruierte "
            "Trainingsmenge entspricht dann NICHT exakt dem historischen Split "
            "(select_target_split() != split_dataset(), siehe Docstring)."
        )

    crop_config = None
    if source_recording:
        source_dir = BASE_TIF_DIR / source_recording
        output_dir = get_output_dir('yang', source_dir)
        crop_config, crop_source = load_crop_for_recording(source_dir, output_dir)
        if crop_config is not None:
            print(
                f"  Crop (ueber Source {source_recording!r}, Quelle={crop_source}): "
                f"cx={crop_config['crop_center_x']} cy={crop_config['crop_center_y']}  "
                f"{crop_config['crop_width']}x{crop_config['crop_height']} px"
            )
    if crop_config is None:
        print(
            "  [WARN] Keine crop_config gefunden - Vollbild-Resize wird verwendet "
            "(ggf. inkonsistent zum Original-Training)."
        )

    target_ds = CageBearingDataset(
        tif_dir=target_tif_dir, image_size=512,
        augment=False, crop_config=crop_config,
    )
    train_idx, val_idx, test_idx = select_target_split(
        len(target_ds), train_count=1000, val_count=n_target_val_frames,
        seed=frame_selection_seed,
    )
    print(
        f"  Target-Dataset: {len(target_ds)} valide Frames gesamt, "
        f"{len(train_idx)} Train / {len(val_idx)} Val / {len(test_idx)} Test "
        f"(frame_selection_seed={frame_selection_seed})"
    )

    return target_ds, train_idx


# ===========================================================================
# DIAG-1c: TEACHER-INFERENZ + PSEUDO-LABELS (Algorithm 1, Lines 15–16)
# ===========================================================================

@torch.no_grad()
def run_teacher_inference(
    model: SAMUNet,
    target_ds: CageBearingDataset,
    train_indices: list,
    tau_c: torch.Tensor,
    device: torch.device,
    temperature: float = 1.0,
    batch_size: int = 8,
) -> dict:
    """
    Teacher-Inferenz auf allen Target-Train-Frames (DIAG-1c).

    Wiederverwendet APMTTrainer.generate_pseudo_labels() 1:1 (Algorithm 1,
    Lines 15–16 – Softmax auf Teacher-Output, argmax -> Hard Pseudo-Label,
    max-Konfidenz je Pixel, mask_valid = max_q > tau_c[pred_class]) statt
    die Formel hier zu duplizieren. generate_pseudo_labels() ist zustandslos
    bzgl. self (reine Funktion der Argumente) – die APMTTrainer-Instanz dient
    nur als Aufrufkontext, es wird kein Trainingszustand (Threshold-EMA,
    Optimizer) benutzt oder veraendert.

    Bewusst OHNE weak_augment-Rotation aus dem Trainingsloop (Algorithm 1,
    Line 13): die Diagnose braucht Pseudo-Labels im selben, unrotierten
    Koordinatenraum wie die Holland-GT-Maske aus target_ds, damit DIAG-1d
    direkt pixelweise vergleichen kann. Das entspricht denselben (Crop-,
    aber nicht Rotations-)transformierten Bildern, die der Teacher waehrend
    des Trainings tatsaechlich gesehen hat.

    Parameter
    ---------
    model         : Teacher-SAMUNet (.eval(), auf device) aus load_teacher_checkpoint()
    target_ds     : CageBearingDataset (Target-Aufnahme, augment=False)
    train_indices : Dataset-Indices der Target-Train-Teilmenge (aus load_target_train_dataset())
    tau_c         : Tensor[C] – adaptive Per-Klassen-Thresholds (aus reconstruct_tau_c())
    temperature   : Softmax-Temperatur T (run_config['temperature'], Default 1.0)
    batch_size    : Batchgroesse fuer die Inferenzschleife

    Rueckgabe
    ---------
    dict mit CPU-Tensoren ueber ALLE Train-Frames konkateniert (Reihenfolge
    identisch zu image_ids). Speichersparend typisiert (uint8 statt int64
    fuer die beiden binaeren Masken) – bei 1000 Frames a 512x512 sind das
    sonst mehrere GB pro Checkpoint (float32/int64 * 1000*512*512):
        'pred_class' : (N, H, W) uint8   – argmax Hard Pseudo-Label (yhat), {0,1}
        'max_q'      : (N, H, W) float32 – Konfidenz der Vorhersage
        'mask_valid' : (N, H, W) bool    – max_q > tau_c[pred_class]
        'gt_mask'    : (N, H, W) uint8   – Holland-GT (aus CageBearingDataset), {0,1}
        'image_ids'  : list[str]         – Dateinamen, Frame-Reihenfolge

    Die volle Softmax-Verteilung 'q' wird NICHT zurueckgegeben (nur transient
    pro Batch fuer max_q genutzt) – bei n_classes=2 ist Kanal 0 = 1-Kanal 1,
    liefert also keine zusaetzliche Information gegenueber max_q/pred_class,
    wuerde den Speicherbedarf aber verdoppeln.
    """
    loader = DataLoader(
        Subset(target_ds, train_indices),
        batch_size=batch_size, shuffle=False, num_workers=0,
    )

    # duck-typing-kompatibles Config-Objekt (APMTTrainer.__init__ braucht nur
    # config.n_classes fuer die Threshold-Init – hier ungenutzt, da tau_c
    # bereits fertig rekonstruiert uebergeben wird).
    trainer_stub = APMTTrainer(SimpleNamespace(n_classes=tau_c.shape[0]), device)

    pred_class_all, max_q_all, mask_valid_all, gt_all = [], [], [], []
    image_ids: list = []

    for batch in loader:
        images  = batch['image'].to(device)   # (B,3,H,W)
        gt_mask = batch['mask']                # (B,H,W) int64, CPU

        teacher_out = model(images)            # sigmoid, (B,C,H,W)
        yhat, q, mask_valid = trainer_stub.generate_pseudo_labels(teacher_out, tau_c, temperature)
        max_q = q.max(dim=1).values

        pred_class_all.append(yhat.to(torch.uint8).cpu())
        max_q_all.append(max_q.cpu())
        mask_valid_all.append(mask_valid.cpu())
        gt_all.append(gt_mask.to(torch.uint8))
        image_ids.extend(batch['meta']['image_id'])

        del images, gt_mask, teacher_out, yhat, q, mask_valid, max_q

    return {
        'pred_class': torch.cat(pred_class_all, dim=0),
        'max_q':      torch.cat(max_q_all, dim=0),
        'mask_valid': torch.cat(mask_valid_all, dim=0),
        'gt_mask':    torch.cat(gt_all, dim=0),
        'image_ids':  image_ids,
    }


# ===========================================================================
# DIAG-1d: PER-KLASSE PRECISION/RECALL (ungefiltert + mask_valid-gefiltert)
# ===========================================================================

_CLASS_NAMES = {0: 'bg', 1: 'cage'}


def _precision_recall(tp: int, fp: int, fn: int) -> tuple[float, float]:
    """
    NaN statt 0, wenn der Nenner 0 ist (z.B. Klasse gar nicht vorhergesagt/
    vorhanden) – ein geclamptes 0 wuerde "instabil/undefiniert" (CLAUDE.md-
    Testkriterium fuer valid_ratio_cage ≈ 0) als falsch-eindeutiges Ergebnis
    vortaeuschen.
    """
    precision = tp / (tp + fp) if (tp + fp) > 0 else float('nan')
    recall    = tp / (tp + fn) if (tp + fn) > 0 else float('nan')
    return precision, recall


def _confusion_precision_recall(pred: torch.Tensor, gt: torch.Tensor) -> dict:
    """TP/FP/FN + Precision/Recall pro Klasse (bg/cage) auf den uebergebenen (bereits ggf. gefilterten) Pixeln."""
    out = {}
    for c, name in _CLASS_NAMES.items():
        pred_c = pred == c
        gt_c   = gt == c
        tp = int((pred_c & gt_c).sum().item())
        fp = int((pred_c & ~gt_c).sum().item())
        fn = int((~pred_c & gt_c).sum().item())
        out[name] = _precision_recall(tp, fp, fn)
    return out


def compute_diag_metrics(result: dict) -> dict:
    """
    DIAG-1d: Per-Klasse Precision/Recall (ungefiltert + mask_valid-gefiltert)
    + Per-Klasse valid_ratio, aus dem Rueckgabe-Dict von run_teacher_inference().

    Klassen fix {0: Hintergrund ('bg'), 1: Kaefig ('cage')} – n_classes=2
    projektweit (DD).

    UNGEFILTERT: TP/FP/FN ueber ALLE Pixel (pred_class vs. gt_mask).
    GEFILTERT:   TP/FP/FN nur ueber Pixel mit mask_valid=True – exakt die
                 Teilmenge, die tatsaechlich in L_adapt einfliesst
                 (Algorithm 1, Line 20; training_apmt.py::compute_rectified_loss
                 mittelt ebenfalls nur ueber mask_valid=True Pixel).

    valid_ratio pro Klasse c = Anteil valider Pixel UNTER den als c
    vorhergesagten Pixeln (mask_valid[pred_class==c].mean()) – dieselbe
    Indizierung wie mask_valid selbst (generate_pseudo_labels:
    pixel_tau = tau_c[pred_class]).

    Parameter
    ---------
    result : dict aus run_teacher_inference() – verwendet 'pred_class',
             'gt_mask', 'mask_valid'.

    Rueckgabe
    ---------
    dict, CSV-kompatibel (DIAG-1f-Schema aus CLAUDE.md):
        valid_ratio_bg, valid_ratio_cage,
        precision_bg_all, recall_bg_all, precision_cage_all, recall_cage_all,
        precision_bg_filtered, recall_bg_filtered,
        precision_cage_filtered, recall_cage_filtered
    """
    pred  = result['pred_class'].reshape(-1)
    gt    = result['gt_mask'].reshape(-1)
    valid = result['mask_valid'].reshape(-1)

    out: dict = {}

    # valid_ratio pro Klasse (ueber die vorhergesagte Klasse indiziert)
    for c, name in _CLASS_NAMES.items():
        sel = pred == c
        n = int(sel.sum().item())
        out[f'valid_ratio_{name}'] = valid[sel].float().mean().item() if n > 0 else float('nan')

    for name, (p, r) in _confusion_precision_recall(pred, gt).items():
        out[f'precision_{name}_all'] = p
        out[f'recall_{name}_all']    = r

    pred_f = pred[valid]
    gt_f   = gt[valid]
    for name, (p, r) in _confusion_precision_recall(pred_f, gt_f).items():
        out[f'precision_{name}_filtered'] = p
        out[f'recall_{name}_filtered']    = r

    return out


# ===========================================================================
# DIAG-1e: EPOCH-RECORD (tau_c + valid_ratio + Precision/Recall, CSV-Schema)
# ===========================================================================

CSV_FIELDS = [
    'epoch', 'tau_c_bg', 'tau_c_cage',
    'valid_ratio_bg', 'valid_ratio_cage',
    'precision_bg_all', 'recall_bg_all',
    'precision_cage_all', 'recall_cage_all',
    'precision_bg_filtered', 'recall_bg_filtered',
    'precision_cage_filtered', 'recall_cage_filtered',
]


def build_epoch_record(epoch: int, tau_c: torch.Tensor, metrics: dict) -> dict:
    """
    DIAG-1e: konsolidiert tau_c (DIAG-1a) + Precision/Recall/valid_ratio
    (DIAG-1d) zu einer Zeile im CSV-Schema aus CLAUDE.md (DIAG-1f):

        epoch, tau_c_bg, tau_c_cage,
        valid_ratio_bg, valid_ratio_cage,
        precision_bg_all, recall_bg_all, precision_cage_all, recall_cage_all,
        precision_bg_filtered, recall_bg_filtered,
        precision_cage_filtered, recall_cage_filtered

    Eine Zeile pro Checkpoint-Epoche – DIAG-1f schreibt spaeter nur noch
    CSV_FIELDS ueber eine Liste dieser Records in eine Datei (csv.DictWriter).

    Parameter
    ---------
    epoch   : angeforderte Checkpoint-Epoche (CLI --epochs Wert)
    tau_c   : Tensor[2] aus reconstruct_tau_c()
    metrics : dict aus compute_diag_metrics()

    Rueckgabe
    ---------
    dict mit exakt den Keys aus CSV_FIELDS (Reihenfolge = Spaltenreihenfolge).
    """
    record = {
        'epoch':      epoch,
        'tau_c_bg':   float(tau_c[0]),
        'tau_c_cage': float(tau_c[1]),
        **metrics,
    }
    return {k: record[k] for k in CSV_FIELDS}


def print_summary_table(records: list) -> None:
    """DIAG-1e: konsolidierte Uebersicht ueber alle Checkpoint-Epochen (Trend-Check)."""
    print(f"\n  {'-'*90}")
    print(f"  {'epoch':>5} | {'tau_c_bg':>8} | {'tau_c_cage':>10} | "
          f"{'vr_bg':>6} | {'vr_cage':>7} | {'prec_cage_all':>13} | {'rec_cage_all':>12} | "
          f"{'prec_cage_filt':>14} | {'rec_cage_filt':>13}")
    for r in records:
        print(
            f"  {r['epoch']:5d} | {r['tau_c_bg']:8.4f} | {r['tau_c_cage']:10.4f} | "
            f"{r['valid_ratio_bg']:6.4f} | {r['valid_ratio_cage']:7.4f} | "
            f"{r['precision_cage_all']:13.4f} | {r['recall_cage_all']:12.4f} | "
            f"{r['precision_cage_filtered']:14.4f} | {r['recall_cage_filtered']:13.4f}"
        )


# ===========================================================================
# DIAG-1f: CSV-OUTPUT
# ===========================================================================

def write_diag_csv(records: list, output_csv: Path) -> None:
    """
    DIAG-1f: schreibt die Checkpoint-Records (DIAG-1e, CSV_FIELDS-Schema) in
    eine CSV-Datei – eine Zeile pro Checkpoint-Epoche.

    Parameter
    ---------
    records    : list[dict] aus build_epoch_record(), ein Eintrag pro Epoche
    output_csv : Zielpfad; Elternordner wird bei Bedarf angelegt.
    """
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for r in records:
            writer.writerow(r)
    print(f"\n  CSV geschrieben: {output_csv}  ({len(records)} Zeilen)")


# ===========================================================================
# CLI
# ===========================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="APMT Teacher Pseudo-Label-Diagnostik (DIAG-1, siehe CLAUDE.md)"
    )
    p.add_argument('--run_dir', type=Path, required=True,
                   help="Pfad zum APMT-Run-Ordner (enthaelt checkpoints/ + config.json), "
                        "z.B. Yang_Algorithmus/experiments/sam_unet_apmt/B_nach_A/run1_seed1")
    p.add_argument('--epochs', type=int, nargs='+', default=[10, 100, 300, 600],
                   help="Checkpoint-Epochen, die geladen werden (default: 10 100 300 600, "
                        "T9 – angepasst an checkpoint_every=10 ueber 600 Epochen)")
    p.add_argument('--target_tif_dir', type=Path, required=True,
                   help="Pfad zur Target-Aufnahme (TIF-Ordner), fuer DIAG-1b (Dataset-Loading)")
    p.add_argument('--output_csv', type=Path, default=None,
                   help="Zielpfad der Ergebnis-CSV (default: <run_dir>/diagnose_teacher.csv)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = _select_device()
    print(f"  Geraet: {device}")

    run_config = load_run_config(args.run_dir)
    print(f"  Run-Config geladen: {args.run_dir / 'config.json'}")
    print(
        f"  mode={run_config.get('mode')}  n_classes={run_config.get('n_classes')}  "
        f"base_channels={run_config.get('base_channels')}  use_sam={run_config.get('use_sam')}"
    )
    print(
        f"  source_recording={run_config.get('source_recording')}  "
        f"target_recording={run_config.get('target_recording')}"
    )

    target_ds, train_indices = load_target_train_dataset(run_config, args.target_tif_dir)
    sample = target_ds[train_indices[0]]
    print(
        f"  Sample-Check: image={tuple(sample['image'].shape)}  "
        f"mask={tuple(sample['mask'].shape)}  "
        f"mask_classes={sorted(sample['mask'].unique().tolist())}  "
        f"image_id={sample['meta']['image_id']!r}"
    )

    checkpoint_dir = args.run_dir / 'checkpoints'
    temperature = float(run_config.get('temperature', 1.0))
    records: list = []

    for epoch in args.epochs:
        ckpt_path = checkpoint_dir / f"checkpoint_epoch_{epoch:04d}.pt"
        model, threshold_state, ckpt_epoch = load_teacher_checkpoint(ckpt_path, run_config, device)
        tau_c = reconstruct_tau_c(threshold_state)
        tau_t = float(threshold_state['tau_t'])

        print(
            f"\n  Epoche {epoch:4d} (Checkpoint-Epoch={ckpt_epoch}) | "
            f"tau_t={tau_t:.4f} | tau_c_bg={tau_c[0]:.4f}  tau_c_cage={tau_c[1]:.4f}"
        )

        result = run_teacher_inference(
            model, target_ds, train_indices, tau_c, device, temperature=temperature,
        )
        n_px = result['pred_class'].numel()
        valid_ratio_all = result['mask_valid'].float().mean().item()
        cage_pred_ratio = (result['pred_class'] == 1).float().mean().item()
        print(
            f"    Sanity: {len(result['image_ids'])} Frames, {n_px} Pixel gesamt | "
            f"valid_ratio(alle)={valid_ratio_all:.4f} | cage_pred_ratio={cage_pred_ratio:.4f}"
        )

        metrics = compute_diag_metrics(result)
        print(
            f"    {'Klasse':>6} | {'valid_ratio':>11} | "
            f"{'prec_all':>8} | {'rec_all':>8} | {'prec_filt':>9} | {'rec_filt':>8}"
        )
        for name in ('bg', 'cage'):
            print(
                f"    {name:>6} | {metrics[f'valid_ratio_{name}']:11.4f} | "
                f"{metrics[f'precision_{name}_all']:8.4f} | {metrics[f'recall_{name}_all']:8.4f} | "
                f"{metrics[f'precision_{name}_filtered']:9.4f} | {metrics[f'recall_{name}_filtered']:8.4f}"
            )

        records.append(build_epoch_record(epoch, tau_c, metrics))

        # Jeder result-Dict + Modell haelt mehrere Hundert MB bis GB (1000 Frames
        # a 512x512, siehe run_teacher_inference-Docstring). Ohne explizite
        # Freigabe zwischen Checkpoints summiert sich das ueber mehrere Epochen.
        del model, result
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    print_summary_table(records)

    output_csv = args.output_csv or (args.run_dir / 'diagnose_teacher.csv')
    write_diag_csv(records, output_csv)


if __name__ == '__main__':
    main()
