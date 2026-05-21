"""
mat_loader.py Skripte
===============================================================

Dieses Modul stellt bereit:
    explore_mat(mat_path)   → Struktur einer .mat Datei ausgeben (Debug/Überblick)
    load_mat(mat_path)      → vollständiges Laden aller evalParam-Felder
    close_mat(mat_data)     → h5py-Datei sauber schließen

Verwendung in anderen Skripten:
    from mat_loader import explore_mat, load_mat, close_mat
"""

import os
import numpy as np
import h5py


# ===========================================================================
# ÖFFENTLICHE API
# ===========================================================================

def explore_mat(mat_path, verbose=True):
    """
    Listet die direkten Kinder von evalParam im Terminal auf.

    Zeigt pro Feld: Name, Typ (GROUP / DS) und bei Datasets
    zusätzlich Shape und Dtype – eine Zeile pro Eintrag.

    Parameter
    ----------
    mat_path : str
        Pfad zur .mat Datei.
    verbose : bool
        True  → Ausgabe direkt ins Terminal (print).
        False → Nur Rückgabe als String (kein print).

    Rückgabe
    --------
    str
        Liste als mehrzeiliger String.
    """
    lines = []

    with h5py.File(mat_path, "r") as f:
        lines.append("=" * 60)
        lines.append(f"Datei     : {os.path.basename(mat_path)}")

        if "evalParam" not in f:
            lines.append("⚠  'evalParam' nicht gefunden.")
            lines.append(f"Root-Keys : {[k for k in f.keys() if not k.startswith('#')]}")
            lines.append("=" * 60)
        else:
            ep = f["evalParam"]
            lines.append(f"evalParam – {len(ep)} Felder:")
            lines.append("=" * 60)
            for key in ep.keys():
                obj = ep[key]
                if isinstance(obj, h5py.Group):
                    lines.append(f"  [GROUP]  evalParam/{key}")
                elif isinstance(obj, h5py.Dataset):
                    lines.append(
                        f"  [DS]     evalParam/{key}"
                        f"  shape={obj.shape}  dtype={obj.dtype}"
                    )

    result = "\n".join(lines)
    if verbose:
        print(result)
    return result


def load_mat(mat_path):
    """
    Lädt eine evalParam.mat Datei (MATLAB v7.3 / HDF5) und extrahiert
    alle relevanten Felder.

    WICHTIG – Datei bleibt geöffnet:
        LazyEdgeMasks liest Frames on-demand und benötigt eine offene
        h5py-Datei. Deshalb wird h5py.File NICHT mit "with" geschlossen.
        Der Aufrufer muss am Ende close_mat(mat_data) aufrufen.

    Koordinatenkonvention (MATLAB-Bild):
        Ursprung oben-links, x → rechts (Spalte), y → unten (Zeile)

    Rückgabe
    --------
    dict mit folgenden Schlüsseln:
        name              – Dateiname (str)
        _h5file           – offenes h5py.File-Objekt (intern, nicht direkt verwenden)
        xBearingCenter    – float oder None
        yBearingCenter    – float oder None
        outer_xCenter     – float64-Array (N_frames,)
        outer_yCenter     – float64-Array (N_frames,)
        outer_radius      – float64-Array (N_frames,)
        inner_xCenter     – float64-Array (N_frames,) oder None
        inner_yCenter     – float64-Array (N_frames,) oder None
        inner_radius      – float64-Array (N_frames,) oder None
        outerCageInnerEdge – LazyEdgeMasks oder None
        innerCageInnerEdge – LazyEdgeMasks oder None
    """
    f = h5py.File(mat_path, "r")

    try:
        if "evalParam" not in f:
            struct_info = explore_mat(mat_path, verbose=False)
            f.close()
            raise KeyError(
                f"'evalParam' nicht in '{os.path.basename(mat_path)}' gefunden.\n\n"
                f"Dateistruktur:\n{struct_info}"
            )

        ep = f["evalParam"]

        # -- Skalare Felder --
        x_bearing = _read_scalar(ep, "xBearingCenter")
        y_bearing = _read_scalar(ep, "yBearingCenter")

        # -- Kreis-Structs --
        outer_group = ep.get("cageNewtonOuter")
        inner_group = ep.get("cageNewtonInner")

        outer_xc, outer_yc, outer_r = _read_circle_struct(outer_group, f)
        inner_xc, inner_yc, inner_r = _read_circle_struct(inner_group, f)

        # -- Kantenpunkt-Masken (lazy, on-demand) --
        outer_edge = _read_edge_masks(ep.get("outerCageInnerEdge"), f)
        inner_edge = _read_edge_masks(ep.get("innerCageInnerEdge"), f)

    except Exception:
        f.close()
        raise

    return {
        "name":               os.path.basename(mat_path),
        "_h5file":            f,
        "xBearingCenter":     x_bearing,
        "yBearingCenter":     y_bearing,
        "outer_xCenter":      outer_xc,
        "outer_yCenter":      outer_yc,
        "outer_radius":       outer_r,
        "inner_xCenter":      inner_xc,
        "inner_yCenter":      inner_yc,
        "inner_radius":       inner_r,
        "outerCageInnerEdge": outer_edge,
        "innerCageInnerEdge": inner_edge,
    }


def close_mat(mat_data):
    """
    Schließt die h5py-Datei die load_mat() offen gelassen hat.

    Sicher aufzurufen auch wenn die Datei schon geschlossen ist.

    Parameter
    ----------
    mat_data : dict
        Rückgabewert von load_mat().
    """
    h5file = mat_data.get("_h5file")
    if h5file is not None and h5file.id.valid:
        h5file.close()


# ===========================================================================
# INTERNE HILFSFUNKTIONEN (nicht direkt von außen verwenden)
# ===========================================================================

def _deref_float_array(ds, f):
    """
    Liest ein HDF5-Dataset (dtype=object, shape=(1,N)) das ein
    Referenz-Array enthält und gibt float64 numpy-Array der Länge N zurück.

    Tatsächliches Format in evalParam.mat:
        ds.shape = (1, 3000), dtype = object
        Jedes Element ist eine HDF5-Referenz auf ein (1,1) float64 Dataset.
    """
    raw  = ds[()]
    flat = raw.flatten()
    result = np.empty(len(flat), dtype=np.float64)
    for i, ref in enumerate(flat):
        ref_native = ref.item() if hasattr(ref, "item") else ref
        result[i] = float(f[ref_native][()].flatten()[0])
    return result


def _read_scalar(group, name):
    """Liest ein skalares Feld (shape=(1,1)) aus einer HDF5-Gruppe. Gibt None zurück wenn nicht vorhanden."""
    if name not in group:
        return None
    return float(group[name][()].flatten()[0])


def _read_circle_struct(group, f):
    """
    Liest xCenter, yCenter, radius aus einer HDF5-Gruppe (MATLAB Struct-Array).

    Gibt drei float64-Arrays der Länge N_frames zurück.
    Gibt (None, None, None) zurück wenn group=None.
    """
    if group is None:
        return None, None, None

    keys_lower = {k.lower(): k for k in group.keys()}

    def read_field(candidates):
        for c in candidates:
            if c in keys_lower:
                return _deref_float_array(group[keys_lower[c]], f)
        raise KeyError(
            f"Feld {candidates} nicht gefunden. "
            f"Verfügbare Felder: {list(group.keys())}"
        )

    xc = read_field(["xcenter", "x_center", "centerx"])
    yc = read_field(["ycenter", "y_center", "centery"])
    r  = read_field(["radius", "r"])
    return xc, yc, r


def _read_edge_masks(ds, f):
    """
    Liest outerCageInnerEdge / innerCageInnerEdge als LazyEdgeMasks.

    Format: ds.shape = (3000, 1), dtype=object
    Jede Referenz zeigt auf eine sparse 1024x1024 Matrix (CSC) oder Dense-Dataset.

    Gibt None zurück wenn ds=None.
    """
    if ds is None:
        return None

    raw  = ds[()]
    refs = raw.flatten()
    n    = len(refs)

    def load_frame(frame_idx):
        ref = refs[frame_idx]
        if hasattr(ref, "item"):
            ref = ref.item()
        target = f[ref]

        if isinstance(target, h5py.Dataset):
            arr = target[()]
            return arr.reshape(1024, 1024).astype(bool)

        if isinstance(target, h5py.Group):
            tkeys = set(target.keys())
            if {"ir", "jc"}.issubset(tkeys):
                ir_arr = target["ir"][()].flatten().astype(int)
                jc_arr = target["jc"][()].flatten().astype(int)

                H, W = 1024, 1024
                if "MATLAB_sparse" in target.attrs:
                    dims = np.array(target.attrs["MATLAB_sparse"]).flatten()
                    if len(dims) >= 2:
                        H, W = int(dims[0]), int(dims[1])
                    elif len(dims) == 1:
                        H = int(dims[0])
                        W = len(jc_arr) - 1

                mask    = np.zeros((H, W), dtype=bool)
                n_cols  = len(jc_arr) - 1
                for col in range(n_cols):
                    start, end = jc_arr[col], jc_arr[col + 1]
                    if start >= end:
                        continue
                    row_indices = ir_arr[start:end] - 1  # MATLAB 1-basiert → 0-basiert
                    valid = (row_indices >= 0) & (row_indices < H)
                    mask[row_indices[valid], col] = True
                return mask

            raise ValueError(
                f"Frame {frame_idx}: Unbekannte sparse-Struktur. "
                f"Keys: {list(target.keys())}"
            )

        raise ValueError(
            f"Frame {frame_idx}: Unbekannter HDF5-Typ {type(target)}"
        )

    class LazyEdgeMasks:
        """Verhält sich wie eine Liste von N bool-Arrays 1024×1024, lädt on-demand."""
        def __init__(self, load_fn, length):
            self._load = load_fn
            self._n    = length
        def __len__(self):
            return self._n
        def __getitem__(self, idx):
            return self._load(idx)

    return LazyEdgeMasks(load_frame, n)