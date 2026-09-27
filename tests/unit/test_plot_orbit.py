"""Unit-Tests für kaefigdynamik/visualization/plot_orbit.py.

Prüft insbesondere die optionale Holland-Referenz in plot_orbit()
(--mode full ohne --mat-file, für neue Aufnahmen ohne .mat): mit
holland_x/holland_y/bearing_center=None dürfen weder die graue
Referenz-Punktwolke noch der Lagerzentrum-Marker gezeichnet werden, nur
die Teacher-Punktwolke.
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")

from kaefigdynamik.visualization.plot_orbit import plot_orbit


def _legend_labels(fig):
    ax = fig.axes[0]
    legend = ax.get_legend()
    assert legend is not None
    return [t.get_text() for t in legend.get_texts()]


def test_plot_orbit_without_holland_omits_reference_and_bearing(tmp_path, monkeypatch):
    captured = {}

    def fake_savefig(self, out_path, **kwargs):
        captured["fig"] = self

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", fake_savefig)

    frame_nrs = np.array([1, 2, 3])
    x = np.array([100.0, 101.0, 102.0])
    y = np.array([200.0, 201.0, 202.0])

    plot_orbit(frame_nrs, x, y, None, None, None, tmp_path / "orbit.svg")

    labels = _legend_labels(captured["fig"])
    assert labels == ["Teacher (Mixed)"]
    # Nur der Teacher-Scatter (+ evtl. Colorbar-Achse) - keine zweite
    # Punktwolke (Holland) und kein Lagerzentrum-Marker gezeichnet.
    ax = captured["fig"].axes[0]
    assert len(ax.collections) == 1


def test_plot_orbit_with_holland_includes_all_legend_entries(tmp_path, monkeypatch):
    captured = {}

    def fake_savefig(self, out_path, **kwargs):
        captured["fig"] = self

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", fake_savefig)

    frame_nrs = np.array([1, 2, 3])
    x = np.array([100.0, 101.0, 102.0])
    y = np.array([200.0, 201.0, 202.0])
    holland_x = np.array([99.0, 100.0, 101.0])
    holland_y = np.array([199.0, 200.0, 201.0])

    plot_orbit(frame_nrs, x, y, holland_x, holland_y, (150.0, 250.0), tmp_path / "orbit.svg")

    labels = _legend_labels(captured["fig"])
    assert labels == ["Referenz (Holland)", "Teacher (Mixed)", "Lagerzentrum"]
    ax = captured["fig"].axes[0]
    # Holland-Scatter + Teacher-Scatter + Lagerzentrum-Scatter = 3 Collections
    assert len(ax.collections) == 3
