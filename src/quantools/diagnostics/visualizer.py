from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from plotly.subplots import make_subplots

from quantools.diagnostics.policy import AnomalyDecision
from quantools.diagnostics.sensitivity import DiagnosticReport

_STRATEGY_PALETTE: dict[str, str] = {
    "Base Scheme": "#3b82f6",
    "GPTQ / AutoRound": "#06b6d4",
    "W8 / Eval Patch": "#f59e0b",
    "Rotation + W8": "#8b5cf6",
    "Preserve / Ignore": "#10b981",
}

_STAGE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("io_decode", "IO / Decode", "#3b82f6"),
    ("comm", "Distributed Comm", "#f59e0b"),
    ("compute", "Compute / Quant", "#8b5cf6"),
    ("export", "Shard Export", "#10b981"),
)


def _short_unit_label(name: str) -> str:
    if name == "model.embed_tokens":
        return "embed"
    if name == "model.norm":
        return "norm"
    if name.startswith("model.layers."):
        return f"L{name.rsplit('.', 1)[-1]}"
    return name


def _classify_strategy(unit_name: str, decision: AnomalyDecision | None) -> str:
    if decision is None:
        return "Base Scheme"
    scheme = decision.override.scheme
    if scheme is not None and scheme.ignore:
        return "Preserve / Ignore"
    if decision.override.transform is not None:
        return "Rotation + W8"
    if scheme is not None and scheme.algorithm in ("gptq", "awq", "autoround") and scheme.w_bits < 8:
        return "GPTQ / AutoRound"
    if (scheme is not None and scheme.w_bits >= 8) or decision.anomaly_type == "eval_drop_fallback":
        return "W8 / Eval Patch"
    return "Base Scheme"


def _save_fig(fig: Figure, path: Path) -> Path:
    FigureCanvasAgg(fig)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    return path


def _render_chart1_png(
    report: DiagnosticReport,
    decisions: list[AnomalyDecision],
    out_path: Path,
) -> Path:
    metrics = report.unit_metrics
    names = [m.unit_name for m in metrics]
    x_labels = [_short_unit_label(n) for n in names]
    x_idx = np.arange(len(names))
    dec_by_unit = {d.unit_name: d for d in decisions}

    kl_vals = [float(m.e2e_kl_div) if m.e2e_kl_div is not None else 0.0 for m in metrics]
    sqnr_vals = [float(m.output_sqnr_db) for m in metrics]
    mu_vals = [float(m.mu_ratio_max_mean) for m in metrics]
    rel_l2_vals = [float(m.weight_rel_l2) for m in metrics]

    fig = Figure(figsize=(12, 8), constrained_layout=True)
    gs = fig.add_gridspec(3, 1, height_ratios=[2.2, 2.0, 0.7])
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax3 = fig.add_subplot(gs[2], sharex=ax1)

    # Panel 1: E2E KL bars + Output SQNR curve
    if len(x_idx) > 0:
        ax1.bar(x_idx, kl_vals, width=0.45, color="#ef4444", alpha=0.65, label="Top-K E2E KL")
    ax1.set_ylabel("E2E KL Div", color="#b91c1c")
    ax1.tick_params(axis="y", labelcolor="#b91c1c")
    ax1.set_title("Chart 1: Layer Sensitivity, Outliers & Adaptive Strategy Overview", fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.4)

    ax1_r = ax1.twinx()
    if len(x_idx) > 0:
        ax1_r.plot(x_idx, sqnr_vals, color="#1d4ed8", marker="o", linewidth=1.8, label="Output SQNR (dB)")
    ax1_r.set_ylabel("Output SQNR (dB)", color="#1d4ed8")
    ax1_r.tick_params(axis="y", labelcolor="#1d4ed8")

    # Panel 2: mu-ratio + weight Rel-L2
    if len(x_idx) > 0:
        ax2.plot(x_idx, mu_vals, color="#7c3aed", marker="s", linewidth=1.8, label="mu-ratio (max/mean)")
    ax2.axhline(28.0, color="#7c3aed", linestyle="--", linewidth=1.0, alpha=0.7, label="mu-ratio threshold (28.0)")
    ax2.set_ylabel("mu-ratio", color="#6d28d9")
    ax2.tick_params(axis="y", labelcolor="#6d28d9")
    ax2.grid(axis="y", linestyle=":", alpha=0.4)

    ax2_r = ax2.twinx()
    if len(x_idx) > 0:
        ax2_r.plot(x_idx, rel_l2_vals, color="#d97706", marker="^", linewidth=1.6, label="Weight Rel-L2")
    ax2_r.set_ylabel("Weight Rel-L2", color="#b45309")
    ax2_r.tick_params(axis="y", labelcolor="#b45309")

    # Explicit anomaly callouts on Chart 1
    name_to_idx = {n: i for i, n in enumerate(names)}
    y2_max = max(mu_vals, default=1.0)
    y2_r_max = max(rel_l2_vals, default=1.0)
    y1_max = max(kl_vals, default=0.1)
    y1_r_max = max(sqnr_vals, default=1.0)
    for k, d in enumerate(decisions):
        if d.unit_name not in name_to_idx:
            continue
        i = name_to_idx[d.unit_name]
        x_shift = -45 if i >= len(names) - 1 else (15 if k % 2 == 0 else -50)
        y_shift = 20 + (k % 3) * 16
        label_txt = f"[Anomaly] {d.unit_name}: {d.reason}\n-> {d.action_summary}"
        if d.anomaly_type == "high_mu_ratio":
            y_pt = mu_vals[i]
            target_ax, ref_max = ax2, y2_max
        elif d.anomaly_type == "high_weight_err":
            y_pt = rel_l2_vals[i]
            target_ax, ref_max = ax2_r, y2_r_max
        elif kl_vals[i] > 0.0:
            y_pt = kl_vals[i]
            target_ax, ref_max = ax1, y1_max
        else:
            y_pt = sqnr_vals[i]
            target_ax, ref_max = ax1_r, y1_r_max

        target_ax.annotate(
            label_txt,
            xy=(i, y_pt),
            xytext=(x_shift, -y_shift if y_pt > 0.7 * max(ref_max, 1e-6) else y_shift),
            textcoords="offset points",
            fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.25", fc="#fef3c7", ec="#b91c1c", lw=0.9),
            arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.1),
        )

    # Panel 3: Strategy color strip
    strategies = [_classify_strategy(n, dec_by_unit.get(n)) for n in names]
    colors = [_STRATEGY_PALETTE[s] for s in strategies]
    if len(x_idx) > 0:
        ax3.bar(x_idx, np.ones_like(x_idx), width=0.92, color=colors, edgecolor="#ffffff", linewidth=0.8)
    ax3.set_ylim(0.0, 1.0)
    ax3.set_yticks([])
    ax3.set_ylabel("Policy")
    ax3.set_xticks(x_idx)
    ax3.set_xticklabels(x_labels, rotation=25 if len(x_labels) > 8 else 0, ha="right" if len(x_labels) > 8 else "center")
    used_strats = list(dict.fromkeys(strategies))
    if used_strats:
        handles = [Patch(facecolor=_STRATEGY_PALETTE[s], label=s) for s in used_strats]
        ax3.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=min(len(handles), 5), fontsize=8)

    return _save_fig(fig, out_path)


def _build_heatmap_arrays(report: DiagnosticReport) -> tuple[list[str], list[str], np.ndarray]:
    col_names = [m.unit_name for m in report.unit_metrics]
    if report.component_matrix:
        row_names = list(report.component_matrix.keys())
        data = np.zeros((len(row_names), max(len(col_names), 1)), dtype=np.float64)
        for r_i, comp in enumerate(row_names):
            comp_map = report.component_matrix.get(comp, {})
            for c_i, uname in enumerate(col_names):
                data[r_i, c_i] = float(comp_map.get(uname, 0.0))
    else:
        row_names = ["weight_rel_l2"]
        data = np.array([[float(m.weight_rel_l2) for m in report.unit_metrics]], dtype=np.float64)
        if data.size == 0:
            data = np.zeros((1, 1), dtype=np.float64)
            col_names = ["none"]
    return row_names, col_names, data


def _render_chart2_png(report: DiagnosticReport, out_path: Path) -> Path:
    row_names, col_names, data = _build_heatmap_arrays(report)
    x_labels = [_short_unit_label(c) for c in col_names]

    fig = Figure(figsize=(max(9.0, 0.9 * len(col_names) + 3.0), max(4.8, 0.55 * len(row_names) + 1.5)), constrained_layout=True)
    ax = fig.add_subplot(111)
    vmax = float(np.max(data)) if data.size > 0 and float(np.max(data)) > 0.0 else 1.0
    im = ax.imshow(data, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=vmax)
    fig.colorbar(im, ax=ax, label="Normalized Error / Rel-L2")

    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=25 if len(x_labels) > 8 else 0, ha="right" if len(x_labels) > 8 else "center")
    ax.set_yticks(np.arange(len(row_names)))
    ax.set_yticklabels(row_names)
    ax.set_title("Chart 2: Submodule Error Component Heatmap", fontweight="bold")

    if len(row_names) * len(col_names) <= 180:
        thresh = 0.55 * vmax
        for r_i in range(len(row_names)):
            for c_i in range(len(col_names)):
                val = data[r_i, c_i]
                ax.text(
                    c_i,
                    r_i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if val > thresh else "#111827",
                )

    return _save_fig(fig, out_path)


def _render_chart3_png(
    report: DiagnosticReport,
    decisions: list[AnomalyDecision],
    out_path: Path,
    before_after_report: DiagnosticReport | None = None,
    eval_comparison: dict | None = None,
) -> Path:
    fig = Figure(figsize=(12, 4.8), constrained_layout=True)
    ax_l = fig.add_subplot(1, 2, 1)
    ax_r = fig.add_subplot(1, 2, 2)

    # Left: Benchmark accuracy comparison
    if eval_comparison and eval_comparison.get("baseline") and eval_comparison.get("quantized"):
        base_map = eval_comparison["baseline"]
        quant_map = eval_comparison["quantized"]
        patch_map = eval_comparison.get("patched") or eval_comparison.get("after")
        datasets = [k for k in base_map if k in quant_map]
        x = np.arange(len(datasets))
        width = 0.25 if patch_map else 0.35
        base_vals = [float(base_map[d]) for d in datasets]
        quant_vals = [float(quant_map[d]) for d in datasets]
        all_scores = base_vals + quant_vals
        ax_l.bar(x - width, base_vals, width=width, label="Baseline", color="#3b82f6")
        ax_l.bar(x, quant_vals, width=width, label="Quantized (Init)", color="#ef4444")
        if patch_map:
            patch_vals = [float(patch_map.get(d, quant_map[d])) for d in datasets]
            all_scores.extend(patch_vals)
            ax_l.bar(
                x + width,
                patch_vals,
                width=width,
                label="After Patch",
                color="#10b981",
            )
        ax_l.set_xticks(x)
        ax_l.set_xticklabels(datasets)
        max_score = max(all_scores, default=1.0)
        ax_l.set_ylim(0.0, max(1.05, max_score * 1.15))
        ax_l.set_ylabel("Score")
        ax_l.legend(fontsize=8)
    else:
        ax_l.text(0.5, 0.55, "No external eval_results provided", ha="center", va="center", fontsize=10, color="#6b7280")
        ax_l.text(0.5, 0.42, "(Run `quantools feedback` with eval_results.json)", ha="center", va="center", fontsize=8.5, color="#9ca3af")
        ax_l.set_xticks([])
        ax_l.set_yticks([])
    ax_l.set_title("Downstream Dataset Eval Comparison", fontweight="bold")
    ax_l.grid(axis="y", linestyle=":", alpha=0.4)

    # Right: Per-layer SQNR before vs after
    names = [m.unit_name for m in report.unit_metrics]
    x_labels = [_short_unit_label(n) for n in names]
    x_idx = np.arange(len(names))
    if len(x_idx) > 0:
        ax_r.plot(x_idx, [m.output_sqnr_db for m in report.unit_metrics], marker="o", color="#ef4444", label="Before Output SQNR (dB)")
        if before_after_report is not None:
            after_map = {m.unit_name: m for m in before_after_report.unit_metrics}
            after_sqnr = [after_map[n].output_sqnr_db if n in after_map else np.nan for n in names]
            ax_r.plot(x_idx, after_sqnr, marker="s", color="#10b981", label="After Output SQNR (dB)")
    patched_set = {d.unit_name for d in decisions}
    for i, n in enumerate(names):
        if n in patched_set:
            ax_r.axvspan(i - 0.3, i + 0.3, color="#fef08a", alpha=0.45)

    ax_r.set_xticks(x_idx)
    ax_r.set_xticklabels(x_labels, rotation=25 if len(x_labels) > 8 else 0, ha="right" if len(x_labels) > 8 else "center")
    ax_r.set_ylabel("Output SQNR (dB)")
    ax_r.set_title("Chart 3: Layer Output Quality Before vs After", fontweight="bold")
    ax_r.grid(axis="y", linestyle=":", alpha=0.4)
    if len(x_idx) > 0:
        ax_r.legend(fontsize=8)

    return _save_fig(fig, out_path)


def _render_chart4_png(
    report: DiagnosticReport,
    out_path: Path,
    profiler_summary: dict | None = None,
) -> Path:
    names = [m.unit_name for m in report.unit_metrics] if not profiler_summary else list(profiler_summary.keys())
    if not names:
        names = ["none"]
    x_labels = [_short_unit_label(n) for n in names]
    x_idx = np.arange(len(names))

    summary = profiler_summary or {}

    fig = Figure(figsize=(11, 4.8), constrained_layout=True)
    ax = fig.add_subplot(111)
    bottom = np.zeros(len(names), dtype=np.float64)
    for key, label, color in _STAGE_SPECS:
        vals = np.array([float((summary.get(n) or {}).get(key, 0.0)) for n in names], dtype=np.float64)
        ax.bar(x_idx, vals, bottom=bottom, width=0.55, label=label, color=color)
        bottom += vals

    ax.set_xticks(x_idx)
    ax.set_xticklabels(x_labels, rotation=25 if len(x_labels) > 8 else 0, ha="right" if len(x_labels) > 8 else "center")
    ax.set_ylabel("Wall Time (seconds)")
    title = "Chart 4: Multi-Rank Performance Bottleneck Breakdown"
    if not profiler_summary:
        title += " (No StageProfiler timings recorded)"
    ax.set_title(title, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(fontsize=8)

    return _save_fig(fig, out_path)


def _render_interactive_html(
    report: DiagnosticReport,
    decisions: list[AnomalyDecision],
    out_path: Path,
    profiler_summary: dict | None = None,
    before_after_report: DiagnosticReport | None = None,
    eval_comparison: dict | None = None,
) -> Path:
    metrics = report.unit_metrics
    names = [m.unit_name for m in metrics]
    x_labels = [_short_unit_label(n) for n in names]
    dec_by_unit = {d.unit_name: d for d in decisions}

    # Interactive Figure 1: Sensitivity & Policy
    fig1 = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.42, 0.42, 0.16],
        specs=[[{"secondary_y": True}], [{"secondary_y": True}], [{}]],
        subplot_titles=("E2E KL & Output SQNR", "Outlier mu-ratio & Weight Rel-L2", "Assigned Quantization Strategy"),
    )
    kl_vals = [float(m.e2e_kl_div) if m.e2e_kl_div is not None else 0.0 for m in metrics]
    sqnr_vals = [float(m.output_sqnr_db) for m in metrics]
    mu_vals = [float(m.mu_ratio_max_mean) for m in metrics]
    rel_vals = [float(m.weight_rel_l2) for m in metrics]

    fig1.add_trace(go.Bar(x=x_labels, y=kl_vals, name="E2E KL Div", marker_color="#ef4444", opacity=0.7), row=1, col=1, secondary_y=False)
    fig1.add_trace(go.Scatter(x=x_labels, y=sqnr_vals, name="Output SQNR (dB)", mode="lines+markers", line=dict(color="#1d4ed8")), row=1, col=1, secondary_y=True)
    fig1.add_trace(go.Scatter(x=x_labels, y=mu_vals, name="mu-ratio", mode="lines+markers", line=dict(color="#7c3aed")), row=2, col=1, secondary_y=False)
    fig1.add_trace(go.Scatter(x=x_labels, y=rel_vals, name="Weight Rel-L2", mode="lines+markers", line=dict(color="#d97706")), row=2, col=1, secondary_y=True)

    strategies = [_classify_strategy(n, dec_by_unit.get(n)) for n in names]
    fig1.add_trace(
        go.Bar(
            x=x_labels,
            y=[1.0] * len(names),
            name="Strategy",
            marker_color=[_STRATEGY_PALETTE[s] for s in strategies],
            text=strategies,
            hovertemplate="%{x}: %{text}<extra></extra>",
            showlegend=False,
        ),
        row=3,
        col=1,
    )
    name_to_idx = {n: i for i, n in enumerate(names)}
    for d in decisions:
        if d.unit_name not in name_to_idx:
            continue
        idx = name_to_idx[d.unit_name]
        if d.anomaly_type == "high_mu_ratio":
            y_val, target_row, sec_y = mu_vals[idx], 2, False
        elif d.anomaly_type == "high_weight_err":
            y_val, target_row, sec_y = rel_vals[idx], 2, True
        elif kl_vals[idx] > 0.0:
            y_val, target_row, sec_y = kl_vals[idx], 1, False
        else:
            y_val, target_row, sec_y = sqnr_vals[idx], 1, True
        fig1.add_annotation(
            x=x_labels[idx],
            y=y_val,
            row=target_row,
            col=1,
            secondary_y=sec_y,
            text=f"[Anomaly] {d.unit_name}: {d.action_summary}",
            showarrow=True,
            arrowhead=2,
            bgcolor="#fef3c7",
            bordercolor="#b91c1c",
            font=dict(size=10),
        )
    fig1.update_layout(height=680, title_text="Chart 1: Layer Sensitivity & Adaptive Policy")

    # Interactive Figure 2: Component Heatmap
    row_names, col_names, heat_data = _build_heatmap_arrays(report)
    fig2 = go.Figure(
        data=go.Heatmap(
            z=heat_data.tolist(),
            x=[_short_unit_label(c) for c in col_names],
            y=row_names,
            colorscale="YlOrRd",
            colorbar=dict(title="Error"),
        )
    )
    fig2.update_layout(height=420, title_text="Chart 2: Submodule Error Component Heatmap")

    # Interactive Figure 3: Before/After & Eval
    fig3 = make_subplots(rows=1, cols=2, subplot_titles=("Dataset Accuracy", "Layer Output SQNR Before vs After"))
    if eval_comparison and eval_comparison.get("baseline") and eval_comparison.get("quantized"):
        b_map, q_map = eval_comparison["baseline"], eval_comparison["quantized"]
        p_map = eval_comparison.get("patched") or eval_comparison.get("after")
        ds_list = [k for k in b_map if k in q_map]
        fig3.add_trace(go.Bar(x=ds_list, y=[float(b_map[d]) for d in ds_list], name="Baseline", marker_color="#3b82f6"), row=1, col=1)
        fig3.add_trace(go.Bar(x=ds_list, y=[float(q_map[d]) for d in ds_list], name="Quantized", marker_color="#ef4444"), row=1, col=1)
        if p_map:
            fig3.add_trace(go.Bar(x=ds_list, y=[float(p_map.get(d, q_map[d])) for d in ds_list], name="Patched", marker_color="#10b981"), row=1, col=1)
    fig3.add_trace(go.Scatter(x=x_labels, y=sqnr_vals, name="Before SQNR", mode="lines+markers", line=dict(color="#ef4444")), row=1, col=2)
    if before_after_report is not None:
        after_map = {m.unit_name: m.output_sqnr_db for m in before_after_report.unit_metrics}
        fig3.add_trace(
            go.Scatter(x=x_labels, y=[after_map.get(n) for n in names], name="After SQNR", mode="lines+markers", line=dict(color="#10b981")),
            row=1,
            col=2,
        )
    fig3.update_layout(height=420, barmode="group", title_text="Chart 3: Downstream Accuracy & Before/After Quality")

    # Interactive Figure 4: Performance Breakdown
    p_names = list(profiler_summary.keys()) if profiler_summary else names
    p_labels = [_short_unit_label(n) for n in p_names]
    p_sum = profiler_summary or {}
    fig4 = go.Figure()
    for skey, slabel, scolor in _STAGE_SPECS:
        fig4.add_trace(
            go.Bar(
                x=p_labels,
                y=[float((p_sum.get(n) or {}).get(skey, 0.0)) for n in p_names],
                name=slabel,
                marker_color=scolor,
            )
        )
    fig4.update_layout(height=400, barmode="stack", title_text="Chart 4: Multi-Rank Performance Bottleneck Breakdown")

    badge_rows = "\n".join(
        f"<tr><td><code>{html.escape(d.unit_name)}</code></td>"
        f"<td><b>{html.escape(d.anomaly_type)}</b></td>"
        f"<td>{html.escape(d.reason)}</td>"
        f"<td><span class='badge'>{html.escape(d.action_summary)}</span></td></tr>"
        for d in decisions
    )
    if not badge_rows:
        badge_rows = "<tr><td colspan='4'>No anomalies flagged above thresholds.</td></tr>"

    div1 = pio.to_html(fig1, full_html=False, include_plotlyjs=True)
    div2 = pio.to_html(fig2, full_html=False, include_plotlyjs=False)
    div3 = pio.to_html(fig3, full_html=False, include_plotlyjs=False)
    div4 = pio.to_html(fig4, full_html=False, include_plotlyjs=False)

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>QuanTools Diagnostic Report</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #f8fafc; color: #0f172a; }}
    h1 {{ margin-bottom: 6px; }}
    .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; margin-bottom: 20px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #e2e8f0; }}
    th {{ background: #f1f5f9; }}
    .badge {{ display: inline-block; padding: 3px 8px; border-radius: 6px; background: #fef3c7; color: #92400e; font-weight: 600; }}
  </style>
</head>
<body>
  <h1>QuanTools Phase 1 Diagnostic &amp; Adaptive Policy Report</h1>
  <div class="card">
    <h2>Detected Anomalies &amp; Remediation Actions</h2>
    <table>
      <thead><tr><th>Unit</th><th>Anomaly Type</th><th>Reason</th><th>Action</th></tr></thead>
      <tbody>{badge_rows}</tbody>
    </table>
  </div>
  <div class="card">{div1}</div>
  <div class="card">{div2}</div>
  <div class="card">{div3}</div>
  <div class="card">{div4}</div>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")
    return out_path


def render_diagnostic_charts(
    report: DiagnosticReport,
    decisions: list[AnomalyDecision],
    out_dir: Path,
    profiler_summary: dict | None = None,
    before_after_report: DiagnosticReport | None = None,
    eval_comparison: dict | None = None,
) -> dict[str, Path]:
    """Render 4 static 300-DPI PNG charts and a single-file interactive Plotly report.html."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    c1 = _render_chart1_png(report, decisions, out / "chart1_layer_sensitivity.png")
    c2 = _render_chart2_png(report, out / "chart2_component_heatmap.png")
    c3 = _render_chart3_png(
        report,
        decisions,
        out / "chart3_accuracy_before_after.png",
        before_after_report=before_after_report,
        eval_comparison=eval_comparison,
    )
    c4 = _render_chart4_png(report, out / "chart4_perf_bottleneck.png", profiler_summary=profiler_summary)
    html_path = _render_interactive_html(
        report,
        decisions,
        out / "report.html",
        profiler_summary=profiler_summary,
        before_after_report=before_after_report,
        eval_comparison=eval_comparison,
    )
    return {
        "chart1_layer_sensitivity": c1,
        "chart2_component_heatmap": c2,
        "chart3_accuracy_before_after": c3,
        "chart4_perf_bottleneck": c4,
        "report_html": html_path,
    }
