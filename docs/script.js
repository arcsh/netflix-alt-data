document.documentElement.classList.add("js");
const revealTargets = document.querySelectorAll(".reveal");

if ("IntersectionObserver" in window) {
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("in");
          observer.unobserve(entry.target);
        }
      });
    },
    { threshold: 0.2 }
  );
  revealTargets.forEach((node) => observer.observe(node));
} else {
  revealTargets.forEach((node) => node.classList.add("in"));
}

async function loadMetrics() {
  try {
    const resp = await fetch("./metrics.json", { cache: "no-store" });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    return await resp.json();
  } catch (err) {
    console.warn("metrics.json unavailable — run pipeline first", err);
    return null;
  }
}

function setText(id, value) {
  const el = document.getElementById(id);
  if (el) el.textContent = value;
}

function populateDom(data) {
  if (!data) {
    setText("kpi-mape", "—");
    setText("kpi-dir", "—");
    setText("kpi-score", "—");
    setText("kpi-folds", "—");
    return;
  }

  const m = data;
  const score = m.model_score || {};
  const ablation = m.ablation_summary || {};
  const full = ablation.full_mape_pct;
  const cov = m.feature_coverage || {};
  setText("kpi-mape", `${Number(m.mape_pct).toFixed(1)}%`);
  setText("kpi-dir", `${Number(m.directional_accuracy_pct).toFixed(0)}%`);
  setText("kpi-score", `${Number(score.total || 0).toFixed(0)} / 100`);
  setText("kpi-folds", String(m.n_folds ?? "—"));
  setText("tbl-mape", `${Number(m.mape_pct).toFixed(1)}%`);
  setText("tbl-dir", `${Number(m.directional_accuracy_pct).toFixed(0)}%`);
  setText("tbl-score", `${Number(score.total || 0).toFixed(0)}/100`);
  setText("tbl-rmse", `$${Number(m.rmse_usd_m).toFixed(0)}M`);
  if (full != null) {
    setText("tbl-full-mape", `${Number(full).toFixed(1)}%`);
  }
  if (ablation.full_dir_pct != null) {
    setText("tbl-full-dir", `${Number(ablation.full_dir_pct).toFixed(0)}%`);
  }
  if (ablation.full_rmse_usd_m != null) {
    setText("tbl-full-rmse", `$${Number(ablation.full_rmse_usd_m).toFixed(0)}M`);
  }
  if (ablation.baseline_mape_pct != null) {
    setText("tbl-baseline-mape", `${Number(ablation.baseline_mape_pct).toFixed(1)}%`);
  }
  if (cov.quarters_with_any_alt_signal != null) {
    setText(
      "tbl-coverage",
      `${cov.quarters_with_any_alt_signal}/${cov.total_quarters} quarters with alt signals`
    );
  }
  const scope = cov.total_quarters
    ? `${cov.total_quarters} quarters · ${cov.quarters_with_any_alt_signal || 0} with alt-data`
    : String(m.n_folds ? `${m.n_folds} CV folds` : "see pipeline");
  setText("scope-quarters", scope);
  setText("score-grade", score.grade || "");

  const limitations = m.limitations || [];
  const limEl = document.getElementById("limitations-list");
  if (limEl && limitations.length) {
    limEl.innerHTML = limitations
      .map((t) => `<li>${String(t).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")}</li>`)
      .join("");
  }

  if (window.Chart) renderCharts(data);
}

function renderCharts(data) {
  const axisColor = "#607089";
  const gridColor = "#dce4f2";
  const commonOptions = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: {
        labels: { color: "#31445f", font: { family: "IBM Plex Sans", size: 12 } },
      },
    },
  };

  const mape = Number(data.mape_pct || 0);
  const dir = Number(data.directional_accuracy_pct || 0);
  const score = Number((data.model_score || {}).total || 0);

  const metricsCtx = document.getElementById("metricsChart");
  if (metricsCtx) {
    new Chart(metricsCtx, {
      type: "bar",
      data: {
        labels: ["MAPE (lower better)", "Directional Acc.", "Model Score"],
        datasets: [
          {
            label: "Observed",
            data: [mape, dir, score],
            backgroundColor: ["#2f6bff", "#0f7b4a", "#4b5bdb"],
            borderRadius: 6,
          },
          {
            label: "Target",
            data: [20, 65, 75],
            backgroundColor: ["#c3d2f7", "#c8e5d6", "#d6dbf8"],
            borderRadius: 6,
          },
        ],
      },
      options: {
        ...commonOptions,
        scales: {
          y: { beginAtZero: true, ticks: { color: axisColor }, grid: { color: gridColor } },
          x: { ticks: { color: axisColor }, grid: { display: false } },
        },
      },
    });
  }

  const footprint = data.source_footprint || {};
  const labels = Object.keys(footprint);
  const values = Object.values(footprint);
  const sourcesCtx = document.getElementById("sourcesChart");
  if (sourcesCtx && labels.length) {
    new Chart(sourcesCtx, {
      type: "doughnut",
      data: {
        labels,
        datasets: [
          {
            data: values,
            backgroundColor: ["#2b6aff", "#2aa775", "#4074bd", "#7d62d2", "#ca7a3f", "#1f8fa5", "#e4572e"],
            borderColor: "#f8faff",
            borderWidth: 2,
          },
        ],
      },
      options: { ...commonOptions, cutout: "62%" },
    });
  }

  const dims = (data.model_score || {}).dimensions || {};
  const dimLabels = Object.keys(dims).map((k) => k.replace(/_/g, " "));
  const dimScores = Object.values(dims).map((d) => d.score || 0);
  const dimMax = Object.values(dims).map((d) => d.max || 0);
  const dsdCtx = document.getElementById("dsdChart");
  if (dsdCtx && dimLabels.length) {
    new Chart(dsdCtx, {
      type: "bar",
      data: {
        labels: dimLabels,
        datasets: [
          { label: "Score", data: dimScores, backgroundColor: "#1144aa", borderRadius: 6 },
          { label: "Max", data: dimMax, backgroundColor: "#c3d2f7", borderRadius: 6 },
        ],
      },
      options: {
        ...commonOptions,
        scales: {
          y: { beginAtZero: true, ticks: { color: axisColor }, grid: { color: gridColor } },
          x: { ticks: { color: axisColor }, grid: { display: false } },
        },
      },
    });
  }
}

loadMetrics().then(populateDom);
