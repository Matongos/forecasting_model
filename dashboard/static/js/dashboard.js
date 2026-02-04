(() => {
  const payload = window.DASHBOARD_DATA;
  const canvas = document.getElementById("forecastChart");

  if (!payload || !payload.chart || !canvas || typeof Chart === "undefined") {
    return;
  }

  const chartData = payload.chart;
  const meta = payload.meta || {};
  const scenarios = chartData.scenarios || {};
  const baselineModels = new Set(chartData.baseline_models || []);

  const drugSelect = document.getElementById("drugSelect");
  const horizonSelect = document.getElementById("horizonSelect");
  const baselineToggle = document.getElementById("baselineToggle");
  const backtestToggle = document.getElementById("backtestToggle");
  const driftToggle = document.getElementById("driftToggle");
  const modelInputs = Array.from(document.querySelectorAll(".model-toggle"));

  const state = {
    drug: chartData.default_drug || (drugSelect ? drugSelect.value : ""),
    horizon: chartData.default_horizon || (horizonSelect ? horizonSelect.value : ""),
    showBaseline: baselineToggle ? baselineToggle.checked : true,
    showBacktest: backtestToggle ? backtestToggle.checked : false,
    showDriftMarkers: driftToggle ? driftToggle.checked : true,
    models: {},
    hiddenLabels: new Set(),
    historyIndex: null,
    driftMarkers: [],
  };

  modelInputs.forEach((input) => {
    const modelName = input.dataset.model;
    if (!modelName) {
      return;
    }
    state.models[modelName] = input.checked || input.disabled;
  });

  const modelStyles = {
    "Hybrid Model": {
      color: "#f97316",
      dash: [6, 6],
      width: 3,
    },
    XGBoost: {
      color: "#0ea5e9",
      dash: [6, 4],
      width: 2.6,
    },
    "LSTM Network": {
      color: "#8b5cf6",
      dash: [4, 4],
      width: 2.6,
    },
  };

  const baselineStyle = {
    color: "#94a3b8",
    dash: [3, 3],
    width: 2,
  };

  const historyLine = {
    id: "historyLine",
    afterDraw(chart) {
      if (state.historyIndex == null) {
        return;
      }

      const xScale = chart.scales.x;
      const yScale = chart.scales.y;
      const label = chart.data.labels[state.historyIndex];

      if (!label) {
        return;
      }

      const x = xScale.getPixelForValue(label);
      const ctx = chart.ctx;
      ctx.save();
      ctx.setLineDash([6, 6]);
      ctx.strokeStyle = "rgba(100, 116, 139, 0.6)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(x, yScale.top + 6);
      ctx.lineTo(x, yScale.bottom - 6);
      ctx.stroke();
      ctx.restore();
    },
  };

  const driftMarkers = {
    id: "driftMarkers",
    afterDraw(chart) {
      if (!state.showDriftMarkers || !state.driftMarkers.length) {
        return;
      }

      const xScale = chart.scales.x;
      const yScale = chart.scales.y;
      const ctx = chart.ctx;

      state.driftMarkers.forEach((index) => {
        const label = chart.data.labels[index];
        if (!label) {
          return;
        }
        const x = xScale.getPixelForValue(label);
        ctx.save();
        ctx.setLineDash([5, 5]);
        ctx.strokeStyle = "rgba(239, 68, 68, 0.7)";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(x, yScale.top + 6);
        ctx.lineTo(x, yScale.bottom - 6);
        ctx.stroke();
        ctx.restore();
      });
    },
  };

  function getScenario() {
    return (scenarios[state.drug] || {})[state.horizon];
  }

  function buildDatasets(scenario) {
    const datasets = [];
    const historyIndex = scenario.history_index ?? null;
    const ciHidden = state.hiddenLabels.has("95% CI");

    const maybeMaskHistory = (series) => {
      if (state.showBacktest || historyIndex == null) {
        return series;
      }
      return series.map((value, index) => (index <= historyIndex ? null : value));
    };

    datasets.push({
      label: "Actual Demand",
      data: scenario.actual,
      borderColor: "#1d4ed8",
      backgroundColor: "rgba(29, 78, 216, 0.12)",
      pointRadius: 0,
      borderWidth: 3,
      tension: 0.35,
      spanGaps: true,
      fill: true,
      hidden: state.hiddenLabels.has("Actual Demand"),
    });

    Object.keys(scenario.models).forEach((modelName) => {
      if (baselineModels.has(modelName)) {
        if (!state.showBaseline) {
          return;
        }
      } else if (!state.models[modelName]) {
        return;
      }

      const style = baselineModels.has(modelName)
        ? baselineStyle
        : modelStyles[modelName] || {
            color: "#0f172a",
            dash: [2, 2],
            width: 2,
          };

      datasets.push({
        label: modelName,
        data: maybeMaskHistory(scenario.models[modelName]),
        borderColor: style.color,
        borderDash: style.dash,
        pointRadius: 0,
        borderWidth: style.width,
        tension: 0.3,
        spanGaps: true,
        hidden: state.hiddenLabels.has(modelName),
      });
    });

    if (state.models["Hybrid Model"]) {
      datasets.push({
        label: "CI Lower",
        data: scenario.ci_lower,
        borderColor: "rgba(59, 130, 246, 0)",
        pointRadius: 0,
        borderWidth: 0,
        spanGaps: true,
        hidden: ciHidden,
      });
      datasets.push({
        label: "95% CI",
        data: scenario.ci_upper,
        borderColor: "rgba(59, 130, 246, 0)",
        backgroundColor: "rgba(59, 130, 246, 0.12)",
        pointRadius: 0,
        borderWidth: 0,
        fill: "-1",
        spanGaps: true,
        hidden: ciHidden,
      });
    }

    return datasets;
  }

  function getLegendColor(dataset) {
    if (dataset.label === "95% CI") {
      return "rgba(59, 130, 246, 0.35)";
    }
    if (dataset.borderColor && dataset.borderColor !== "rgba(59, 130, 246, 0)") {
      return dataset.borderColor;
    }
    if (dataset.backgroundColor) {
      return dataset.backgroundColor;
    }
    return "#94a3b8";
  }

  function renderLegend() {
    const container = document.getElementById("chartLegend");
    if (!container) {
      return;
    }

    container.innerHTML = "";
    chart.data.datasets.forEach((dataset) => {
      if (dataset.label === "CI Lower") {
        return;
      }

      const isHidden = state.hiddenLabels.has(dataset.label);
      const color = getLegendColor(dataset);
      const item = document.createElement("button");
      item.type = "button";
      item.className = `legend-pill ${isHidden ? "is-inactive" : "is-active"}`;
      item.style.setProperty("--legend-color", color);
      item.setAttribute("aria-pressed", String(!isHidden));
      item.textContent = dataset.label;
      item.addEventListener("click", () => {
        if (state.hiddenLabels.has(dataset.label)) {
          state.hiddenLabels.delete(dataset.label);
        } else {
          state.hiddenLabels.add(dataset.label);
        }
        updateChart();
      });
      container.appendChild(item);
    });
  }

  function syncModelStyles() {
    modelInputs.forEach((input) => {
      const pill = input.closest(".model-pill");
      if (!pill) {
        return;
      }
      if (input.checked || input.disabled) {
        pill.classList.add("active");
      } else {
        pill.classList.remove("active");
      }
    });
  }

  function updateMeta() {
    const historyEl = document.getElementById("historyWindow");
    const forecastEl = document.getElementById("forecastWindow");
    const updatedEl = document.getElementById("updatedDate");

    if (historyEl && meta.history_window) {
      historyEl.textContent = meta.history_window;
    }
    if (forecastEl) {
      forecastEl.textContent = state.horizon;
    }
    if (updatedEl && meta.updated_date) {
      updatedEl.textContent = meta.updated_date;
    }
  }

  function updateChart() {
    const scenario = getScenario();
    if (!scenario) {
      return;
    }

    state.historyIndex = scenario.history_index;
    state.driftMarkers = scenario.drift_markers || [];

    chart.data.labels = scenario.labels;
    chart.data.datasets = buildDatasets(scenario);
    chart.update();
    renderLegend();
    updateMeta();
  }

  const chart = new Chart(canvas, {
    type: "line",
    data: {
      labels: [],
      datasets: [],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          display: false,
        },
        tooltip: {
          mode: "index",
          intersect: false,
        },
      },
      interaction: {
        mode: "index",
        intersect: false,
      },
      scales: {
        x: {
          grid: {
            display: false,
          },
          ticks: {
            maxTicksLimit: 8,
            color: "#64748b",
          },
        },
        y: {
          grid: {
            color: "rgba(148, 163, 184, 0.2)",
          },
          ticks: {
            color: "#64748b",
          },
        },
      },
    },
    plugins: [historyLine, driftMarkers],
  });

  if (drugSelect) {
    drugSelect.addEventListener("change", () => {
      state.drug = drugSelect.value;
      updateChart();
    });
  }

  if (horizonSelect) {
    horizonSelect.addEventListener("change", () => {
      state.horizon = horizonSelect.value;
      updateChart();
    });
  }

  if (baselineToggle) {
    baselineToggle.addEventListener("change", () => {
      state.showBaseline = baselineToggle.checked;
      updateChart();
    });
  }

  if (backtestToggle) {
    backtestToggle.addEventListener("change", () => {
      state.showBacktest = backtestToggle.checked;
      updateChart();
    });
  }

  if (driftToggle) {
    driftToggle.addEventListener("change", () => {
      state.showDriftMarkers = driftToggle.checked;
      chart.update();
    });
  }

  modelInputs.forEach((input) => {
    input.addEventListener("change", () => {
      const modelName = input.dataset.model;
      if (!modelName) {
        return;
      }

      if (input.disabled) {
        input.checked = true;
        state.models[modelName] = true;
      } else {
        state.models[modelName] = input.checked;
      }

      syncModelStyles();
      updateChart();
    });
  });

  syncModelStyles();
  updateChart();
})();
