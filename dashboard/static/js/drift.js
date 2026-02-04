(() => {
  const data = window.DRIFT_DATA;
  const canvas = document.getElementById("driftChart");

  if (!data || !canvas || typeof Chart === "undefined") {
    return;
  }

  const state = {
    showSeries: true,
    showMarkers: true,
  };

  const driftMarkers = {
    id: "driftMarkers",
    afterDraw(chart) {
      if (!state.showMarkers) {
        return;
      }

      const markers = data.marker_indexes || [];
      if (!markers.length) {
        return;
      }

      const xScale = chart.scales.x;
      const yScale = chart.scales.y;
      const ctx = chart.ctx;

      markers.forEach((index) => {
        const x = xScale.getPixelForValue(data.labels[index]);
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

  const chart = new Chart(canvas, {
    type: "line",
    data: {
      labels: data.labels,
      datasets: [
        {
          label: "Error Magnitude",
          data: data.values,
          borderColor: "#1d4ed8",
          backgroundColor: "rgba(29, 78, 216, 0.1)",
          borderWidth: 3,
          pointRadius: 0,
          tension: 0.35,
          hidden: !state.showSeries,
        },
      ],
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
    plugins: [driftMarkers],
  });

  function renderLegend() {
    const container = document.getElementById("driftLegend");
    if (!container) {
      return;
    }

    container.innerHTML = "";

    const seriesBtn = document.createElement("button");
    seriesBtn.type = "button";
    seriesBtn.className = `legend-pill ${state.showSeries ? "is-active" : "is-inactive"}`;
    seriesBtn.style.setProperty("--legend-color", "#1d4ed8");
    seriesBtn.setAttribute("aria-pressed", String(state.showSeries));
    seriesBtn.textContent = "Error Magnitude";
    seriesBtn.addEventListener("click", () => {
      state.showSeries = !state.showSeries;
      chart.data.datasets[0].hidden = !state.showSeries;
      chart.update();
      renderLegend();
    });
    container.appendChild(seriesBtn);

    const markerBtn = document.createElement("button");
    markerBtn.type = "button";
    markerBtn.className = `legend-pill ${state.showMarkers ? "is-active" : "is-inactive"}`;
    markerBtn.style.setProperty("--legend-color", "#ef4444");
    markerBtn.setAttribute("aria-pressed", String(state.showMarkers));
    markerBtn.textContent = "Drift Marker";
    markerBtn.addEventListener("click", () => {
      state.showMarkers = !state.showMarkers;
      chart.update();
      renderLegend();
    });
    container.appendChild(markerBtn);
  }

  renderLegend();
})();
