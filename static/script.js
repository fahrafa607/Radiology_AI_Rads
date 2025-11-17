const fileInput = document.getElementById("fileInput");
const runBtn = document.getElementById("runBtn");
const scanType = document.getElementById("scanType");
const resultCard = document.getElementById("result");
const predictionDiv = document.getElementById("prediction");
const confidenceDiv = document.getElementById("confidence");
const scoresDiv = document.getElementById("scores");
const heatmapWrap = document.getElementById("heatmapWrap");
const errorDiv = document.getElementById("error");

runBtn.addEventListener("click", async () => {
  const file = fileInput.files[0];
  if (!file) {
    showError("Please upload a scan image.");
    return;
  }

  runBtn.disabled = true;
  runBtn.textContent = "Analyzing...";

  const form = new FormData();
  form.append("file", file);
  form.append("scan_type", scanType.value);

  try {
    const response = await fetch("/predict", { method: "POST", body: form });
    const data = await response.json();

    if (!response.ok) throw new Error(data.error || "Failed analysis");

    predictionDiv.innerHTML = `<strong>Diagnosis:</strong> ${data.prediction}`;
    confidenceDiv.innerHTML = `<strong>Confidence:</strong> ${(data.confidence * 100).toFixed(2)}%`;
    scoresDiv.innerHTML = "";

    for (const [label, score] of Object.entries(data.all_scores)) {
      const percent = (score * 100).toFixed(1);
      const div = document.createElement("div");
      div.className = "score-item";
      div.innerHTML = `
        <div>${label}: ${percent}%</div>
        <div class="progress"><div class="progress-bar" style="width:${percent}%;"></div></div>`;
      scoresDiv.appendChild(div);
    }

    if (data.heatmap) {
      const img = new Image();
      img.src = "data:image/png;base64," + data.heatmap;
      img.alt = "Heatmap";
      heatmapWrap.innerHTML = "";
      heatmapWrap.appendChild(img);
    }

    errorDiv.classList.add("hidden");
    resultCard.classList.remove("hidden");
  } catch (err) {
    showError(err.message);
  } finally {
    runBtn.disabled = false;
    runBtn.textContent = "Analyze Scan";
  }
});

function showError(msg) {
  errorDiv.textContent = msg;
  errorDiv.classList.remove("hidden");
  resultCard.classList.add("hidden");
}
