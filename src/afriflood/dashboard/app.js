const status = document.querySelector("#status");
const cells = document.querySelector("#cells");

document.querySelector("#refresh").addEventListener("click", async () => {
  const horizon = document.querySelector("#horizon").value;
  status.textContent = "Loading forecast artifact…";
  cells.replaceChildren();

  try {
    const response = await fetch(`/v1/forecast/${horizon}`);
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.detail || `Request failed (${response.status})`);
    }
    status.textContent = `Issued ${new Date(result.issued_at).toLocaleString()} · ` +
      `${result.cells.length} cells · model ${result.model_version}`;
    for (const cell of result.cells) {
      const card = document.createElement("article");
      card.className = "card";
      const title = document.createElement("h3");
      title.textContent = `Cell ${cell.cell_id}`;
      const risk = document.createElement("p");
      risk.textContent = `Risk: ${(cell.probability * 100).toFixed(1)}% ` +
        `(interval ${(cell.lower_bound * 100).toFixed(1)}–` +
        `${(cell.upper_bound * 100).toFixed(1)}%)`;
      const data = document.createElement("p");
      data.textContent = `Population exposed: ${cell.exposed_population ?? "not reported"} · ` +
        `Uncertainty: ${cell.uncertainty_status}`;
      card.append(title, risk, data);
      cells.append(card);
    }
  } catch (error) {
    status.textContent = `Forecast unavailable: ${error.message}`;
  }
});

