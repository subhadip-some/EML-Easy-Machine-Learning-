const $ = (selector) => document.querySelector(selector);
const state = { datasetId: null, overview: null, task: null, results: [], selectedFile: null, selectedModel: null };
const algorithms = {
    classification: [
        ["Logistic Regression", "Linear classification"],
        ["Decision Tree", "Rule-based model"],
        ["Random Forest", "Ensemble of trees"],
        ["KNN", "Neighbour-based model"],
        ["SVM", "Support vector model"]
    ],
    regression: [
        ["Linear Regression", "Linear relationship"],
        ["Ridge", "Regularized regression"],
        ["Decision Tree", "Rule-based model"],
        ["Random Forest", "Ensemble of trees"],
        ["KNN", "Neighbour-based model"],
        ["SVR", "Support vector regression"]
    ]
};

function toast(message, isError = false) {
    const el = $("#toast");
    el.textContent = message;
    el.className = `toast show${isError ? " error" : ""}`;
    clearTimeout(toast.timer);
    toast.timer = setTimeout(() => el.className = "toast", 3200);
}
function showError(message, target = "#uploadMessage") {
    $(target).textContent = message;
    $(target).classList.add("error-text");
    toast(message, true);
}
function clearError(target) {
    $(target).classList.remove("error-text");
}
function formatNumber(value) {
    return Number(value || 0).toLocaleString();
}
function reveal(id) {
    $(id).classList.remove("hidden");
}
function setWorkspaceStatus(text) {
    $("#workspaceStatus").textContent = text;
}
function escapeHtml(value) {
    return String(value ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function inferTaskFromTarget(target) {
    const unique = state.overview.unique_counts?.[target] ?? 0;
    const dtype = state.overview.dtypes?.[target] || "";
    return dtype.includes("object") || dtype.includes("category") || dtype.includes("bool") || unique <= 20
        ? "classification" : "regression";
}
function totalMissing(missing) {
    return Object.values(missing || {}).reduce((sum, value) => sum + Number(value || 0), 0);
}
function renderOverview(data, filename) {
    state.overview = data;
    $("#datasetTitle").textContent = filename || "Uploaded dataset";
    $("#rowCount").textContent = formatNumber(data.rows);
    $("#columnCount").textContent = formatNumber(data.columns);
    $("#missingCount").textContent = formatNumber(totalMissing(data.missing));
    const columns = data.column_names || [];
    const rows = data.preview || [];
    $("#previewTable thead").innerHTML = `<tr>${columns.map(c => `<th>${escapeHtml(c)}</th>`).join("")}</tr>`;
    $("#previewTable tbody").innerHTML = rows.map(row => `<tr>${columns.map(c => `<td>${escapeHtml(row[c] === null ? "—" : row[c])}</td>`).join("")}</tr>`).join("");
    $("#columnDetails").innerHTML = columns.map(c => `<span class="column-chip">${escapeHtml(c)} <span>${escapeHtml(data.dtypes?.[c] || "unknown")} · ${formatNumber(data.unique_counts?.[c])} unique</span></span>`).join("");
    $("#targetSelect").innerHTML = `<option value="">Select a target column</option>` + columns.map(c => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join("");
    reveal("#overviewPanel");
    reveal("#targetPanel");
    setWorkspaceStatus("Dataset ready · choose a target");
}
function renderAlgorithms() {
    const list = algorithms[state.task] || [];
    $("#algorithmGrid").innerHTML = list.map(([name, desc]) => `<label class="algo-option"><input type="checkbox" value="${escapeHtml(name)}"><span><b>${escapeHtml(name)}</b><small>${escapeHtml(desc)}</small></span></label>`).join("");
    $("#algorithmCount").textContent = "0 selected";
    $("#trainBtn").disabled = true;
}
function updateTarget() {
    const target = $("#targetSelect").value;
    if (!target) {
        state.task = null;
        $("#taskName").textContent = "Waiting for target";
        $("#taskDescription").textContent = "Choose a target column to detect the ML task.";
        $("#recommendationText").textContent = "Select a target column to see suggested algorithms.";
        $("#suggestedAlgorithms").innerHTML = "";
        $("#trainingPanel").classList.add("hidden");
        return;
    }
    state.task = inferTaskFromTarget(target);
    const names = algorithms[state.task].map(item => item[0]);
    $("#taskName").textContent = state.task === "classification" ? "Classification" : "Regression";
    $("#taskDescription").textContent = state.task === "classification"
        ? "Predicting a category or a target with a small number of unique values."
        : "Predicting a continuous numeric value.";
    $("#recommendationText").textContent = `These ${state.task} algorithms are available for your selected target:`;
    $("#suggestedAlgorithms").innerHTML = names.map(n => `<span>${escapeHtml(n)}</span>`).join("");
    renderAlgorithms();
    reveal("#trainingPanel");
    $("#trainingMessage").textContent = "Select at least one algorithm to continue.";
    clearError("#trainingMessage");
}
function selectedAlgorithms() {
    return [...document.querySelectorAll("#algorithmGrid input:checked")].map(input => input.value);
}
function updateAlgorithmCount() {
    const count = selectedAlgorithms().length;
    $("#algorithmCount").textContent = `${count} selected`;
    $("#trainBtn").disabled = count === 0;
    $("#trainingMessage").textContent = count ? `${count} algorithm${count > 1 ? "s" : ""} ready to train.` : "Select at least one algorithm to continue.";
}
async function api(url, options = {}) {
    const response = await fetch(url, options);
    let data;
    try { data = await response.json(); } catch { throw new Error("The server returned an unreadable response."); }
    if (!response.ok) throw new Error(data.error || `Request failed (${response.status}).`);
    return data;
}
async function uploadDataset() {
    const file = state.selectedFile;
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".csv")) return showError("Please choose a CSV file.");
    if (file.size > 16 * 1024 * 1024) return showError("File is larger than the 16 MB upload limit.");
    const form = new FormData();
    form.append("dataset", file);
    $("#uploadBtn").disabled = true;
    $("#uploadBtn").textContent = "Uploading…";
    $("#uploadMessage").textContent = "Uploading and reading your dataset…";
    clearError("#uploadMessage");
    try {
        const data = await api("/api/upload", { method: "POST", body: form });
        state.datasetId = data.dataset_id;
        renderOverview(data.overview, file.name);
        $("#uploadMessage").textContent = "Dataset uploaded successfully.";
        toast("Dataset uploaded. Choose your target column.");
        $("#overviewPanel").scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (error) {
        showError(error.message);
    } finally {
        $("#uploadBtn").disabled = !state.selectedFile;
        $("#uploadBtn").innerHTML = 'Upload dataset <span>→</span>';
    }
}
function renderResults(data) {
    state.results = (data.results || []).filter(item => !item.error);
    state.selectedModel = null;
    const metrics = data.task === "classification"
        ? [["Accuracy", "accuracy"], ["Precision", "precision"], ["Recall", "recall"], ["F1 score", "f1"]]
        : [["MAE", "mae"], ["MSE", "mse"], ["RMSE", "rmse"], ["R² score", "r2"]];
    const successful = state.results;
    const errors = (data.results || []).filter(item => item.error);
    if (!successful.length) {
        $("#resultsContent").innerHTML = `<p class="error-text">None of the selected models completed successfully.</p>` + errors.map(x => `<p class="error-text">${escapeHtml(x.name)}: ${escapeHtml(x.error)}</p>`).join("");
        $("#exportArea").classList.add("hidden");
        reveal("#resultsPanel");
        return;
    }
    const scoreKey = data.task === "classification" ? "accuracy" : "r2";
    const best = [...successful].sort((a, b) => (Number(b.metrics?.[scoreKey] ?? -Infinity) - Number(a.metrics?.[scoreKey] ?? -Infinity)))[0];
    state.selectedModel = best.name;
    $("#resultsSubtitle").textContent = `${data.task === "classification" ? "Classification" : "Regression"} · Target: ${data.target} · Test size: ${Math.round(data.test_size * 100)}%`;
    $("#resultsContent").innerHTML = `
    <div class="stat-grid result-stats">${metrics.map(([label, key]) => `<div class="stat-card"><span>${label.toUpperCase()}</span><b>${best.metrics[key] ?? "—"}</b><small>Best model · ${escapeHtml(best.name)}</small></div>`).join("")}</div>
    <div class="table-heading"><div><b>Algorithm comparison</b><span>${successful.length} successful model(s)</span></div></div>
    <div class="table-wrap"><table class="results-table"><thead><tr><th>ALGORITHM</th>${metrics.map(([label]) => `<th>${label.toUpperCase()}</th>`).join("")}<th>STATUS</th></tr></thead><tbody>
    ${successful.map(item => `<tr class="${item.name === best.name ? "best-row" : ""}"><td><b>${escapeHtml(item.name)}</b>${item.name === best.name ? '<span class="best-pill">TOP SCORE</span>' : ""}</td>${metrics.map(([label, key]) => `<td>${item.metrics?.[key] ?? "—"}</td>`).join("")}<td><span class="tag tag-success">Trained</span></td></tr>`).join("")}
    ${errors.map(item => `<tr><td>${escapeHtml(item.name)}</td><td colspan="${metrics.length}"><span class="error-text">${escapeHtml(item.error)}</span></td><td>Failed</td></tr>`).join("")}
    </tbody></table></div>`;
    $("#exportModel").innerHTML = successful.map(item => `<option value="${escapeHtml(item.name)}">${escapeHtml(item.name)}</option>`).join("");
    $("#exportArea").classList.remove("hidden");
    reveal("#resultsPanel");
}
async function trainModels() {
    const chosen = selectedAlgorithms();
    if (!state.datasetId || !$("#targetSelect").value || !chosen.length) return;
    $("#trainBtn").disabled = true;
    $("#trainBtn").textContent = "Training…";
    reveal("#trainingLoader");
    $("#trainingMessage").textContent = "Training in progress. Please keep this page open.";
    try {
        const data = await api("/api/train", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                dataset_id: state.datasetId,
                target: $("#targetSelect").value,
                algorithms: chosen,
                test_size: Number($("#testSize").value),
                random_state: Number($("#randomState").value || 42),
                tune: $("#tuneModels").checked
            })
        });
        renderResults(data);
        setWorkspaceStatus("Training complete · compare your results");
        $("#resultsPanel").scrollIntoView({ behavior: "smooth", block: "start" });
        toast("Training finished.");
    } catch (error) {
        showError(error.message, "#trainingMessage");
    } finally {
        $("#trainingLoader").classList.add("hidden");
        $("#trainBtn").disabled = selectedAlgorithms().length === 0;
        $("#trainBtn").innerHTML = 'Train selected models <span>→</span>';
    }
}
async function exportModel() {
    const name = $("#exportModel").value;
    if (!name) return;
    $("#exportBtn").disabled = true;
    $("#exportBtn").textContent = "Preparing…";
    $("#exportMessage").textContent = "Fitting the selected model on the full dataset…";
    $("#downloadLinks").classList.add("hidden");
    $("#reportPreview").classList.add("hidden");
    try {
        const selected = state.results.find(item => item.name === name);
        const data = await api("/api/export", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                dataset_id: state.datasetId,
                target: $("#targetSelect").value,
                name,
                metrics: selected?.metrics || null
            })
        });
        const base = `/api/export/${encodeURIComponent(data.export_id)}`;
        $("#downloadLinks").innerHTML = `<a href="${base}/model">↓ Download model (.joblib)</a><a href="${base}/report">↓ Download report (.json)</a>`;
        $("#downloadLinks").classList.remove("hidden");
        $("#reportContent").textContent = JSON.stringify(data.report, null, 2);
        $("#reportPreview").classList.remove("hidden");
        $("#exportMessage").textContent = "Your model and evaluation report are ready.";
        toast("Export created successfully.");
    } catch (error) {
        showError(error.message, "#exportMessage");
    } finally {
        $("#exportBtn").disabled = false;
        $("#exportBtn").innerHTML = 'Export model <span>↓</span>';
    }
}
function selectFile(file) {
    if (!file) return;
    state.selectedFile = file;
    $("#fileName").textContent = file.name;
    $("#fileMeta").textContent = `${(file.size / 1024).toFixed(1)} KB · CSV file`;
    $("#fileRow").classList.remove("hidden");
    $("#dropzone").classList.add("hidden");
    $("#uploadBtn").disabled = false;
    $("#uploadMessage").textContent = "File selected. Upload when you're ready.";
    clearError("#uploadMessage");
}
$("#datasetFile").addEventListener("change", e => selectFile(e.target.files[0]));
$("#removeFile").addEventListener("click", () => {
    state.selectedFile = null;
    $("#datasetFile").value = "";
    $("#fileRow").classList.add("hidden");
    $("#dropzone").classList.remove("hidden");
    $("#uploadBtn").disabled = true;
});
$("#dropzone").addEventListener("dragover", e => { e.preventDefault(); $("#dropzone").classList.add("dragover"); });
$("#dropzone").addEventListener("dragleave", () => $("#dropzone").classList.remove("dragover"));
$("#dropzone").addEventListener("drop", e => {
    e.preventDefault();
    $("#dropzone").classList.remove("dragover");
    selectFile(e.dataTransfer.files[0]);
});
$("#uploadBtn").addEventListener("click", uploadDataset);
$("#targetSelect").addEventListener("change", updateTarget);
$("#algorithmGrid").addEventListener("change", updateAlgorithmCount);
$("#trainBtn").addEventListener("click", trainModels);
$("#exportBtn").addEventListener("click", exportModel);
