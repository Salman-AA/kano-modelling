/**
 * Kano Global Modelling — Frontend Controller (Zero-build ES Module)
 * Connects to FastAPI endpoints for secure upload, async generation polling,
 * SSIM fidelity auditing, before/after comparison, human review, and ZIP export.
 */

const state = {
  health: null,
  presets: [],
  samples: [],
  selectedPresetIds: new Set(),
  upload: null,
  extraFiles: { back: null, detail: null },
  job: null,
  pollTimer: null,
  selectedVariantIds: new Set(),
  activeVariantId: null,
  pendingReviewDecision: "pending",
};

const $ = (id) => document.getElementById(id);

function showToast(message, type = "info") {
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = message;
  $("toastContainer").appendChild(el);
  setTimeout(() => el.remove(), 4200);
}

async function apiFetch(url, options = {}) {
  const resp = await fetch(url, options);
  if (!resp.ok) {
    let detail = `Request failed (${resp.status})`;
    try {
      const data = await resp.json();
      if (data.detail) detail = data.detail;
    } catch {
      /* ignore non-JSON body */
    }
    throw new Error(detail);
  }
  return resp.json();
}

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function statusMeta(status) {
  if (status === "high") return { label: "Verified Match", cls: "score-high", tag: "tag-ok" };
  if (status === "review") return { label: "Review Suggested", cls: "score-review", tag: "tag-review" };
  return { label: "Low Match Flagged", cls: "score-low", tag: "tag-low" };
}

function reviewLabel(decision) {
  const map = {
    approved: "Approved",
    needs_review: "Flagged",
    rejected: "Rejected",
    pending: "Pending review",
  };
  return map[decision] || "Pending review";
}

// ---------------------------------------------------------------------------
// Initialization
// ---------------------------------------------------------------------------

async function init() {
  bindEvents();
  try {
    const [health, presets, samples] = await Promise.all([
      apiFetch("/api/health"),
      apiFetch("/api/presets"),
      apiFetch("/api/samples"),
    ]);
    state.health = health;
    state.presets = presets;
    state.samples = samples;

    $("maxMbLabel").textContent = String(health.max_upload_mb);
    $("retentionPill").textContent = `${health.retention_hours}h Auto-Delete`;

    const provPill = $("providerPill");
    if (health.is_live_ai) {
      provPill.textContent = `Live AI: ${health.ai_provider}`;
      provPill.classList.add("live");
    } else {
      provPill.textContent = "Local Fidelity Preview Mode";
      provPill.title = "Add GEMINI_API_KEY or REPLICATE_API_TOKEN in .env for live generative rendering.";
    }

    // Default to all 5 luxury presets selected.
    presets.forEach((p) => state.selectedPresetIds.add(p.id));
    renderPresets();
    renderSamples();
  } catch (err) {
    showToast(`Failed to connect to backend API: ${err.message}`, "error");
  }
}

function renderPresets() {
  const grid = $("presetsGrid");
  grid.innerHTML = "";
  state.presets.forEach((p) => {
    const card = document.createElement("button");
    card.type = "button";
    card.className = `preset-card ${state.selectedPresetIds.has(p.id) ? "selected" : ""}`;
    card.dataset.id = p.id;
    const grad = `linear-gradient(135deg, ${p.preview_gradient.join(", ")})`;
    card.innerHTML = `
      <div class="preset-swatch" style="background: ${grad}">
        <span class="preset-tone">${escapeHtml(p.lighting_tone)}</span>
        <span class="preset-check">${state.selectedPresetIds.has(p.id) ? "✓" : ""}</span>
      </div>
      <div class="preset-body">
        <strong>${escapeHtml(p.name)}</strong>
        <span>${escapeHtml(p.description)}</span>
      </div>
    `;
    card.addEventListener("click", () => togglePreset(p.id));
    grid.appendChild(card);
  });
  updatePresetUI();
}

function togglePreset(presetId) {
  if (state.selectedPresetIds.has(presetId)) {
    if (state.selectedPresetIds.size <= 1) {
      showToast("Keep at least 1 luxury preset selected.", "error");
      return;
    }
    state.selectedPresetIds.delete(presetId);
  } else {
    state.selectedPresetIds.add(presetId);
  }
  renderPresets();
}

function updatePresetUI() {
  const count = state.selectedPresetIds.size;
  $("selectedPresetCount").textContent = `${count} selected`;
  updateGenerateButton();
}

function renderSamples() {
  const container = $("sampleButtons");
  container.innerHTML = "";
  state.samples.forEach((s) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sample-btn";
    btn.innerHTML = `
      <img src="${escapeHtml(s.preview_url)}" alt="${escapeHtml(s.name)}" />
      <div>
        <strong>${escapeHtml(s.name)}</strong>
        <span>${escapeHtml(s.description)}</span>
      </div>
    `;
    btn.addEventListener("click", () => loadSample(s.id));
    container.appendChild(btn);
  });
}

function getSelectedGender() {
  const val = $("presentationSelect")?.value;
  return val === "male" || val === "female" ? val : null;
}

function updateGenerateButton() {
  const gender = getSelectedGender();
  const ready = Boolean(state.upload && state.selectedPresetIds.size >= 1 && gender);
  $("generateBtn").disabled = !ready;
  if (!state.upload) {
    $("generateNote").textContent = "Upload a garment or click a sample to begin.";
  } else if (!gender) {
    $("generateNote").textContent = "Select Male Model or Female Model (required) to continue.";
  } else {
    $("generateNote").textContent = `Ready to generate ${state.selectedPresetIds.size} fidelity-locked ${gender} model variant${state.selectedPresetIds.size > 1 ? "s" : ""}.`;
  }
}

// ---------------------------------------------------------------------------
// Uploads & Sample Loading
// ---------------------------------------------------------------------------

async function handlePrimaryUpload(file) {
  if (!file) return;
  const maxBytes = ((state.health && state.health.max_upload_mb) || 12) * 1024 * 1024;
  if (file.size > maxBytes) {
    showToast(`File is too large (${(file.size / 1024 / 1024).toFixed(1)} MB). Max allowed is ${Math.round(maxBytes / 1024 / 1024)} MB.`, "error");
    return;
  }

  const form = new FormData();
  form.append("file", file);
  if (state.extraFiles.back) form.append("back_view", state.extraFiles.back);
  if (state.extraFiles.detail) form.append("detail_view", state.extraFiles.detail);

  try {
    showToast("Uploading & stripping EXIF metadata…");
    const rec = await apiFetch("/api/uploads", { method: "POST", body: form });
    applyUploadRecord(rec);
    showToast("Garment uploaded securely.", "success");
  } catch (err) {
    const msg = err.message === "Failed to fetch"
      ? "Cannot reach the server at http://127.0.0.1:8000 — make sure run.ps1 is running."
      : err.message;
    showToast(msg, "error");
  }
}

async function loadSample(sampleId) {
  try {
    const rec = await apiFetch(`/api/samples/${encodeURIComponent(sampleId)}/upload`, {
      method: "POST",
    });
    state.extraFiles = { back: null, detail: null };
    $("backStatus").textContent = "Hidden seams & zips";
    $("detailStatus").textContent = "Embroidery & weave";
    $("backSlot").classList.remove("filled");
    $("detailSlot").classList.remove("filled");
    applyUploadRecord(rec);
    showToast("Loaded sample garment — ready to generate.", "success");
  } catch (err) {
    showToast(err.message, "error");
  }
}

function applyUploadRecord(rec) {
  state.upload = rec;
  $("dropzoneEmpty").hidden = true;
  $("dropzonePreview").hidden = false;
  $("primaryPreviewImg").src = rec.primary.url;
  $("primaryFilename").textContent = rec.primary.filename;
  $("primaryDims").textContent = `${rec.primary.width}×${rec.primary.height}px · ${(rec.primary.size_bytes / 1024).toFixed(0)} KB`;
  $("deleteUploadBtn").hidden = false;
  renderWarnings(rec.warnings || []);
  updateGenerateButton();
}

async function deleteCurrentUpload() {
  if (!state.upload) return;
  try {
    await apiFetch(`/api/uploads/${state.upload.upload_id}`, { method: "DELETE" });
    state.upload = null;
    state.job = null;
    state.selectedVariantIds.clear();
    if (state.pollTimer) clearInterval(state.pollTimer);
    $("dropzoneEmpty").hidden = false;
    $("dropzonePreview").hidden = true;
    $("deleteUploadBtn").hidden = true;
    $("progressCard").hidden = true;
    $("inspectorCard").hidden = true;
    $("gallerySection").hidden = true;
    $("exportBar").hidden = true;
    $("warningsBanner").hidden = true;
    updateGenerateButton();
    showToast("All uploaded photos and derived outputs were permanently deleted.", "success");
  } catch (err) {
    showToast(err.message, "error");
  }
}

// ---------------------------------------------------------------------------
// Job Generation & Polling
// ---------------------------------------------------------------------------

async function startGeneration() {
  if (!state.upload) return;
  const gender = getSelectedGender();
  if (!gender) {
    showToast("Please select Male Model or Female Model before generating.", "error");
    return;
  }
  const payload = {
    upload_id: state.upload.upload_id,
    preset_ids: Array.from(state.selectedPresetIds),
    custom_prompt: $("customPromptInput").value.trim() || null,
    conditioning_strength: Number($("conditioningSlider").value) / 100,
    model_gender: gender,
    model_presentation: gender === "male" ? "editorial_male" : "editorial_female",
  };

  $("generateBtn").disabled = true;
  $("progressCard").hidden = false;
  $("gallerySection").hidden = true;
  $("exportBar").hidden = true;
  state.selectedVariantIds.clear();

  try {
    const job = await apiFetch("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.job = job;
    updateProgressUI(job);
    if (state.pollTimer) clearInterval(state.pollTimer);
    state.pollTimer = setInterval(pollJob, 700);
  } catch (err) {
    $("progressCard").hidden = true;
    updateGenerateButton();
    showToast(err.message, "error");
  }
}

async function pollJob() {
  if (!state.job) return;
  try {
    const job = await apiFetch(`/api/jobs/${state.job.job_id}`);
    state.job = job;
    updateProgressUI(job);
    renderWarnings(job.warnings || []);

    if (job.segmented_url) {
      renderInspector(job);
    }
    if (job.variants && job.variants.length > 0) {
      renderGallery(job);
    }

    if (["completed", "partial_review_needed", "failed"].includes(job.status)) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      updateGenerateButton();

      if (job.status === "failed") {
        showToast(job.error || "Pipeline failed.", "error");
      } else {
        setTimeout(() => {
          $("progressCard").hidden = true;
        }, 900);
        // Auto-select verified variants for effortless export.
        job.variants.forEach((v) => {
          if (v.metrics && v.metrics.status !== "low") {
            state.selectedVariantIds.add(v.variant_id);
          }
        });
        renderGallery(job);
        updateExportBar();
        if (job.status === "partial_review_needed") {
          showToast("Finished! Please inspect flagged variants before publishing.", "info");
        } else {
          showToast("All luxury variants verified and ready for export.", "success");
        }
      }
    }
  } catch (err) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
    showToast(err.message, "error");
  }
}

function updateProgressUI(job) {
  $("progressPct").textContent = `${job.progress_percent}%`;
  $("progressFill").style.width = `${job.progress_percent}%`;
  $("progressMessage").textContent = job.current_stage_message;
  $("progressHeading").textContent =
    job.status === "completed" || job.status === "partial_review_needed"
      ? "Generation Complete"
      : job.status === "failed"
      ? "Generation Failed"
      : "Generating Fidelity-Locked Variants…";

  const order = ["segmenting", "conditioning", "generating", "validating", "completed"];
  const curIdx = order.indexOf(
    job.status === "partial_review_needed" ? "completed" : job.status
  );
  document.querySelectorAll("#stageSteps span").forEach((el) => {
    const idx = order.indexOf(el.dataset.stage);
    el.classList.remove("active", "done");
    if (curIdx > idx) el.classList.add("done");
    else if (curIdx === idx) el.classList.add("active");
  });
}

function renderWarnings(warnings) {
  const banner = $("warningsBanner");
  if (!warnings || warnings.length === 0) {
    banner.hidden = true;
    return;
  }
  banner.hidden = false;
  banner.innerHTML = warnings.map((w) => `<div>⚠ ${escapeHtml(w)}</div>`).join("");
}

function renderInspector(job) {
  $("inspectorCard").hidden = false;
  $("inspectSegmented").src = job.segmented_url || "";
  $("inspectMask").src = job.mask_url || "";
  $("inspectEdgeMap").src = job.edge_map_url || "";
  $("segEngineTag").textContent = `Engine: ${job.segmentation_engine || "default"}`;
  $("segCoverage").textContent =
    job.segmentation_coverage != null
      ? `${(job.segmentation_coverage * 100).toFixed(1)}% coverage`
      : "—";

  const swatches = $("dominantSwatches");
  swatches.innerHTML = (job.dominant_colors || [])
    .map(
      (s) => `
      <div class="swatch-row">
        <span class="swatch-chip" style="background:${escapeHtml(s.hex)}"></span>
        <span class="swatch-hex">${escapeHtml(s.hex)}</span>
        <span class="swatch-pct">${(s.coverage * 100).toFixed(0)}%</span>
      </div>`
    )
    .join("");
}

function renderGallery(job) {
  $("gallerySection").hidden = false;
  const grid = $("galleryGrid");
  grid.innerHTML = "";

  job.variants.forEach((v) => {
    const m = v.metrics;
    const meta = statusMeta(m?.status || "review");
    const isSelected = state.selectedVariantIds.has(v.variant_id);

    const card = document.createElement("article");
    card.className = `variant-card ${isSelected ? "selected" : ""}`;
    card.innerHTML = `
      <div class="variant-media" data-open="${escapeHtml(v.variant_id)}">
        <img src="${escapeHtml(v.image_url)}" alt="${escapeHtml(v.preset_name)}" loading="lazy" />
        <label class="variant-select-wrap" title="Select for ZIP export">
          <input type="checkbox" ${isSelected ? "checked" : ""} data-select="${escapeHtml(v.variant_id)}" />
          Select
        </label>
        <span class="score-pill ${meta.cls}">${m ? `${m.overall_score.toFixed(1)}%` : "—"}</span>
      </div>
      <div class="variant-body">
        <div class="variant-title-row">
          <h3>${escapeHtml(v.preset_name)}</h3>
          <span class="tag ${meta.tag}">${meta.label}</span>
        </div>
        <div class="metric-bars">
          <div class="metric-mini"><span>SSIM</span><strong>${m ? m.ssim.toFixed(3) : "—"}</strong></div>
          <div class="metric-mini"><span>Color</span><strong>${m ? `${(m.color_match * 100).toFixed(0)}%` : "—"}</strong></div>
          <div class="metric-mini"><span>Edges</span><strong>${m ? `${(m.edge_correlation * 100).toFixed(0)}%` : "—"}</strong></div>
        </div>
        <div class="hint-sm">
          Attempt #${v.attempt} · ${reviewLabel(v.review_decision)} · ${v.is_live_ai ? "Live AI" : "Local Preview"}
        </div>
        <div class="variant-foot">
          <button type="button" class="btn btn-primary btn-sm" data-open="${escapeHtml(v.variant_id)}">
            Compare &amp; Review
          </button>
          <button type="button" class="btn btn-ghost btn-sm" data-regen="${escapeHtml(v.variant_id)}" title="Regenerate with 99% strictness">
            ↻
          </button>
        </div>
      </div>
    `;

    card.querySelectorAll("[data-select]").forEach((cb) => {
      cb.addEventListener("click", (e) => e.stopPropagation());
      cb.addEventListener("change", (e) => {
        if (e.target.checked) state.selectedVariantIds.add(v.variant_id);
        else state.selectedVariantIds.delete(v.variant_id);
        card.classList.toggle("selected", e.target.checked);
        updateExportBar();
      });
    });

    card.querySelectorAll("[data-open]").forEach((el) => {
      el.addEventListener("click", () => openInspectModal(v.variant_id));
    });

    card.querySelectorAll("[data-regen]").forEach((el) => {
      el.addEventListener("click", (e) => {
        e.stopPropagation();
        regenerateVariant(v.variant_id, 0.99);
      });
    });

    grid.appendChild(card);
  });

  updateExportBar();
}

function updateExportBar() {
  const count = state.selectedVariantIds.size;
  $("exportBar").hidden = !state.job || state.job.variants.length === 0;
  $("exportCount").textContent = `${count} variant${count === 1 ? "" : "s"} selected`;
  $("exportZipBtn").disabled = count === 0;
}

// ---------------------------------------------------------------------------
// Inspection Modal, Compare Slider, Human Review & Regeneration
// ---------------------------------------------------------------------------

function openInspectModal(variantId) {
  const v = state.job?.variants.find((item) => item.variant_id === variantId);
  if (!v) return;
  state.activeVariantId = variantId;
  state.pendingReviewDecision = v.review_decision || "pending";

  $("modalTitle").textContent = v.preset_name;
  $("modalBadge").textContent = `Attempt #${v.attempt} · ${v.is_live_ai ? v.provider_used : "Local Fidelity Preview"}`;
  $("modalResultImg").src = v.image_url;
  $("compareBaseImg").src = v.image_url;
  $("compareRefImg").src = state.job.segmented_url || state.upload?.primary.url || "";
  $("modalHeatmapImg").src = v.metrics?.diff_heatmap_url || v.image_url;
  $("modalPositivePrompt").textContent = v.prompt_used;
  $("modalNegativePrompt").textContent = v.negative_prompt_used;
  $("reviewNotesInput").value = v.review_notes || "";
  $("regenSlider").value = String(Math.min(100, Math.round(v.conditioning_strength * 100) + 3));
  $("regenSliderVal").textContent = `${$("regenSlider").value}%`;

  const m = v.metrics;
  const meta = statusMeta(m?.status || "review");
  $("modalMetrics").innerHTML = m
    ? `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.45rem;">
        <strong>Fidelity Score: ${m.overall_score.toFixed(1)}%</strong>
        <span class="tag ${meta.tag}">${meta.label}</span>
      </div>
      <div class="metric-bars" style="margin-bottom:0.5rem;">
        <div class="metric-mini"><span>SSIM</span><strong>${m.ssim.toFixed(3)}</strong></div>
        <div class="metric-mini"><span>Color Δ</span><strong>${m.mean_color_delta.toFixed(1)}</strong></div>
        <div class="metric-mini"><span>Edges</span><strong>${(m.edge_correlation * 100).toFixed(0)}%</strong></div>
      </div>
      <p class="hint-sm" style="margin:0;">${escapeHtml(m.explanation)}</p>
    `
    : `<p class="hint-sm">Metrics unavailable.</p>`;

  updateReviewButtonActive();
  switchModalMode("result");
  $("inspectModal").hidden = false;
}

function closeInspectModal() {
  $("inspectModal").hidden = true;
  state.activeVariantId = null;
}

function switchModalMode(mode) {
  document.querySelectorAll(".view-tab").forEach((t) => {
    t.classList.toggle("active", t.dataset.mode === mode);
  });
  $("modalResultImg").hidden = mode !== "result";
  $("compareWrap").hidden = mode !== "compare";
  $("modalHeatmapImg").hidden = mode !== "heatmap";
  $("heatmapLegend").hidden = mode !== "heatmap";
}

function updateReviewButtonActive() {
  document.querySelectorAll(".btn-review").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.decision === state.pendingReviewDecision);
  });
}

async function saveReviewDecision() {
  if (!state.job || !state.activeVariantId) return;
  try {
    const updated = await apiFetch(
      `/api/jobs/${state.job.job_id}/variants/${state.activeVariantId}/review`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          decision: state.pendingReviewDecision,
          notes: $("reviewNotesInput").value,
        }),
      }
    );
    replaceVariant(updated);
    showToast("Review decision saved.", "success");
  } catch (err) {
    showToast(err.message, "error");
  }
}

async function regenerateVariant(variantId, strength) {
  if (!state.job) return;
  try {
    showToast(`Regenerating variant with ${Math.round(strength * 100)}% lock…`);
    const updated = await apiFetch(
      `/api/jobs/${state.job.job_id}/variants/${variantId}/regenerate`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ conditioning_strength: strength }),
      }
    );
    replaceVariant(updated);
    if (state.activeVariantId === variantId) {
      openInspectModal(variantId);
    }
    showToast("Variant regenerated and re-verified.", "success");
  } catch (err) {
    showToast(err.message, "error");
  }
}

function replaceVariant(updated) {
  const idx = state.job.variants.findIndex((v) => v.variant_id === updated.variant_id);
  if (idx >= 0) {
    state.job.variants[idx] = updated;
    renderGallery(state.job);
  }
}

// ---------------------------------------------------------------------------
// Export Helpers
// ---------------------------------------------------------------------------

function downloadSingleVariant(variantId) {
  if (!state.job) return;
  const fmt = $("exportFormatSelect").value;
  const size = $("exportSizeSelect").value;
  const url = `/api/jobs/${state.job.job_id}/variants/${variantId}/export?format=${fmt}&size=${size}`;
  window.location.href = url;
}

function downloadSelectedZip() {
  if (!state.job || state.selectedVariantIds.size === 0) return;
  const fmt = $("exportFormatSelect").value;
  const size = $("exportSizeSelect").value;
  const ids = Array.from(state.selectedVariantIds).join(",");
  const url = `/api/jobs/${state.job.job_id}/export-bundle?variant_ids=${encodeURIComponent(ids)}&format=${fmt}&size=${size}`;
  window.location.href = url;
  showToast("Preparing ZIP export with fidelity audit report…", "success");
}

// ---------------------------------------------------------------------------
// Event Wiring
// ---------------------------------------------------------------------------

function bindEvents() {
  const dz = $("dropzone");
  const primaryInput = $("primaryFileInput");

  primaryInput.addEventListener("click", (e) => e.stopPropagation());
  dz.addEventListener("click", (e) => {
    if (e.target === primaryInput) return;
    primaryInput.click();
  });
  dz.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      primaryInput.click();
    }
  });
  dz.addEventListener("dragover", (e) => {
    e.preventDefault();
    dz.classList.add("dragover");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    const file = e.dataTransfer?.files?.[0];
    if (file) handlePrimaryUpload(file);
  });

  primaryInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) handlePrimaryUpload(file);
    // Reset value so selecting the same file again still triggers 'change'.
    e.target.value = "";
  });

  $("backFileInput").addEventListener("change", (e) => {
    const file = e.target.files?.[0] || null;
    state.extraFiles.back = file;
    $("backStatus").textContent = file ? file.name : "Hidden seams & zips";
    $("backSlot").classList.toggle("filled", Boolean(file));
  });

  $("detailFileInput").addEventListener("change", (e) => {
    const file = e.target.files?.[0] || null;
    state.extraFiles.detail = file;
    $("detailStatus").textContent = file ? file.name : "Embroidery & weave";
    $("detailSlot").classList.toggle("filled", Boolean(file));
  });

  $("deleteUploadBtn").addEventListener("click", deleteCurrentUpload);

  $("conditioningSlider").addEventListener("input", (e) => {
    $("conditioningValue").textContent = `${e.target.value}%`;
  });

  $("regenSlider").addEventListener("input", (e) => {
    $("regenSliderVal").textContent = `${e.target.value}%`;
  });

  $("generateBtn").addEventListener("click", startGeneration);
  $("presentationSelect").addEventListener("change", updateGenerateButton);

  $("selectAllBtn").addEventListener("click", () => {
    if (!state.job) return;
    state.job.variants.forEach((v) => state.selectedVariantIds.add(v.variant_id));
    renderGallery(state.job);
  });

  $("selectVerifiedBtn").addEventListener("click", () => {
    if (!state.job) return;
    state.selectedVariantIds.clear();
    state.job.variants.forEach((v) => {
      if (v.metrics?.status === "high") state.selectedVariantIds.add(v.variant_id);
    });
    renderGallery(state.job);
  });

  $("exportZipBtn").addEventListener("click", downloadSelectedZip);

  // Modal controls
  $("closeModalBtn").addEventListener("click", closeInspectModal);
  $("inspectModal").addEventListener("click", (e) => {
    if (e.target === $("inspectModal")) closeInspectModal();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !$("inspectModal").hidden) closeInspectModal();
  });

  document.querySelectorAll(".view-tab").forEach((tab) => {
    tab.addEventListener("click", () => switchModalMode(tab.dataset.mode));
  });

  $("compareSlider").addEventListener("input", (e) => {
    const pct = `${e.target.value}%`;
    $("compareOverlay").style.setProperty("--split", pct);
    $("compareDivider").style.setProperty("--split", pct);
  });

  document.querySelectorAll(".btn-review").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.pendingReviewDecision = btn.dataset.decision;
      updateReviewButtonActive();
    });
  });

  $("saveReviewBtn").addEventListener("click", saveReviewDecision);
  $("modalRegenBtn").addEventListener("click", () => {
    if (!state.activeVariantId) return;
    regenerateVariant(state.activeVariantId, Number($("regenSlider").value) / 100);
  });
  $("modalDownloadBtn").addEventListener("click", () => {
    if (state.activeVariantId) downloadSingleVariant(state.activeVariantId);
  });

  bindChatWidget();
}

// ---------------------------------------------------------------------------
// Kano Global Modelling FAQ AI Chatbot Widget
// ---------------------------------------------------------------------------

const CHAT_SUPPORT_URL = "https://wa.me/qr/4IREVPSIWLSYE1?s=p";
const CHAT_MAX_CHARS = 1000;
const chatState = {
  open: false,
  busy: false,
  greeted: false,
  history: [],
};

function appendChatTextWithLinks(container, text) {
  const urlPattern = /(https:\/\/[^\s<>"]+)/g;
  const parts = String(text ?? "").split(urlPattern);
  parts.forEach((part) => {
    if (/^https:\/\/[^\s<>"]+$/.test(part)) {
      const a = document.createElement("a");
      a.href = part;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.textContent = part === CHAT_SUPPORT_URL ? "WhatsApp Support" : part;
      container.appendChild(a);
    } else if (part) {
      container.appendChild(document.createTextNode(part));
    }
  });
}

function addChatBubble(role, text) {
  const box = $("chatMessages");
  const el = document.createElement("div");
  el.className = `chat-bubble ${role}`;
  appendChatTextWithLinks(el, text);
  box.appendChild(el);
  box.scrollTop = box.scrollHeight;
  return el;
}

function setChatError(msg) {
  const errEl = $("chatError");
  if (!errEl) return;
  if (!msg) {
    errEl.hidden = true;
    errEl.textContent = "";
  } else {
    errEl.hidden = false;
    errEl.textContent = msg;
  }
}

function toggleChatPanel(forceOpen) {
  const next = typeof forceOpen === "boolean" ? forceOpen : !chatState.open;
  chatState.open = next;
  const panel = $("chatPanel");
  const toggleBtn = $("chatToggleBtn");
  panel.hidden = !next;
  toggleBtn.hidden = next;
  toggleBtn.setAttribute("aria-expanded", String(next));

  if (next && !chatState.greeted) {
    chatState.greeted = true;
    addChatBubble(
      "assistant",
      "Hello! Welcome to Kano Global Modelling — I'm here to help. Feel free to ask how to upload a garment photo, save your generated images, or get better results!"
    );
  }
  if (next) {
    setTimeout(() => $("chatInput")?.focus(), 60);
  }
}

async function sendChatMessage(rawText) {
  if (chatState.busy) return;
  const text = String(rawText ?? "").trim();
  if (!text) {
    setChatError("Please type a question before sending.");
    $("chatInput")?.focus();
    return;
  }
  if (text.length > CHAT_MAX_CHARS) {
    setChatError(`Please keep your message under ${CHAT_MAX_CHARS} characters.`);
    return;
  }

  setChatError("");
  $("chatInput").value = "";
  addChatBubble("user", text);

  chatState.busy = true;
  $("chatSendBtn").disabled = true;
  $("chatInput").disabled = true;
  const loadingEl = addChatBubble("loading", "Thinking…");

  try {
    const data = await apiFetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: text,
        history: chatState.history.slice(-8),
      }),
    });
    loadingEl.remove();
    const reply = data.reply || `Sorry, I couldn't answer that. Please contact us on WhatsApp: ${CHAT_SUPPORT_URL}`;
    addChatBubble("assistant", reply);
    chatState.history.push({ role: "user", content: text });
    chatState.history.push({ role: "assistant", content: reply });
  } catch (err) {
    loadingEl.remove();
    const detail =
      err.message === "Failed to fetch"
        ? `Sorry, I couldn't reach the server right now. Please try again or contact WhatsApp support: ${CHAT_SUPPORT_URL}`
        : err.message;
    addChatBubble("error", detail);
  } finally {
    chatState.busy = false;
    $("chatSendBtn").disabled = false;
    $("chatInput").disabled = false;
    $("chatInput").focus();
  }
}

function bindChatWidget() {
  const toggleBtn = $("chatToggleBtn");
  const closeBtn = $("chatCloseBtn");
  const form = $("chatForm");
  if (!toggleBtn || !closeBtn || !form) return;

  toggleBtn.addEventListener("click", () => toggleChatPanel());
  closeBtn.addEventListener("click", () => toggleChatPanel(false));

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    sendChatMessage($("chatInput").value);
  });

  $("chatInput").addEventListener("input", () => setChatError(""));

  document.querySelectorAll(".chat-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      if (!chatState.open) toggleChatPanel(true);
      sendChatMessage(chip.dataset.q || chip.textContent);
    });
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && chatState.open && $("inspectModal").hidden) {
      toggleChatPanel(false);
    }
  });
}

init();
