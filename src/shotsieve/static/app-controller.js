(() => {
  function createController(deps) {
    const {
      state,
      uiStore,
      appUtils,
      stateModule,
      api,
      workflows,
      grid,
      notifications,
    } = deps;

    const {
      availableLearnedModels: availableLearnedModelsUtil,
      currentResourceProfile,
      escapeHtml,
      formatPhotoSupport,
      parseRuntimeStatusMap,
      runtimeDisplayName,
      runtimeStatusToken,
      summarizeAccelerators,
      summarizeAutoPriority,
    } = appUtils;

    const { fetchJson } = api;
    const { clearUiState, currentLibraryRoot, loadUiState, saveUiState } = uiStore;
    const { showToast } = notifications;

    const overlayFocusReturn = new Map();
    let libraryScopeGeneration = 0;
    let lastActivatedLibraryRoot;
    const OVERLAY_SELECTORS = ["#lightbox-overlay"];
    function overlayNodes() {
      return OVERLAY_SELECTORS
        .map((selector) => document.querySelector(selector))
        .filter((node) => node instanceof HTMLElement);
    }

    function supportsNativeDialog(overlay) {
      return typeof window.HTMLDialogElement !== "undefined"
        && overlay instanceof HTMLDialogElement
        && typeof overlay.showModal === "function"
        && typeof overlay.close === "function";
    }

    function overlayIsOpen(overlay) {
      if (!(overlay instanceof HTMLElement)) {
        return false;
      }
      if (supportsNativeDialog(overlay)) {
        return overlay.open;
      }
      return overlay.hasAttribute("open") && !overlay.classList.contains("overlay-closed");
    }

    function backgroundModalRoots() {
      return [...document.querySelectorAll("[data-modal-root]")].filter((node) => node instanceof HTMLElement);
    }

    function setBackgroundModalState(isHidden) {
      backgroundModalRoots().forEach((node) => {
        if (!(node instanceof HTMLElement)) {
          return;
        }

        if (isHidden) {
          if (!node.hasAttribute("data-modal-aria-hidden")) {
            node.setAttribute("data-modal-aria-hidden", node.getAttribute("aria-hidden") ?? "");
          }
          node.inert = true;
          node.setAttribute("aria-hidden", "true");
          return;
        }

        node.inert = false;
        const previousAriaHidden = node.getAttribute("data-modal-aria-hidden");
        if (previousAriaHidden === null) {
          return;
        }
        if (previousAriaHidden) {
          node.setAttribute("aria-hidden", previousAriaHidden);
        } else {
          node.removeAttribute("aria-hidden");
        }
        node.removeAttribute("data-modal-aria-hidden");
      });
    }

    function focusFirstOverlayControl(overlay) {
      const [target] = overlayFocusableElements(overlay);
      if (target instanceof HTMLElement) {
        target.focus();
        return;
      }
      overlay.focus();
    }

    function overlayFocusableElements(overlay) {
      return [...overlay.querySelectorAll(
        "[data-overlay-initial-focus], [autofocus], button:not([disabled]):not([tabindex='-1']), [href]:not([tabindex='-1']), input:not([disabled]):not([type='hidden']):not([tabindex='-1']), select:not([disabled]):not([tabindex='-1']), textarea:not([disabled]):not([tabindex='-1']), [tabindex]:not([tabindex='-1'])",
      )].filter((node) => {
        if (!(node instanceof HTMLElement)) {
          return false;
        }
        return !node.hidden && node.getClientRects().length > 0;
      });
    }

    function restoreOverlayState(overlayId) {
      const hasOpenOverlay = overlayNodes().some((overlay) => overlayIsOpen(overlay));
      if (!hasOpenOverlay) {
        setBackgroundModalState(false);
      }

      const returnTarget = overlayFocusReturn.get(overlayId);
      overlayFocusReturn.delete(overlayId);
      if (
        !(returnTarget instanceof HTMLElement)
        || !returnTarget.isConnected
        || typeof returnTarget.focus !== "function"
        || returnTarget.hasAttribute("disabled")
      ) {
        return;
      }

      if (!returnTarget.isConnected || returnTarget.hasAttribute("disabled")) {
        return;
      }

      // Native dialog close events run after the dialog has left the top layer,
      // so restoring focus synchronously is both reliable and accessible. A
      // deferred animation-frame restore can leave focus on the closing dialog
      // long enough for callers and assistive technology to observe the wrong
      // target.
      returnTarget.focus();
    }

    function bindOverlayLifecycle(overlay) {
      if (!(overlay instanceof HTMLElement) || overlay.dataset.lifecycleBound === "true") {
        return;
      }

      if (supportsNativeDialog(overlay)) {
        overlay.addEventListener("cancel", (event) => {
          event.preventDefault();
          closeOverlay(overlay.id);
        });
      }

      overlay.addEventListener("keydown", (event) => {
        if (event.key === "Escape" && !supportsNativeDialog(overlay)) {
          event.preventDefault();
          closeOverlay(overlay.id);
          return;
        }

        if (event.key !== "Tab") {
          return;
        }

        const focusable = overlayFocusableElements(overlay);
        if (!focusable.length) {
          event.preventDefault();
          overlay.focus();
          return;
        }

        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        const activeElement = document.activeElement;

        if (focusable.length === 1) {
          event.preventDefault();
          first.focus();
          return;
        }

        if (event.shiftKey) {
          if (activeElement === first || activeElement === overlay) {
            event.preventDefault();
            last.focus();
          }
          return;
        }

        if (activeElement === last || activeElement === overlay) {
          event.preventDefault();
          first.focus();
        }
      });

      if (supportsNativeDialog(overlay)) {
        overlay.addEventListener("close", () => {
          overlay.classList.add("overlay-closed");
          restoreOverlayState(overlay.id);
        });
      }

      overlay.dataset.lifecycleBound = "true";
    }

    function setTab(tab, { focusButton = false } = {}) {
      state.tab = tab;
      document.querySelectorAll(".tab-button").forEach((button) => {
        const isActive = button.dataset.tab === tab;
        button.classList.toggle("active", isActive);
        button.setAttribute("aria-selected", isActive ? "true" : "false");
        button.tabIndex = isActive ? 0 : -1;
        if (isActive && focusButton) {
          button.focus();
        }
      });
      document.querySelectorAll(".tab-panel").forEach((panel) => {
        const isActive = panel.id === `tab-${tab}`;
        panel.classList.toggle("active", isActive);
        panel.hidden = !isActive;
      });

      if (tab === "compare" && workflows?.renderComparisonModelOptions && state.options) {
        const persisted = loadUiState();
        const scoringModes = availableLearnedModelsUtil(state.options);
        workflows.renderComparisonModelOptions(state.options, scoringModes, persisted);
      }
    }

    function openOverlay(overlayId) {
      const overlay = document.getElementById(overlayId);
      if (!(overlay instanceof HTMLElement)) {
        return;
      }

      bindOverlayLifecycle(overlay);

      // Keep the original opener when an already-open overlay is asked to
      // open again.  Replacing it with the overlay's close button would make
      // native-dialog focus restoration dependent on browser timing.
      if (!overlayIsOpen(overlay)) {
        const activeElement = document.activeElement;
        overlayFocusReturn.set(
          overlayId,
          activeElement instanceof HTMLElement && !overlay.contains(activeElement) ? activeElement : null,
        );
      }

      overlay.classList.remove("overlay-closed");

      if (supportsNativeDialog(overlay)) {
        overlay.classList.remove("overlay-fallback-active");
        if (!overlay.open) {
          overlay.showModal();
        }
      } else if (!overlay.hasAttribute("open")) {
        overlay.classList.add("overlay-fallback-active");
        overlay.setAttribute("open", "");
      }

      setBackgroundModalState(true);
      focusFirstOverlayControl(overlay);
    }

    function closeOverlay(overlayId) {
      const overlay = document.getElementById(overlayId);
      if (!(overlay instanceof HTMLElement) || !overlayIsOpen(overlay)) {
        return;
      }

      if (supportsNativeDialog(overlay)) {
        overlay.close();
        // Chromium normally dispatches `close` synchronously, but native
        // dialog focus cleanup is not identical across supported platforms.
        // Re-run the idempotent restoration after close() so the opener wins
        // over any user-agent focus fallback.
        restoreOverlayState(overlayId);
        return;
      }

      overlay.classList.add("overlay-closed");
      overlay.classList.remove("overlay-fallback-active");
      overlay.removeAttribute("open");
      restoreOverlayState(overlayId);
    }

    function applyTheme(theme) {
      document.documentElement.setAttribute("data-theme", theme);
      const themeToggle = document.getElementById("theme-toggle");
      if (!themeToggle) {
        return;
      }
      const nextThemeLabel = theme === "dark" ? "light" : "dark";
      themeToggle.textContent = theme === "dark" ? "🌙" : "☀️";
      themeToggle.setAttribute("aria-label", `Switch to ${nextThemeLabel} theme`);
      themeToggle.title = `Switch to ${nextThemeLabel} theme`;
    }

    function syncReviewRoot(root) {
      if (!root) {
        return "";
      }
      const rootFilter = document.getElementById("root-filter");
      if (!rootFilter) {
        return "";
      }

      const normalizedRoot = String(root)
        .replace(/[\\/]+/g, "/")
        .replace(/\/$/, "")
        .replace(/^(?:\.\/|~\/)+/, "")
        .toLowerCase();
      const options = [...rootFilter.options].map((option) => option.value).filter(Boolean);
      const exactMatch = options.find((option) => option === root);
      const suffixMatches = exactMatch
        ? [exactMatch]
        : options.filter((option) => {
          const normalizedOption = String(option)
            .replace(/[\\/]+/g, "/")
            .replace(/\/$/, "")
            .toLowerCase();
          return normalizedOption === normalizedRoot || normalizedOption.endsWith(`/${normalizedRoot}`);
        });
      const resolvedRoot = exactMatch || (suffixMatches.length === 1 ? suffixMatches[0] : "");
      if (resolvedRoot) {
        rootFilter.value = resolvedRoot;
      }
      return resolvedRoot;
    }

    function setReviewScope(root, { clearActiveSelection = true } = {}) {
      const rootFilter = document.getElementById("root-filter");
      if (!rootFilter) {
        return;
      }

      const scopeRoot = String(root || "").trim();
      if (scopeRoot && ![...rootFilter.options].some((option) => option.value === scopeRoot)) {
        rootFilter.add(new Option(scopeRoot, scopeRoot, false, false));
      }
      rootFilter.value = scopeRoot;
      if (rootFilter.value !== scopeRoot) {
        rootFilter.value = "";
      }

      state.reviewScopeInitialized = true;
      if (grid?.invalidateLoadedReviewSelection) {
        grid.invalidateLoadedReviewSelection({ clearActiveSelection });
      }
      state.activeId = null;
      state.detail = null;
      state.page = 0;
      if (grid?.renderReviewScope) {
        grid.renderReviewScope();
      }
    }

    async function activateLibraryScope(root) {
      const normalizedRoot = String(root || "").trim();
      if (lastActivatedLibraryRoot !== normalizedRoot) {
        libraryScopeGeneration += 1;
      }
      lastActivatedLibraryRoot = normalizedRoot;
      const libraryRootInput = document.getElementById("library-root-input");
      if (libraryRootInput) {
        libraryRootInput.value = normalizedRoot;
      }
      setReviewScope(normalizedRoot);
      saveUiState();
      const scopeRequest = {
        generation: libraryScopeGeneration,
        root: normalizedRoot,
      };
      const [overviewCurrent, diagnosticsCurrent] = await Promise.all([
        refreshOverview(scopeRequest),
        loadAnalysisDiagnostics(scopeRequest),
      ]);
      if (overviewCurrent && diagnosticsCurrent && isCurrentLibraryScope(scopeRequest)
        && grid?.loadQueue) {
        await grid.loadQueue();
      }
    }

    function resetReviewToActiveLibrary() {
      setReviewScope(currentLibraryRoot());
    }

    function populateRootFilters() {
      const roots = state.overview?.roots || [];
      const rootFilter = document.getElementById("root-filter");
      const previous = rootFilter.value;
      rootFilter.innerHTML = [`<option value="">All libraries (global)</option>`]
        .concat(roots.map((root) => `<option value="${escapeHtml(root)}">${escapeHtml(root)}</option>`))
        .join("");
      if (previous && roots.includes(previous)) {
        rootFilter.value = previous;
        return;
      }
      if (previous) {
        rootFilter.add(new Option(previous, previous, false, true));
        rootFilter.value = previous;
      }
      if (!state.reviewScopeInitialized && currentLibraryRoot()) {
        setReviewScope(currentLibraryRoot(), { clearActiveSelection: false });
      }
      if (grid?.renderReviewScope) {
        grid.renderReviewScope();
      }
    }

    function renderOptions() {
      const options = state.options;
      if (!options) return;
      if (document.body?.dataset) {
        document.body.dataset.databasePath = options.database || "";
      }
      const persisted = loadUiState();

      const modelSelect = document.getElementById("model-select");
      const previousModel = modelSelect.value;
      const scoringModes = availableLearnedModelsUtil(options);
      const modelCatalog = Array.isArray(options.learned?.model_catalog) ? options.learned.model_catalog : [];
      const modelLabels = new Map(modelCatalog.map((entry) => [entry?.canonical_id, entry?.label]));
      const catalogModelFor = (value) => {
        const normalized = String(value || "").trim().toLowerCase().replace(/\s+/g, "");
        if (!normalized) {
          return null;
        }
        return modelCatalog.find((entry) => String(entry?.canonical_id || "").trim().toLowerCase() === normalized) || null;
      };
      const persistedModel = typeof persisted.model === "string" ? persisted.model.trim() : "";
      const persistedModelEntry = catalogModelFor(persistedModel);
      const persistedModelWasRetired = Boolean(persistedModel && !persistedModelEntry);
      modelSelect.innerHTML = scoringModes.map((model) => `<option value="${escapeHtml(model)}">${escapeHtml(modelLabels.get(model) || model)}</option>`)
        .join("");

      const preferredModel = previousModel || persistedModelEntry?.canonical_id || options.default_scoring_mode || scoringModes[0] || "";
      modelSelect.value = scoringModes.includes(preferredModel)
        ? preferredModel
        : (options.default_scoring_mode && scoringModes.includes(options.default_scoring_mode)
          ? options.default_scoring_mode
          : (scoringModes[0] || ""));

      const deviceSelect = document.getElementById("device-select");
      const previousDevice = deviceSelect.value;
      deviceSelect.innerHTML = options.runtime_targets
        .map((runtime) => `<option value="${escapeHtml(runtime)}">${escapeHtml(runtimeDisplayName(runtime))}</option>`)
        .join("");
      deviceSelect.value = previousDevice || persisted.device || "auto";

      document.getElementById("extensions-input").value = persisted.extensions || options.default_extensions.join(",");
      const defaultMaxDecodeMp = String(options.default_max_decode_megapixels || 200);
      const maxDecodeInput = document.getElementById("max-decode-megapixels");
      const hasCustomMaxDecode = Boolean(persisted.maxDecodeMegapixelsCustom);
      const persistedMaxDecode = persisted.maxDecodeMegapixels;
      maxDecodeInput.value = (persistedMaxDecode && (hasCustomMaxDecode || persistedMaxDecode !== "64"))
        ? persistedMaxDecode
        : defaultMaxDecodeMp;
      maxDecodeInput.dataset.customized = hasCustomMaxDecode ? "true" : "false";
      document.getElementById("recursive-toggle").checked = persisted.recursive ?? true;
      const groupPairsToggle = document.getElementById("group-pairs-toggle");
      if (groupPairsToggle) {
        groupPairsToggle.checked = persisted.groupRawJpeg ?? true;
        state.groupRawJpeg = groupPairsToggle.checked;
        if (groupPairsToggle.dataset.eventsInstalled !== "true") {
          groupPairsToggle.dataset.eventsInstalled = "true";
          groupPairsToggle.addEventListener("change", () => {
            state.groupRawJpeg = groupPairsToggle.checked;
            state.page = 0;
            clearActiveSelection();
            uiStateStore.scheduleUiStateSave();
            if (grid?.loadQueue) {
              Promise.resolve(grid.loadQueue()).catch(handleError);
            }
          });
        }
      }
      document.getElementById("ignore-rules-input").value = persisted.ignoreRules || "";
      if (!currentLibraryRoot() && persisted.libraryRoot) {
        document.getElementById("library-root-input").value = persisted.libraryRoot;
      }
      if (persisted.maxScore !== undefined && persisted.maxScore !== "") {
        document.getElementById("max-score").value = persisted.maxScore;
      } else {
        document.getElementById("max-score").value = "";
      }
      if (persisted.minScore !== undefined && persisted.minScore !== "") {
        document.getElementById("min-score").value = persisted.minScore;
      } else {
        document.getElementById("min-score").value = "";
      }
      document.getElementById("issues-filter").value = persisted.issues || "all";

      const savedFormats = persisted.formats || ["jpeg", "png", "tiff", "heif", "raw", "other"];
      document.querySelectorAll("input[name='format-filter']").forEach((input) => {
        input.checked = savedFormats.includes(input.value);
      });
      document.getElementById("filter-min-mp").value = persisted.minMp || "";
      document.getElementById("filter-max-mp").value = persisted.maxMp || "";
      document.getElementById("filter-min-size").value = persisted.minSize || "";
      document.getElementById("filter-max-size").value = persisted.maxSize || "";
      document.getElementById("filter-metadata-status").value = persisted.metadataStatus || "all";

      modelSelect.onchange = () => {
        const val = modelSelect.value;
        const catalogEntry = modelCatalog.find((entry) => entry?.canonical_id === val);
        document.getElementById("model-detail-hint").textContent = catalogEntry?.description || "No detailed notes available for this model.";
        const preparation = options.learned?.model_preparation || {};
        const preparationStatus = document.getElementById("model-preparation-status");
        if (preparationStatus) {
          const preparedModel = String(preparation.model || "");
          const state = String(preparation.state || "not_checked");
          const error = String(preparation.error || preparation.error_report?.cause || "");
          const category = String(preparation.error_report?.category || "").replaceAll("_", " ");
          const recovery = String(preparation.recovery_action || preparation.error_report?.recovery_action || "");
          const testedRuntime = String(preparation.tested_runtime || preparation.actual_runtime || "unknown").trim().toUpperCase();
          if (state === "prepared" && preparedModel === val) {
            preparationStatus.textContent = `Prepared on ${testedRuntime}${preparation.finished_at ? ` · ${preparation.finished_at}` : ""}. Scoring validates the selected runtime at use time.`;
          } else if (["failed", "runtime_unavailable"].includes(state) && preparedModel === val) {
            preparationStatus.textContent = `Last preparation ${state.replaceAll("_", " ")}${category ? ` (${category})` : ""}${error ? `: ${error}` : ". Retry preparation for details."}${recovery ? ` ${recovery}` : ""}`;
          } else if (state === "not_checked") {
            preparationStatus.textContent = "Model readiness has not been checked for the current runtime/cache context.";
          } else {
            preparationStatus.textContent = "The selected model has not been prepared in this runtime/cache context.";
          }
        }
      };
      modelSelect.onchange();

      const runtimeModelWarning = document.getElementById("runtime-model-warning");
      if (runtimeModelWarning) {
        const fallbackReason = String(options.learned?.runtime_fallback_reason || "").trim();
        if (fallbackReason) {
          runtimeModelWarning.textContent = `Auto mode is using CPU because an accelerator was unavailable: ${fallbackReason}`;
          runtimeModelWarning.classList.remove("hidden");
        } else if (!scoringModes.length) {
          runtimeModelWarning.textContent = "No supported learned-IQA model is ready in this runtime. Install or repair the learned-IQA dependencies, then refresh Settings.";
          runtimeModelWarning.classList.remove("hidden");
        } else {
          runtimeModelWarning.textContent = "";
          runtimeModelWarning.classList.add("hidden");
        }
      }

      if (workflows?.renderComparisonModelOptions) {
        workflows.renderComparisonModelOptions(options, scoringModes, persisted);
      }
      if (persistedModelWasRetired && modelSelect.value) {
        const selectedLabel = modelLabels.get(modelSelect.value) || modelSelect.value;
        showToast(
          `Saved model "${persistedModel}" is no longer offered for new runs; using ${selectedLabel}. Existing scores remain unchanged.`,
          "warning",
        );
        saveUiState({ immediate: true });
      }
      if (workflows?.renderComparisonSummary) {
        workflows.renderComparisonSummary();
      }

      const statusMap = parseRuntimeStatusMap(options.learned.runtime_status);
      const activeRuntime = String(options.learned.default_runtime || "cpu").toLowerCase();
      const activeStatus = statusMap[activeRuntime] || "unknown";
      const activeRuntimeLabel = `${runtimeDisplayName(activeRuntime)} ${runtimeStatusToken(activeStatus)} ${activeStatus}`;
      const heifOk = options.preview_capabilities.heif_decoder && options.preview_capabilities.heif_decoder !== "none";
      const rawOk = options.preview_capabilities.raw_decoder && options.preview_capabilities.raw_decoder !== "none";
      const hw = options.learned.hardware || {};
      const cpuLabel = hw.cpu_count ? `${hw.cpu_count} cores` : "Unknown";
      const ramLabel = hw.ram_mb ? `${(hw.ram_mb / 1024).toFixed(1)} GB` : "Unknown";
      const vramLabel = hw.vram_mb ? `${(hw.vram_mb / 1024).toFixed(1)} GB` : "Not detected";

      const hwCards = [
        ["CPU Cores", cpuLabel],
        ["System RAM", ramLabel],
        ["GPU VRAM", vramLabel],
      ];
      const hwEl = document.getElementById("hardware-cards");
      if (hwEl) {
        hwEl.innerHTML = hwCards.map(([label, value]) => `
          <article class="runtime-card">
            <p class="eyebrow">${escapeHtml(label)}</p>
            <strong>${escapeHtml(value)}</strong>
          </article>
        `).join("");
      }

      const runtimeCards = [
        ["Active Runtime", activeRuntimeLabel],
        ["Available Accelerators", summarizeAccelerators(statusMap)],
        ["Auto Mode Priority", summarizeAutoPriority(options)],
        ["Photo Support", formatPhotoSupport(heifOk, rawOk)],
      ];
      document.getElementById("runtime-cards").innerHTML = runtimeCards.map(([label, value]) => `
        <article class="runtime-card">
          <p class="eyebrow">${escapeHtml(label)}</p>
          <strong>${escapeHtml(value)}</strong>
        </article>
      `).join("");

      const profileSelect = document.getElementById("resource-profile-select");
      if (profileSelect) {
        const savedProfile = localStorage.getItem("shotsieve_resource_profile") || "normal";
        profileSelect.value = savedProfile;
        updateResourceProfileDetail(hw);
      }

      const rawExts = options.default_extensions.filter(e => [".3fr",".arw",".cr2",".cr3",".dng",".nef",".orf",".raf",".raw",".rw2"].includes(e));
      const heifExts = options.default_extensions.filter(e => [".heic",".heif",".hif"].includes(e));
      const stdExts = options.default_extensions.filter(e => [".jpg",".jpeg",".png",".tif",".tiff"].includes(e));
      const systemInfo = [
        ["Standard Formats", stdExts.map(e => e.replace(".","").toUpperCase()).join(", ") || "None"],
        ["RAW Formats", rawExts.map(e => e.replace(".","").toUpperCase()).join(", ") || "None"],
        ["HEIF Formats", heifExts.map(e => e.replace(".","").toUpperCase()).join(", ") || "None"],
        ["Database", options.database],
        ["Preview Cache", options.preview_dir],
      ];
      document.getElementById("system-info").innerHTML = systemInfo.map(([label, value]) => `
        <div class="system-info-card">
          <div class="system-info-label">${escapeHtml(label)}</div>
          <div class="system-info-value" title="${escapeHtml(value)}">${escapeHtml(value)}</div>
        </div>
      `).join("");

      if (workflows?.renderLibraryRoots) {
        workflows.renderLibraryRoots();
      }
    }

    function updateResourceProfileDetail(hw) {
      const hint = document.getElementById("resource-profile-detail");
      const select = document.getElementById("resource-profile-select");
      if (!hint || !select) return;
      const cores = hw?.cpu_count || 0;
      const vramGb = hw?.vram_mb ? (hw.vram_mb / 1024).toFixed(1) : null;
      const profile = select.value || "normal";
      const descriptions = {
        aggressive: `Uses ${Math.max(4, cores - 2)} of ${cores} CPU threads${vramGb ? `, ~80% of ${vramGb} GB VRAM` : ""}`,
        normal: `Uses ${Math.max(4, Math.floor(cores / 2))} of ${cores} CPU threads${vramGb ? `, ~50% of ${vramGb} GB VRAM` : ""}`,
        low: `Uses ${Math.max(2, Math.floor(cores / 4))} of ${cores} CPU threads${vramGb ? `, ~30% of ${vramGb} GB VRAM` : ""}`,
      };
      hint.textContent = descriptions[profile] || "";
    }

    function isCurrentLibraryScope({ generation, root }) {
      return generation === libraryScopeGeneration && currentLibraryRoot() === root;
    }

    async function refreshOverview(scopeRequest = null) {
      const request = scopeRequest || {
        generation: libraryScopeGeneration,
        root: currentLibraryRoot(),
      };
      const root = request.root;
      const query = root ? `?root=${encodeURIComponent(root)}` : "";
      const overview = await fetchJson(`/api/overview${query}`);
      if (!isCurrentLibraryScope(request)) {
        return false;
      }
      state.overview = overview;
      if (grid?.renderSummary) {
        grid.renderSummary();
      }
      populateRootFilters();
      return true;
    }

    async function loadAnalysisDiagnostics(scopeRequest = null) {
      const request = scopeRequest || {
        generation: libraryScopeGeneration,
        root: currentLibraryRoot(),
      };
      const root = request.root;
      const query = new URLSearchParams({ limit: "100" });
      if (root) {
        query.set("root", root);
      }
      const payload = await fetchJson(`/api/analysis-diagnostics?${query.toString()}`);
      if (!isCurrentLibraryScope(request)) {
        return false;
      }
      const total = Number(payload.total || 0);
      const items = Array.isArray(payload.items) ? payload.items : [];
      const summary = document.getElementById("analysis-diagnostics-summary");
      const list = document.getElementById("analysis-diagnostics-list");
      if (!summary || !list) {
        return true;
      }

      if (!total) {
        summary.textContent = "All discovered photos in the current library have a quality score.";
        list.innerHTML = "";
        return true;
      }

      const scope = root ? "this library" : "all cached libraries";
      summary.textContent = `${total.toLocaleString()} photo${total === 1 ? "" : "s"} in ${scope} ${total === 1 ? "needs" : "need"} attention.`;
      list.innerHTML = items.map((item) => {
        const status = String(item.status || "pending");
        return `
          <article class="analysis-diagnostic-item" data-status="${escapeHtml(status)}">
            <span class="analysis-diagnostic-status">${escapeHtml(status)}</span>
            <strong class="analysis-diagnostic-path">${escapeHtml(String(item.path || "Unknown file"))}</strong>
            <span class="analysis-diagnostic-error">${escapeHtml(String(item.error || "No diagnostic detail is available."))}</span>
          </article>
        `;
      }).join("");
      return true;
    }

    async function loadOptions() {
      const profile = currentResourceProfile();
      state.options = await fetchJson(`/api/options?resource_profile=${encodeURIComponent(profile)}`);
      renderOptions();
    }

    async function refreshWorkspace() {
      await loadOptions();
      const scopeRequest = {
        generation: libraryScopeGeneration,
        root: currentLibraryRoot(),
      };
      const [overviewCurrent, diagnosticsCurrent] = await Promise.all([
        refreshOverview(scopeRequest),
        loadAnalysisDiagnostics(scopeRequest),
      ]);
      if (!overviewCurrent || !diagnosticsCurrent || !isCurrentLibraryScope(scopeRequest)) {
        return false;
      }

      if (grid?.renderSummary) {
        grid.renderSummary();
      }
      if (workflows?.renderComparisonSummary) {
        workflows.renderComparisonSummary();
      }
      if (grid?.loadQueue) {
        await grid.loadQueue();
      }
      return true;
    }

    return {
      openOverlay,
      closeOverlay,
      applyTheme,
      syncReviewRoot,
      setReviewScope,
      activateLibraryScope,
      resetReviewToActiveLibrary,
      populateRootFilters,
      renderOptions,
      updateResourceProfileDetail,
      refreshOverview,
      loadAnalysisDiagnostics,
      loadOptions,
      refreshWorkspace,
      setTab,
    };
  }

  window.ShotSieveController = {
    createController,
  };
})();
