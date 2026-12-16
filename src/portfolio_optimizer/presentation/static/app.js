/* Interactive Tie-Out Rule Sheet client for POST /optimize-portfolio. */
"use strict";

(() => {
  const TRADING_DAYS = 252;
  const CVAR_ALPHA = 0.95;
  const EPSILON_MULTIPLIER = 0.05;
  const MIN_DAILY_RETURN = -1.0;
  const MAX_DAILY_RETURN = 4.0;
  const MAX_CLIENT_CSV_BYTES = 10 * 1024 * 1024;
  const DEFAULT_FILENAME = "sample_returns.csv";

  const KNOWN_ETFS = Object.freeze({
    "IAUM US Equity": "Oro · Refugio",
    "FLIN US Equity": "India Equity",
    "BIL US Equity": "US T-Bills 1–3m",
    "SPY US Equity": "S&P 500 Core",
    "CEMB US Equity": "EM Corp Bonds",
    "VUG US Equity": "US Growth",
    "QQQM US Equity": "Nasdaq 100",
    "FLCH US Equity": "China Equity",
    "FTEC US Equity": "US Tech Equity",
    "KOMP US Equity": "New Economies",
    "SOXX US Equity": "Semiconductors",
    "XLY US Equity": "US Consumer Disc.",
  });

  const PRESETS = Object.freeze({
    defensive: { label: "Defensivo 25%", riskLevel: 0.25, maxWeight: 0.15 },
    balanced: { label: "Balanceado 35%", riskLevel: 0.35, maxWeight: 0.15 },
    unconstrained: { label: "Sin tope de riesgo 100%", riskLevel: 1.0, maxWeight: 0.15 },
    infeasible: { label: "Probar error 422 (5%)", riskLevel: 0.05, maxWeight: 0.15 },
  });

  const state = {
    filename: DEFAULT_FILENAME,
    isCustomFile: false,
    csvFile: null,
    sampleCsvText: null,
    parsedCsv: null,
    csvWarning: null,
    riskLevel: 0.25,
    maxWeight: 0.15,
    activeView: "allocation",
    openPopover: null, // "risk" | "maxWeight" | "preset" | null
    knownMinRisk: null,
    lastResponse: null, // { ok, status, latencyMs, payload, analytics }
    isLoading: false,
    abortController: null,
    debounceTimer: null,
    requestSeq: 0,
    curveSeries: null,
  };

  /* ========================================================================
     DOM References
     ======================================================================== */
  const el = {
    sheet: document.getElementById("sheet"),
    brandDot: document.getElementById("brandDot"),
    crumbFileBtn: document.getElementById("crumbFileBtn"),
    presetMenuBtn: document.getElementById("presetMenuBtn"),
    presetChipLabel: document.getElementById("presetChipLabel"),
    restoreSampleBtn: document.getElementById("restoreSampleBtn"),
    httpErrorPill: document.getElementById("httpErrorPill"),
    httpErrorPillText: document.getElementById("httpErrorPillText"),
    copyCurlBtn: document.getElementById("copyCurlBtn"),
    copyCurlLabel: document.getElementById("copyCurlLabel"),

    filePillBtn: document.getElementById("filePillBtn"),
    filePillLabel: document.getElementById("filePillLabel"),
    csvFileInput: document.getElementById("csvFileInput"),
    riskPillBtn: document.getElementById("riskPillBtn"),
    riskPillValue: document.getElementById("riskPillValue"),
    riskPillGlyph: document.getElementById("riskPillGlyph"),
    maxWeightPillBtn: document.getElementById("maxWeightPillBtn"),
    maxWeightPillValue: document.getElementById("maxWeightPillValue"),
    maxWeightPillGlyph: document.getElementById("maxWeightPillGlyph"),

    kpiRow: document.getElementById("kpiRow"),
    kpiReturn: document.getElementById("kpiReturn"),
    kpiVol: document.getElementById("kpiVol"),
    kpiNeff: document.getElementById("kpiNeff"),
    viewTabs: Array.from(document.querySelectorAll(".view-tab")),

    panelAllocation: document.getElementById("panelAllocation"),
    panelCurve: document.getElementById("panelCurve"),
    panelJson: document.getElementById("panelJson"),
    panelError: document.getElementById("panelError"),

    activeCount: document.getElementById("activeCount"),
    excludedCount: document.getElementById("excludedCount"),
    ledgerRows: document.getElementById("ledgerRows"),
    ledgerExcluded: document.getElementById("ledgerExcluded"),
    excludedLabel: document.getElementById("excludedLabel"),
    excludedTickers: document.getElementById("excludedTickers"),

    curveOptStat: document.getElementById("curveOptStat"),
    curveEqStat: document.getElementById("curveEqStat"),
    curveRange: document.getElementById("curveRange"),
    curveCanvasWrap: document.getElementById("curveCanvasWrap"),
    curveSvg: document.getElementById("curveSvg"),
    curveTooltip: document.getElementById("curveTooltip"),

    jsonResponseBody: document.getElementById("jsonResponseBody"),
    curlCommandBody: document.getElementById("curlCommandBody"),
    copyJsonBtn: document.getElementById("copyJsonBtn"),
    copyCurlPanelBtn: document.getElementById("copyCurlPanelBtn"),

    errorCardTitle: document.getElementById("errorCardTitle"),
    errorCardDesc: document.getElementById("errorCardDesc"),
    breachBox: document.getElementById("breachBox"),
    breachRequestedLabel: document.getElementById("breachRequestedLabel"),
    breachGapLabel: document.getElementById("breachGapLabel"),
    breachMinLabel: document.getElementById("breachMinLabel"),
    breachZoneRose: document.getElementById("breachZoneRose"),
    breachMarkerReq: document.getElementById("breachMarkerReq"),
    breachMarkerMin: document.getElementById("breachMarkerMin"),
    breachTickReq: document.getElementById("breachTickReq"),
    breachTickMin: document.getElementById("breachTickMin"),
    breachTickMax: document.getElementById("breachTickMax"),
    errorActions: document.getElementById("errorActions"),
    rawErrorMeta: document.getElementById("rawErrorMeta"),
    rawErrorJson: document.getElementById("rawErrorJson"),

    tieoutText: document.getElementById("tieoutText"),
    tieoutBadge: document.getElementById("tieoutBadge"),
    tieoutBadgeIcon: document.getElementById("tieoutBadgeIcon"),
    tieoutBadgeText: document.getElementById("tieoutBadgeText"),

    popoverBackdrop: document.getElementById("popoverBackdrop"),
    stepperPopover: document.getElementById("stepperPopover"),
    popoverTitle: document.getElementById("popoverTitle"),
    popoverSubtitle: document.getElementById("popoverSubtitle"),
    popoverStepHint: document.getElementById("popoverStepHint"),
    stepMinusBtn: document.getElementById("stepMinusBtn"),
    stepPlusBtn: document.getElementById("stepPlusBtn"),
    stepValueInput: document.getElementById("stepValueInput"),
    tactileGauge: document.getElementById("tactileGauge"),
    gaugeMinLabel: document.getElementById("gaugeMinLabel"),
    gaugeCurrentLabel: document.getElementById("gaugeCurrentLabel"),
    gaugeMaxLabel: document.getElementById("gaugeMaxLabel"),
    popoverPresets: document.getElementById("popoverPresets"),

    presetMenu: document.getElementById("presetMenu"),
    presetOptions: Array.from(document.querySelectorAll(".preset-option")),
  };

  /* ========================================================================
     Formatting & Helpers
     ======================================================================== */
  function fmtPct(decimal, digits = 2) {
    return `${(decimal * 100).toFixed(digits)}%`;
  }

  function fmtSignedPct(decimal, digits = 2) {
    const val = decimal * 100;
    return `${val >= 0 ? "+" : ""}${val.toFixed(digits)}%`;
  }

  function clamp(value, min, max) {
    return Math.min(max, Math.max(min, value));
  }

  function roundTo(value, decimals = 4) {
    const factor = 10 ** decimals;
    return Math.round(value * factor) / factor;
  }

  function formatParamDecimal(value) {
    return Number(value.toFixed(4)).toString();
  }

  function buildCurlCommand() {
    const origin = window.location.origin;
    const safeFile = state.filename.replace(/["$`\\]/g, "");
    const fileArg = state.isCustomFile ? safeFile : "data/sample_returns.csv";
    return [
      `curl -X POST "${origin}/optimize-portfolio" \\`,
      `  -F "file=@${fileArg}" \\`,
      `  -F "risk_level=${formatParamDecimal(state.riskLevel)}" \\`,
      `  -F "max_weight=${formatParamDecimal(state.maxWeight)}"`,
    ].join("\n");
  }

  async function copyText(text, buttonEl, labelEl, successLabel) {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
    }
    const prev = labelEl.textContent;
    labelEl.textContent = successLabel;
    buttonEl.classList.add("is-copied");
    window.setTimeout(() => {
      labelEl.textContent = prev;
      buttonEl.classList.remove("is-copied");
    }, 1500);
  }

  /* ========================================================================
     Client-Side CSV Parsing & Quantitative Analytics
     (Mirrors WassersteinDROCVaROptimizer formulas for transparent tie-out)
     ======================================================================== */
  function splitCsvLine(line) {
    const cells = [];
    let current = "";
    let inQuotes = false;
    for (let i = 0; i < line.length; i += 1) {
      const ch = line[i];
      if (ch === '"') {
        if (inQuotes && line[i + 1] === '"') {
          current += '"';
          i += 1;
        } else {
          inQuotes = !inQuotes;
        }
      } else if (ch === "," && !inQuotes) {
        cells.push(current.trim());
        current = "";
      } else {
        current += ch;
      }
    }
    cells.push(current.trim());
    return cells;
  }

  function parseReturnsCsv(text) {
    state.csvWarning = null;
    try {
      const cleaned = text.replace(/^\uFEFF/, "");
      const rawLines = cleaned.split(/\r?\n/).filter((l) => l.trim().length > 0);
      if (rawLines.length < 3) return null;

      const header = splitCsvLine(rawLines[0]);
      if (header.length < 2) return null;

      const tickers = header.slice(1);
      if (tickers.some((t) => !t) || new Set(tickers).size !== tickers.length) return null;

      const dates = [];
      const rows = [];

      for (let i = 1; i < rawLines.length; i += 1) {
        const cells = splitCsvLine(rawLines[i]);
        if (cells.length !== header.length) return null;
        const valueCells = cells.slice(1);
        const allEmpty = valueCells.every((c) => c === "" || c.toLowerCase() === "nan");
        if (allEmpty) continue;

        const numeric = new Array(tickers.length);
        let valid = true;
        for (let j = 0; j < tickers.length; j += 1) {
          const v = Number(valueCells[j]);
          if (valueCells[j] === "" || !Number.isFinite(v)) {
            valid = false;
            break;
          }
          if (v < MIN_DAILY_RETURN || v > MAX_DAILY_RETURN) {
            state.csvWarning = `Retorno diario fuera de [-1.0, 4.0] en ${tickers[j]} (fila ${i + 1}: ${valueCells[j]}). El servidor exige retornos decimales diarios (no porcentajes ni pérdidas < -100%).`;
            valid = false;
            break;
          }
          numeric[j] = v;
        }
        if (!valid) return null;
        dates.push(cells[0]);
        rows.push(numeric);
      }

      if (rows.length < 2) return null;

      const nObs = rows.length;
      const nAssets = tickers.length;
      const assetVols = new Array(nAssets);
      const assetAnnVols = {};

      for (let j = 0; j < nAssets; j += 1) {
        let sum = 0;
        for (let t = 0; t < nObs; t += 1) sum += rows[t][j];
        const mean = sum / nObs;
        let sq = 0;
        for (let t = 0; t < nObs; t += 1) {
          const diff = rows[t][j] - mean;
          sq += diff * diff;
        }
        const std = Math.sqrt(sq / (nObs - 1));
        assetVols[j] = std;
        assetAnnVols[tickers[j]] = std * Math.sqrt(TRADING_DAYS);
      }

      const sortedVols = [...assetVols].sort((a, b) => a - b);
      const mid = Math.floor(sortedVols.length / 2);
      const medianDailyVol =
        sortedVols.length % 2 === 0
          ? (sortedVols[mid - 1] + sortedVols[mid]) / 2
          : sortedVols[mid];

      return { dates, tickers, rows, assetVols, assetAnnVols, medianDailyVol };
    } catch {
      return null;
    }
  }

  function sampleStd(values) {
    const n = values.length;
    if (n < 2) return 0;
    let sum = 0;
    for (let i = 0; i < n; i += 1) sum += values[i];
    const mean = sum / n;
    let sq = 0;
    for (let i = 0; i < n; i += 1) {
      const diff = values[i] - mean;
      sq += diff * diff;
    }
    return Math.sqrt(sq / (n - 1));
  }

  function computeEmpiricalCvar(losses, alpha) {
    const nObs = losses.length;
    const tailMass = (1 - alpha) * nObs;
    const sortedDesc = [...losses].sort((a, b) => b - a);
    const whole = Math.floor(tailMass);
    const frac = tailMass - whole;
    let tailSum = 0;
    for (let i = 0; i < whole; i += 1) tailSum += sortedDesc[i];
    if (frac > 0 && whole < nObs) tailSum += frac * sortedDesc[whole];
    return tailSum / tailMass;
  }

  function computeMaxDrawdown(wealthSeries) {
    let peak = wealthSeries[0] || 100;
    let maxDd = 0;
    for (let i = 0; i < wealthSeries.length; i += 1) {
      if (wealthSeries[i] > peak) peak = wealthSeries[i];
      const dd = (wealthSeries[i] - peak) / peak;
      if (dd < maxDd) maxDd = dd;
    }
    return maxDd;
  }

  function computeAnalytics(parsed, weightsMap, maxWeight) {
    const entries = Object.entries(weightsMap);
    const values = entries.map(([, w]) => w);
    const sumWeights = values.reduce((acc, w) => acc + w, 0);
    const sumSq = values.reduce((acc, w) => acc + w * w, 0);
    const nEff = sumSq > 0 ? 1 / sumSq : 0;
    const maxActiveWeight = values.length ? Math.max(...values) : 0;
    const tiedAtMaxCount = values.filter((w) => w > 1e-6 && Math.abs(w - maxActiveWeight) <= 1e-4).length;
    const isHardCapped = maxActiveWeight >= maxWeight - 1e-4;
    const isSoftCapped = !isHardCapped && tiedAtMaxCount >= 2;

    if (!parsed) {
      return {
        sumWeights,
        nEff,
        maxActiveWeight,
        isHardCapped,
        isSoftCapped,
        hasTimeSeries: false,
      };
    }

    const { dates, tickers, rows, medianDailyVol } = parsed;
    const nAssets = tickers.length;
    const wVec = tickers.map((t) => Number(weightsMap[t] ?? 0));
    const eqWeight = 1 / nAssets;

    const portReturns = new Array(rows.length);
    const eqReturns = new Array(rows.length);
    const losses = new Array(rows.length);
    const optWealth = new Array(rows.length + 1);
    const eqWealth = new Array(rows.length + 1);
    optWealth[0] = 100;
    eqWealth[0] = 100;

    let portSum = 0;
    let eqSum = 0;
    for (let t = 0; t < rows.length; t += 1) {
      let rp = 0;
      let re = 0;
      const row = rows[t];
      for (let j = 0; j < nAssets; j += 1) {
        rp += row[j] * wVec[j];
        re += row[j] * eqWeight;
      }
      portReturns[t] = rp;
      eqReturns[t] = re;
      losses[t] = -rp;
      portSum += rp;
      eqSum += re;
      optWealth[t + 1] = optWealth[t] * (1 + rp);
      eqWealth[t + 1] = eqWealth[t] * (1 + re);
    }

    const annReturn = (portSum / rows.length) * TRADING_DAYS;
    const eqAnnReturn = (eqSum / rows.length) * TRADING_DAYS;
    const annVol = sampleStd(portReturns) * Math.sqrt(TRADING_DAYS);
    const eqAnnVol = sampleStd(eqReturns) * Math.sqrt(TRADING_DAYS);
    const volVsEq = eqAnnVol > 0 ? annVol / eqAnnVol - 1 : 0;

    const empCvarDaily = computeEmpiricalCvar(losses, CVAR_ALPHA);
    const epsilon = EPSILON_MULTIPLIER * medianDailyVol;
    const wcCvarDaily = empCvarDaily + (epsilon / (1 - CVAR_ALPHA)) * maxActiveWeight;
    const wcCvarAnn = wcCvarDaily * Math.sqrt(TRADING_DAYS);

    return {
      sumWeights,
      nEff,
      maxActiveWeight,
      isHardCapped,
      isSoftCapped,
      hasTimeSeries: true,
      annReturn,
      eqAnnReturn,
      annVol,
      eqAnnVol,
      volVsEq,
      wcCvarAnn,
      optMaxDd: computeMaxDrawdown(optWealth),
      eqMaxDd: computeMaxDrawdown(eqWealth),
      dates: ["Inicio", ...dates],
      optWealth,
      eqWealth,
    };
  }

  /* ========================================================================
     Live API Call: POST /optimize-portfolio
     ======================================================================== */
  function scheduleOptimize(delayMs = 0) {
    if (state.debounceTimer) {
      window.clearTimeout(state.debounceTimer);
      state.debounceTimer = null;
    }
    if (delayMs <= 0) {
      void runOptimize();
    } else {
      state.debounceTimer = window.setTimeout(() => {
        state.debounceTimer = null;
        void runOptimize();
      }, delayMs);
    }
  }

  async function runOptimize() {
    if (!state.csvFile) return;

    if (state.abortController) {
      state.abortController.abort();
    }
    const controller = new AbortController();
    state.abortController = controller;
    const seq = ++state.requestSeq;

    state.isLoading = true;
    renderLoadingState();

    const formData = new FormData();
    formData.append("file", state.csvFile, state.filename);
    formData.append("risk_level", formatParamDecimal(state.riskLevel));
    formData.append("max_weight", formatParamDecimal(state.maxWeight));

    const startedAt = performance.now();
    try {
      const response = await fetch("/optimize-portfolio", {
        method: "POST",
        body: formData,
        signal: controller.signal,
      });
      const latencyMs = Math.max(1, Math.round(performance.now() - startedAt));
      const retryAfterRaw = response.headers.get("retry-after");
      const parsedRetryAfter = retryAfterRaw !== null ? Number(retryAfterRaw) : NaN;
      const retryAfterSec =
        Number.isFinite(parsedRetryAfter) && parsedRetryAfter > 0
          ? Math.ceil(parsedRetryAfter)
          : null;

      let payload = null;
      const contentType = response.headers.get("content-type") || "";
      if (contentType.includes("application/json")) {
        payload = await response.json();
      } else {
        payload = { error: { code: "unexpected_response", details: { status: response.status } } };
      }

      if (seq !== state.requestSeq) return;

      if (response.ok && payload && payload.optimal_portfolio) {
        const analytics = computeAnalytics(
          state.parsedCsv,
          payload.optimal_portfolio,
          state.maxWeight
        );
        state.lastResponse = {
          ok: true,
          status: response.status,
          latencyMs,
          retryAfterSec: null,
          payload,
          analytics,
        };
      } else {
        const minRisk = payload?.error?.details?.min_achievable_risk;
        if (typeof minRisk === "number" && Number.isFinite(minRisk)) {
          state.knownMinRisk = minRisk;
        }
        state.lastResponse = {
          ok: false,
          status: response.status,
          latencyMs,
          retryAfterSec,
          payload,
          analytics: null,
        };
      }
      state.isLoading = false;
      renderAll();
    } catch (err) {
      if (err && err.name === "AbortError") return;
      if (seq !== state.requestSeq) return;
      state.isLoading = false;
      state.lastResponse = {
        ok: false,
        status: 0,
        latencyMs: Math.max(1, Math.round(performance.now() - startedAt)),
        retryAfterSec: null,
        payload: {
          error: {
            code: "network_error",
            details: { message: "No se pudo conectar con POST /optimize-portfolio." },
          },
        },
        analytics: null,
      };
      renderAll();
    }
  }

  /* ========================================================================
     Rendering
     ======================================================================== */
  function detectMatchingPresetKey() {
    for (const [key, preset] of Object.entries(PRESETS)) {
      if (
        Math.abs(state.riskLevel - preset.riskLevel) < 1e-4 &&
        Math.abs(state.maxWeight - preset.maxWeight) < 1e-4
      ) {
        return key;
      }
    }
    return null;
  }

  function formatErrorBadgeLabel(status, errorCode) {
    if (status === 0 || errorCode === "network_error") return "Error de red";
    if (
      status === 503 ||
      errorCode === "server_busy" ||
      errorCode === "solver_time_limit_exceeded"
    ) {
      return "HTTP 503 · Ocupado";
    }
    if (status >= 500) return "Error del servidor";
    if (status === 413 || errorCode === "file_too_large") return "HTTP 413 · Muy grande";
    if (status === 422) {
      const isInfeasible =
        errorCode === "risk_level_infeasible" || errorCode === "infeasible_max_weight";
      return isInfeasible ? "HTTP 422 · Infactible" : "HTTP 422 · Datos inválidos";
    }
    return `HTTP ${status} · Error`;
  }

  function renderLoadingState() {
    el.tieoutBadge.className = "tieout-badge is-loading";
    el.tieoutBadgeIcon.textContent = "◌";
    el.tieoutBadgeText.textContent = "Optimizando…";
    if (!state.lastResponse) {
      const skeleton = document.createElement("div");
      skeleton.className = "ledger-skeleton";
      for (let i = 0; i < 4; i += 1) {
        const line = document.createElement("div");
        line.className = "skeleton-line";
        skeleton.appendChild(line);
      }
      el.ledgerRows.replaceChildren(skeleton);
    }
  }

  function renderTopbarAndPills() {
    const isError = Boolean(state.lastResponse && !state.lastResponse.ok);
    const errorCode = isError ? state.lastResponse?.payload?.error?.code || "error" : null;

    el.brandDot.classList.toggle("is-error", isError);
    el.crumbFileBtn.textContent = state.filename;
    el.filePillLabel.textContent = state.filename;
    el.restoreSampleBtn.hidden = !state.isCustomFile;

    const matchedKey = detectMatchingPresetKey();
    if (matchedKey && matchedKey !== "infeasible") {
      el.presetChipLabel.textContent = PRESETS[matchedKey].label;
      el.presetMenuBtn.classList.remove("is-custom");
    } else if (matchedKey === "infeasible") {
      el.presetChipLabel.textContent = PRESETS.infeasible.label;
      el.presetMenuBtn.classList.add("is-custom");
    } else {
      el.presetChipLabel.textContent = `Riesgo ${fmtPct(state.riskLevel, 0)} · Tope ${fmtPct(state.maxWeight, 0)}`;
      el.presetMenuBtn.classList.add("is-custom");
    }

    el.presetMenuBtn.hidden = isError;
    el.httpErrorPill.hidden = !isError;
    if (isError) {
      const st = state.lastResponse.status;
      el.httpErrorPill.classList.toggle("is-warning", st === 503);
      el.httpErrorPillText.textContent = formatErrorBadgeLabel(st, errorCode);
      el.httpErrorPill.title = `Código técnico: ${errorCode}`;
    } else {
      el.httpErrorPill.removeAttribute("title");
    }

    for (const opt of el.presetOptions) {
      opt.classList.toggle("is-active", opt.dataset.preset === matchedKey);
    }

    // Rule pills
    el.riskPillValue.textContent = fmtPct(state.riskLevel, 1);
    el.maxWeightPillValue.textContent = fmtPct(state.maxWeight, 1);

    const riskInfeasible = isError && errorCode === "risk_level_infeasible";
    const maxWeightInfeasible = isError && errorCode === "infeasible_max_weight";

    el.riskPillBtn.classList.toggle("is-error", riskInfeasible);
    el.riskPillBtn.classList.toggle("is-cobalt", !riskInfeasible && state.openPopover !== "maxWeight");
    el.riskPillBtn.classList.toggle("is-open", state.openPopover === "risk");
    el.riskPillGlyph.textContent = riskInfeasible ? "⚠" : "↕";

    el.maxWeightPillBtn.classList.toggle("is-error", maxWeightInfeasible);
    el.maxWeightPillBtn.classList.toggle("is-open", state.openPopover === "maxWeight");
    el.maxWeightPillGlyph.textContent = maxWeightInfeasible ? "⚠" : "↕";
  }

  function renderKpisAndViewTabs() {
    const res = state.lastResponse;
    const isOk = Boolean(res && res.ok);
    el.kpiRow.hidden = !isOk;
    if (!isOk) return;

    const a = res.analytics;
    if (a.hasTimeSeries) {
      el.kpiReturn.textContent = `Retorno anual ${fmtSignedPct(a.annReturn, 2)}`;
      el.kpiReturn.title =
        "Retorno promedio anualizado sobre los datos históricos del CSV (252 días hábiles por año).";
      const volDiffText = `${a.volVsEq <= 0 ? "" : "+"}${(a.volVsEq * 100).toFixed(1)}% vs igual peso`;
      el.kpiVol.textContent = `Volatilidad ${fmtPct(a.annVol, 2)} (${volDiffText})`;
      el.kpiVol.title = `Volatilidad anualizada del portafolio (${fmtPct(a.annVol, 2)}) comparada contra igual peso 1/N (${fmtPct(a.eqAnnVol, 2)}).`;
      el.kpiVol.classList.toggle("is-neutral", a.volVsEq > 0);
    } else {
      el.kpiReturn.textContent = `Suma ${fmtPct(a.sumWeights, 2)}`;
      el.kpiReturn.title = "Suma total de pesos del portafolio.";
      el.kpiVol.textContent = `${Object.keys(res.payload.optimal_portfolio).length} instrumentos`;
      el.kpiVol.title = "Cantidad total de instrumentos incluidos en el CSV.";
      el.kpiVol.classList.add("is-neutral");
    }

    el.kpiNeff.textContent = `${a.nEff.toFixed(1)} activos efectivos`;
    el.kpiNeff.title = `Diversificación efectiva (N_eff = 1 / Σw² = ${a.nEff.toFixed(2)}): equivale a repartir en ${a.nEff.toFixed(2)} activos de igual peso.`;

    for (const tab of el.viewTabs) {
      const selected = tab.dataset.view === state.activeView;
      tab.classList.toggle("is-active", selected);
      tab.setAttribute("aria-selected", String(selected));
    }
  }

  function createCheckSvg() {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("width", "12");
    svg.setAttribute("height", "12");
    svg.setAttribute("viewBox", "0 0 12 12");
    svg.setAttribute("fill", "none");
    svg.setAttribute("aria-hidden", "true");
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", "M2.5 6.2L4.9 8.6L9.6 3.5");
    path.setAttribute("stroke", "currentColor");
    path.setAttribute("stroke-width", "1.65");
    path.setAttribute("stroke-linecap", "round");
    path.setAttribute("stroke-linejoin", "round");
    svg.appendChild(path);
    return svg;
  }

  function getTickerDescription(ticker) {
    if (KNOWN_ETFS[ticker]) return KNOWN_ETFS[ticker];
    const annVol = state.parsedCsv?.assetAnnVols?.[ticker];
    if (typeof annVol === "number" && Number.isFinite(annVol)) {
      return `Vol. ${fmtPct(annVol, 1)} anual`;
    }
    return "Instrumento del CSV";
  }

  function renderLedger() {
    const res = state.lastResponse;
    if (!res || !res.ok) return;

    const weights = res.payload.optimal_portfolio;
    const analytics = res.analytics;
    const cap = state.maxWeight;
    const maxActive = analytics.maxActiveWeight;

    const entries = Object.entries(weights);
    const active = entries
      .filter(([, w]) => w > 1e-6)
      .sort((a, b) => {
        if (Math.abs(b[1] - a[1]) > 1e-12) return b[1] - a[1];
        return a[0].localeCompare(b[0]);
      });
    const excluded = entries.filter(([, w]) => w <= 1e-6);

    el.activeCount.textContent = String(active.length);
    el.excludedCount.textContent = String(excluded.length);

    const frag = document.createDocumentFragment();
    const capTickPct = 96; // Visual breathing room so 14.54% clearly stops before 15.00% hairline

    for (const [ticker, weight] of active) {
      const row = document.createElement("div");
      row.className = "ledger-row";
      row.setAttribute("role", "listitem");

      // Asset + check
      const assetCell = document.createElement("div");
      assetCell.className = "row-asset";
      const checkBadge = document.createElement("span");
      checkBadge.className = "row-check";
      checkBadge.appendChild(createCheckSvg());
      const tickerEl = document.createElement("span");
      tickerEl.className = "row-ticker";
      tickerEl.textContent = ticker;
      assetCell.append(checkBadge, tickerEl);

      // Description
      const descCell = document.createElement("div");
      descCell.className = "row-desc";
      descCell.textContent = getTickerDescription(ticker);

      // Proportional bar with vertical cap tick
      const barCell = document.createElement("div");
      barCell.className = "row-bar-cell";
      const track = document.createElement("div");
      track.className = "bar-track";

      const ratioToCap = cap > 0 ? clamp(weight / cap, 0, 1) : 0;
      const fill = document.createElement("div");
      fill.className = "bar-fill";
      const isRowHardCap = weight >= cap - 1e-4;
      const isRowSoftCap = analytics.isSoftCapped && Math.abs(weight - maxActive) <= 1e-4;
      if (!isRowHardCap && !isRowSoftCap) {
        fill.classList.add(ratioToCap >= 0.45 ? "is-medium" : "is-soft");
      }
      fill.style.width = `${Math.max(2, ratioToCap * capTickPct).toFixed(2)}%`;

      const tick = document.createElement("div");
      tick.className = "bar-cap-tick";
      tick.style.left = `${capTickPct}%`;
      tick.title = `Tope máximo por activo: ${fmtPct(cap, 2)}`;

      track.append(fill, tick);
      barCell.appendChild(track);

      // Weight & Cap
      const weightCell = document.createElement("div");
      weightCell.className = "row-weight";
      weightCell.textContent = fmtPct(weight, 2);

      const capCell = document.createElement("div");
      capCell.className = "row-cap";
      capCell.textContent = fmtPct(cap, 2);

      // Status Pill
      const statusCell = document.createElement("div");
      statusCell.className = "row-status-cell";
      const badge = document.createElement("span");
      if (isRowHardCap) {
        badge.className = "status-badge is-hardcap";
        badge.textContent = "En tope";
        badge.title = "Alcanzó el peso máximo configurado";
      } else if (isRowSoftCap) {
        badge.className = "status-badge is-softcap";
        badge.textContent = "En tope";
        badge.title = "Limitado por el tope de concentración del modelo robusto";
      } else {
        badge.className = "status-badge is-active";
        badge.textContent = "Activo";
        badge.title = "Peso dentro del límite permitido";
      }
      statusCell.appendChild(badge);

      row.append(assetCell, descCell, barCell, weightCell, capCell, statusCell);
      frag.appendChild(row);
    }

    el.ledgerRows.replaceChildren(frag);

    if (excluded.length > 0) {
      el.ledgerExcluded.hidden = false;
      el.excludedLabel.textContent = `Excluidos (${excluded.length})`;
      el.excludedTickers.textContent = excluded.map(([t]) => t).join("  ·  ");
    } else {
      el.ledgerExcluded.hidden = true;
    }
  }

  function renderCurve() {
    const res = state.lastResponse;
    if (!res || !res.ok) return;
    const a = res.analytics;
    const svg = el.curveSvg;
    svg.replaceChildren();

    if (!a.hasTimeSeries) {
      el.curveOptStat.textContent = "Serie diaria no disponible";
      el.curveEqStat.textContent = "—";
      el.curveRange.textContent = "";
      return;
    }

    const optEnd = a.optWealth[a.optWealth.length - 1];
    const eqEnd = a.eqWealth[a.eqWealth.length - 1];
    el.curveOptStat.textContent = `$${optEnd.toFixed(1)} · Ret. ${fmtSignedPct(a.annReturn, 1)} · Vol. ${fmtPct(a.annVol, 1)} · Caída máx. ${fmtPct(a.optMaxDd, 1)}`;
    el.curveOptStat.title =
      "Valor final de $100 invertidos · Retorno anualizado · Volatilidad anualizada · Caída máxima desde el máximo previo (Max Drawdown)";
    el.curveEqStat.textContent = `$${eqEnd.toFixed(1)} · Ret. ${fmtSignedPct(a.eqAnnReturn, 1)} · Vol. ${fmtPct(a.eqAnnVol, 1)} · Caída máx. ${fmtPct(a.eqMaxDd, 1)}`;
    el.curveEqStat.title =
      "Valor final de $100 en partes iguales (1/N) · Retorno anualizado · Volatilidad anualizada · Caída máxima (Max Drawdown)";
    el.curveRange.textContent = `${a.dates[1]} → ${a.dates[a.dates.length - 1]} (${a.dates.length - 1} días)`;

    const W = 960;
    const H = 310;
    const pad = { top: 18, right: 18, bottom: 30, left: 54 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const allVals = [...a.optWealth, ...a.eqWealth];
    const rawMin = Math.min(...allVals);
    const rawMax = Math.max(...allVals);
    const span = Math.max(5, rawMax - rawMin);
    const yMin = Math.floor((rawMin - span * 0.08) / 5) * 5;
    const yMax = Math.ceil((rawMax + span * 0.08) / 5) * 5;
    const nPts = a.optWealth.length;

    const xOf = (idx) => pad.left + (idx / Math.max(1, nPts - 1)) * plotW;
    const yOf = (val) => pad.top + ((yMax - val) / Math.max(1e-6, yMax - yMin)) * plotH;

    const ns = "http://www.w3.org/2000/svg";
    const mk = (tag, attrs) => {
      const node = document.createElementNS(ns, tag);
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
      return node;
    };

    // Gradient definition
    const defs = mk("defs", {});
    const grad = mk("linearGradient", { id: "cobaltAreaGrad", x1: "0", y1: "0", x2: "0", y2: "1" });
    grad.append(
      mk("stop", { offset: "0%", "stop-color": "#005ad6", "stop-opacity": "0.14" }),
      mk("stop", { offset: "100%", "stop-color": "#005ad6", "stop-opacity": "0.0" })
    );
    defs.appendChild(grad);
    svg.appendChild(defs);

    // Horizontal gridlines & Y labels
    const ySteps = 4;
    for (let i = 0; i <= ySteps; i += 1) {
      const val = yMin + ((yMax - yMin) * i) / ySteps;
      const y = yOf(val);
      svg.appendChild(
        mk("line", {
          x1: pad.left,
          x2: W - pad.right,
          y1: y,
          y2: y,
          stroke: "rgba(15, 23, 42, 0.06)",
          "stroke-width": "1",
        })
      );
      const label = mk("text", {
        x: pad.left - 10,
        y: y + 4,
        "text-anchor": "end",
        fill: "#94a3b8",
        "font-family": "IBM Plex Mono, monospace",
        "font-size": "11",
      });
      label.textContent = `$${val.toFixed(0)}`;
      svg.appendChild(label);
    }

    // X-axis ticks
    const tickCount = 5;
    for (let i = 0; i < tickCount; i += 1) {
      const idx = Math.round(((nPts - 1) * i) / (tickCount - 1));
      const x = xOf(idx);
      const label = mk("text", {
        x,
        y: H - 8,
        "text-anchor": i === 0 ? "start" : i === tickCount - 1 ? "end" : "middle",
        fill: "#94a3b8",
        "font-family": "IBM Plex Mono, monospace",
        "font-size": "11",
      });
      label.textContent = a.dates[idx] || "";
      svg.appendChild(label);
    }

    // Build polyline paths
    const buildPath = (series) =>
      series
        .map((v, idx) => `${idx === 0 ? "M" : "L"}${xOf(idx).toFixed(1)},${yOf(v).toFixed(1)}`)
        .join(" ");

    const optPath = buildPath(a.optWealth);
    const eqPath = buildPath(a.eqWealth);
    const areaPath = `${optPath} L${xOf(nPts - 1).toFixed(1)},${(pad.top + plotH).toFixed(1)} L${xOf(0).toFixed(1)},${(pad.top + plotH).toFixed(1)} Z`;

    svg.appendChild(mk("path", { d: areaPath, fill: "url(#cobaltAreaGrad)" }));
    svg.appendChild(
      mk("path", {
        d: eqPath,
        fill: "none",
        stroke: "#94a3b8",
        "stroke-width": "1.75",
        "stroke-dasharray": "5 4",
      })
    );
    svg.appendChild(
      mk("path", {
        d: optPath,
        fill: "none",
        stroke: "#005ad6",
        "stroke-width": "2.35",
        "stroke-linecap": "round",
        "stroke-linejoin": "round",
      })
    );

    // Interactive crosshair elements
    const hoverLine = mk("line", {
      x1: pad.left,
      x2: pad.left,
      y1: pad.top,
      y2: pad.top + plotH,
      stroke: "rgba(0, 90, 214, 0.35)",
      "stroke-width": "1",
      "stroke-dasharray": "3 3",
      visibility: "hidden",
    });
    const dotOpt = mk("circle", {
      r: "4.5",
      fill: "#005ad6",
      stroke: "#ffffff",
      "stroke-width": "2",
      visibility: "hidden",
    });
    const dotEq = mk("circle", {
      r: "3.5",
      fill: "#94a3b8",
      stroke: "#ffffff",
      "stroke-width": "1.5",
      visibility: "hidden",
    });
    svg.append(hoverLine, dotEq, dotOpt);

    const overlay = mk("rect", {
      x: pad.left,
      y: pad.top,
      width: plotW,
      height: plotH,
      fill: "transparent",
      style: "cursor: crosshair;",
    });
    svg.appendChild(overlay);

    state.curveSeries = { a, xOf, yOf, pad, plotW, W, nPts, hoverLine, dotOpt, dotEq };

    overlay.addEventListener("pointermove", (evt) => {
      const rect = svg.getBoundingClientRect();
      if (!rect.width) return;
      const relX = ((evt.clientX - rect.left) / rect.width) * W;
      const frac = clamp((relX - pad.left) / plotW, 0, 1);
      const idx = Math.round(frac * (nPts - 1));
      const cx = xOf(idx);
      const cyOpt = yOf(a.optWealth[idx]);
      const cyEq = yOf(a.eqWealth[idx]);

      hoverLine.setAttribute("x1", cx.toFixed(1));
      hoverLine.setAttribute("x2", cx.toFixed(1));
      hoverLine.setAttribute("visibility", "visible");
      dotOpt.setAttribute("cx", cx.toFixed(1));
      dotOpt.setAttribute("cy", cyOpt.toFixed(1));
      dotOpt.setAttribute("visibility", "visible");
      dotEq.setAttribute("cx", cx.toFixed(1));
      dotEq.setAttribute("cy", cyEq.toFixed(1));
      dotEq.setAttribute("visibility", "visible");

      const spread = a.optWealth[idx] - a.eqWealth[idx];
      el.curveTooltip.textContent = `${a.dates[idx]}  ·  Óptimo $${a.optWealth[idx].toFixed(2)}  |  Igual peso $${a.eqWealth[idx].toFixed(2)} (${spread >= 0 ? "+" : ""}${spread.toFixed(2)})`;
      el.curveTooltip.hidden = false;
      const tipPct = clamp((cx / W) * 100, 12, 82);
      el.curveTooltip.style.left = `${tipPct}%`;
      el.curveTooltip.style.transform = tipPct > 55 ? "translateX(-80%)" : "translateX(-20%)";
    });

    overlay.addEventListener("pointerleave", () => {
      hoverLine.setAttribute("visibility", "hidden");
      dotOpt.setAttribute("visibility", "hidden");
      dotEq.setAttribute("visibility", "hidden");
      el.curveTooltip.hidden = true;
    });
  }

  function renderJsonPanel() {
    const res = state.lastResponse;
    if (!res || !res.ok) return;
    el.jsonResponseBody.textContent = JSON.stringify(res.payload, null, 2);
    el.curlCommandBody.textContent = buildCurlCommand();
  }

  function renderErrorStage() {
    const res = state.lastResponse;
    if (!res || res.ok) return;

    const err = res.payload?.error || {};
    const code = err.code || "validation_error";
    const details = err.details || {};

    el.breachBox.hidden = true;
    el.errorActions.replaceChildren();

    const addAction = (label, className, onClick, icon = false) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = className;
      if (icon) {
        const span = document.createElement("span");
        span.textContent = "↻";
        span.setAttribute("aria-hidden", "true");
        btn.appendChild(span);
      }
      const txt = document.createElement("span");
      txt.textContent = label;
      btn.appendChild(txt);
      btn.addEventListener("click", onClick);
      el.errorActions.appendChild(btn);
    };

    if (code === "risk_level_infeasible" && typeof details.min_achievable_risk === "number") {
      const req = Number(details.requested_risk_level ?? state.riskLevel);
      const minRisk = Number(details.min_achievable_risk);
      const gapPp = Math.abs((minRisk - req) * 100);
      const targetRisk = roundTo(Math.ceil((minRisk + 1e-6) * 10000) / 10000, 4);

      el.errorCardTitle.textContent = "Riesgo imposible con estos activos";
      el.errorCardDesc.textContent = `El riesgo pedido (${fmtPct(req, 2)}) es menor al mínimo posible con estos activos (${fmtPct(minRisk, 2)}).`;

      const maxScale = Math.max(0.5, Math.ceil((minRisk * 100 + 15) / 10) * 0.1);
      const reqPct = clamp((req / maxScale) * 100, 1.5, 98.5);
      const minPct = clamp((minRisk / maxScale) * 100, 2, 96);

      el.breachBox.hidden = false;
      el.breachRequestedLabel.textContent = `Pedido: ${fmtPct(req, 2)}`;
      el.breachGapLabel.textContent = `Diferencia: ${gapPp.toFixed(2)} pp`;
      el.breachMinLabel.textContent = `Mínimo posible: ${fmtPct(minRisk, 2)}`;
      el.breachZoneRose.style.width = `${minPct.toFixed(2)}%`;
      el.breachMarkerReq.style.left = `${reqPct.toFixed(2)}%`;
      el.breachMarkerMin.style.left = `${minPct.toFixed(2)}%`;
      el.breachTickReq.textContent = `${fmtPct(req, 1)} pedido`;
      el.breachTickMin.textContent = `${fmtPct(minRisk, 2)} mínimo`;
      el.breachTickMax.textContent = `${Math.round(maxScale * 100)}%`;

      addAction(
        `Ajustar al mínimo (${fmtPct(minRisk, 2)})`,
        "btn-primary-cobalt",
        () => {
          state.riskLevel = targetRisk;
          renderTopbarAndPills();
          scheduleOptimize(0);
        },
        true
      );
      addAction("Usar Defensivo (25.0%)", "btn-secondary-ghost", () => applyPreset("defensive"));
      addAction("Usar Balanceado (35.0%)", "btn-secondary-ghost", () => applyPreset("balanced"));
    } else if (code === "infeasible_max_weight") {
      const assetCount = Number(details.asset_count ?? state.parsedCsv?.tickers?.length ?? 12);
      const minWeight = Math.ceil((1 / Math.max(1, assetCount)) * 1000) / 1000 + 0.005;
      el.errorCardTitle.textContent = "Peso máximo por activo insuficiente";
      el.errorCardDesc.textContent = `Con ${assetCount} activos y un tope de ${fmtPct(state.maxWeight, 1)} por activo, el portafolio solo suma ${fmtPct(assetCount * state.maxWeight, 1)} y no puede llegar al 100%.`;
      addAction(
        `Ajustar al tope mínimo (${fmtPct(minWeight, 1)})`,
        "btn-primary-cobalt",
        () => {
          state.maxWeight = roundTo(clamp(minWeight, 0.01, 1.0), 4);
          state.knownMinRisk = null;
          renderTopbarAndPills();
          scheduleOptimize(0);
        },
        true
      );
      addAction("Usar Defensivo (25% / 15%)", "btn-secondary-ghost", () => applyPreset("defensive"));
    } else if (res.status === 413 || code === "file_too_large") {
      const maxBytes = typeof details.max_bytes === "number" ? details.max_bytes : null;
      const limitHint =
        maxBytes !== null
          ? ` El tamaño máximo permitido es ${(maxBytes / (1024 * 1024)).toFixed(1)} MB.`
          : "";
      el.errorCardTitle.textContent = "Archivo demasiado grande (HTTP 413)";
      el.errorCardDesc.textContent = `El archivo CSV supera el tamaño máximo aceptado por el servidor.${limitHint} Sube un archivo más liviano o vuelve al ejemplo.`;
      if (state.isCustomFile) {
        addAction(
          "Restaurar sample_returns.csv",
          "btn-primary-cobalt",
          () => void loadOfficialSample(),
          true
        );
      }
      addAction("Usar Defensivo (25.0%)", "btn-secondary-ghost", () => applyPreset("defensive"));
    } else if (
      res.status === 503 ||
      code === "server_busy" ||
      code === "solver_time_limit_exceeded"
    ) {
      const retryHint = res.retryAfterSec
        ? ` Intenta nuevamente en ${res.retryAfterSec} segundos.`
        : " Intenta nuevamente en unos segundos.";
      if (code === "solver_time_limit_exceeded") {
        el.errorCardTitle.textContent = "La optimización tardó demasiado (HTTP 503)";
        el.errorCardDesc.textContent = `El cálculo superó el tiempo máximo permitido y se detuvo sin generar un portafolio incompleto.${retryHint}`;
      } else {
        el.errorCardTitle.textContent = "Servidor ocupado (HTTP 503)";
        el.errorCardDesc.textContent = `El servidor está procesando demasiadas optimizaciones al mismo tiempo.${retryHint}`;
      }
      addAction(
        res.retryAfterSec ? `Reintentar (sugerido ${res.retryAfterSec} s)` : "Reintentar ahora",
        "btn-primary-cobalt",
        () => scheduleOptimize(0),
        true
      );
      if (state.isCustomFile) {
        addAction("Restaurar sample_returns.csv", "btn-secondary-ghost", () =>
          void loadOfficialSample()
        );
      }
    } else if (res.status === 0 || code === "network_error") {
      el.errorCardTitle.textContent = "Sin conexión con el servidor";
      el.errorCardDesc.textContent =
        "No se pudo conectar con el servicio de optimización. Revisa tu conexión o verifica que el servidor esté encendido.";
      addAction("Reintentar conexión", "btn-primary-cobalt", () => scheduleOptimize(0), true);
    } else if (res.status >= 500) {
      el.errorCardTitle.textContent = `Error del servidor (HTTP ${res.status})`;
      el.errorCardDesc.textContent =
        "Ocurrió un problema inesperado al calcular el portafolio. No se emitió ningún resultado.";
      addAction("Reintentar solicitud", "btn-primary-cobalt", () => scheduleOptimize(0), true);
    } else {
      const clientHint = state.csvWarning ? ` Detalle detectado: ${state.csvWarning}` : "";
      el.errorCardTitle.textContent = "Datos o parámetros inválidos (HTTP 422)";
      el.errorCardDesc.textContent = `Revisa que el CSV tenga fechas válidas en orden ascendente, retornos diarios en decimal (entre -1.0 y 4.0, sin celdas vacías) y límites mayores a cero.${clientHint}`;
      if (state.isCustomFile) {
        addAction(
          "Restaurar sample_returns.csv",
          "btn-primary-cobalt",
          () => void loadOfficialSample(),
          true
        );
      }
      addAction("Usar Defensivo (25.0%)", "btn-secondary-ghost", () => applyPreset("defensive"));
    }

    const statusLabel =
      res.status === 0
        ? "Error de red (sin respuesta HTTP)"
        : res.status === 422
          ? "HTTP 422 Unprocessable Entity"
          : res.status === 413
            ? "HTTP 413 Content Too Large"
            : res.status === 503
              ? "HTTP 503 Service Unavailable"
              : res.status >= 500
                ? `HTTP ${res.status} Internal Server Error`
                : `HTTP ${res.status}`;
    el.rawErrorMeta.textContent = `POST /optimize-portfolio → ${statusLabel}`;
    el.rawErrorJson.textContent = JSON.stringify(res.payload, null, 2);
  }

  function renderTieOutBar() {
    const res = state.lastResponse;
    if (!res) return;

    if (res.ok) {
      const a = res.analytics;
      const riskSegment = a.hasTimeSeries
        ? `Riesgo ${fmtPct(a.wcCvarAnn, 2)} ≤ ${fmtPct(state.riskLevel, 2)}`
        : `Riesgo máx. ≤ ${fmtPct(state.riskLevel, 2)}`;
      el.tieoutText.textContent = `Portafolio válido · Suma ${fmtPct(a.sumWeights, 2)} · ${riskSegment} · Peso máx. ${fmtPct(a.maxActiveWeight, 2)} ≤ ${fmtPct(state.maxWeight, 2)}`;
      el.tieoutText.title =
        "Verificado por el servidor: suma de pesos = 100%, CVaR al 95% anualizado (Wasserstein DRO, α=0.95, ε=0.05·σ̃) dentro del límite y ningún activo supera el tope.";
      el.tieoutBadge.className = "tieout-badge is-verified";
      el.tieoutBadgeIcon.textContent = "✓";
      el.tieoutBadgeText.textContent = `Listo · ${res.latencyMs} ms`;
    } else {
      const code = res.payload?.error?.code || "error";
      el.tieoutText.removeAttribute("title");
      const badgeLabel = formatErrorBadgeLabel(res.status, code);
      if (res.status === 0 || code === "network_error") {
        el.tieoutText.textContent =
          "No se pudo conectar con el servidor · Revisa tu conexión";
        el.tieoutBadge.className = "tieout-badge is-error";
        el.tieoutBadgeIcon.textContent = "⚠";
        el.tieoutBadgeText.textContent = badgeLabel;
      } else if (
        res.status === 503 ||
        code === "server_busy" ||
        code === "solver_time_limit_exceeded"
      ) {
        const retryNote = res.retryAfterSec
          ? `Intenta de nuevo en ${res.retryAfterSec} s`
          : "Intenta de nuevo en unos segundos";
        el.tieoutText.textContent = `El servidor está ocupado temporalmente · ${retryNote}`;
        el.tieoutBadge.className = "tieout-badge is-warning";
        el.tieoutBadgeIcon.textContent = "⏳";
        el.tieoutBadgeText.textContent = badgeLabel;
      } else if (res.status >= 500) {
        el.tieoutText.textContent =
          "Error interno del servidor · No se generó ningún portafolio";
        el.tieoutBadge.className = "tieout-badge is-error";
        el.tieoutBadgeIcon.textContent = "⚠";
        el.tieoutBadgeText.textContent = badgeLabel;
      } else if (res.status === 413 || code === "file_too_large") {
        el.tieoutText.textContent =
          "El archivo supera el tamaño máximo permitido · No se procesó el CSV";
        el.tieoutBadge.className = "tieout-badge is-error";
        el.tieoutBadgeIcon.textContent = "⚠";
        el.tieoutBadgeText.textContent = badgeLabel;
      } else if (res.status === 422) {
        const isInfeasible =
          code === "risk_level_infeasible" || code === "infeasible_max_weight";
        el.tieoutText.textContent = isInfeasible
          ? "No existe un portafolio que cumpla estos límites · Ajusta el riesgo o el tope por activo"
          : "Revisa el formato del archivo CSV y los parámetros ingresados";
        el.tieoutBadge.className = "tieout-badge is-error";
        el.tieoutBadgeIcon.textContent = "⚠";
        el.tieoutBadgeText.textContent = badgeLabel;
      } else {
        el.tieoutText.textContent = "Solicitud rechazada · No se generó ningún portafolio";
        el.tieoutBadge.className = "tieout-badge is-error";
        el.tieoutBadgeIcon.textContent = "⚠";
        el.tieoutBadgeText.textContent = badgeLabel;
      }
    }
  }

  function renderStageVisibility() {
    const res = state.lastResponse;
    const isError = Boolean(res && !res.ok);

    el.panelError.hidden = !isError;
    el.panelAllocation.hidden = isError || state.activeView !== "allocation";
    el.panelCurve.hidden = isError || state.activeView !== "curve";
    el.panelJson.hidden = isError || state.activeView !== "json";
  }

  function renderAll() {
    renderTopbarAndPills();
    renderKpisAndViewTabs();
    renderStageVisibility();
    if (state.lastResponse?.ok) {
      renderLedger();
      renderCurve();
      renderJsonPanel();
    } else if (state.lastResponse) {
      renderErrorStage();
    }
    renderTieOutBar();
    if (state.openPopover === "risk" || state.openPopover === "maxWeight") {
      syncStepperPopoverContent();
    }
  }

  /* ========================================================================
     Floating Tactile Stepper Popover (Desktop anchored / Mobile bottom sheet)
     ======================================================================== */
  function getPopoverConfig(mode) {
    if (mode === "risk") {
      const floor = state.knownMinRisk;
      return {
        title: "Riesgo máximo anual",
        subtitle: "Pérdida promedio en el 5% de peores días",
        stepHint: "Pasos de 1%",
        min: 0.01,
        max: 5.0,
        step: 0.01,
        gaugeMin: 0.025,
        gaugeMax: 0.5,
        gaugeMinText: "0%",
        gaugeMaxText: "50%",
        value: state.riskLevel,
        floor,
        currentText: () =>
          typeof floor === "number"
            ? `${fmtPct(state.riskLevel, 1)} (mín. ${fmtPct(floor, 1)})`
            : fmtPct(state.riskLevel, 1),
        isDanger: () => typeof floor === "number" && state.riskLevel < floor,
        presets: [
          { label: "Defensivo 25%", value: 0.25 },
          { label: "Balanceado 35%", value: 0.35 },
          { label: "Sin tope de riesgo 100%", value: 1.0 },
          { label: "Probar error 422 (5%)", value: 0.05, danger: true },
        ],
        setValue: (v) => {
          state.riskLevel = roundTo(clamp(v, 0.01, 5.0), 4);
        },
      };
    }

    const nAssets = state.parsedCsv?.tickers?.length || 12;
    const minTheoretical = 1 / nAssets;
    return {
      title: "Peso máximo por activo",
      subtitle: "Tope por instrumento",
      stepHint: "Pasos de 1%",
      min: 0.01,
      max: 1.0,
      step: 0.01,
      gaugeMin: 0.05,
      gaugeMax: 1.0,
      gaugeMinText: "5%",
      gaugeMaxText: "100%",
      value: state.maxWeight,
      floor: minTheoretical,
      currentText: () => `${fmtPct(state.maxWeight, 1)} (mín. posible: ${fmtPct(minTheoretical, 1)})`,
      isDanger: () => state.maxWeight < minTheoretical - 1e-6,
      presets: [
        { label: "10%", value: 0.1 },
        { label: "15%", value: 0.15 },
        { label: "25%", value: 0.25 },
        { label: "50%", value: 0.5 },
        { label: "100%", value: 1.0 },
      ],
      setValue: (v) => {
        state.maxWeight = roundTo(clamp(v, 0.01, 1.0), 4);
        state.knownMinRisk = null;
      },
    };
  }

  function syncStepperPopoverContent() {
    const mode = state.openPopover;
    if (mode !== "risk" && mode !== "maxWeight") return;
    const cfg = getPopoverConfig(mode);

    el.popoverTitle.textContent = cfg.title;
    el.popoverSubtitle.textContent = cfg.subtitle;
    el.popoverStepHint.textContent = cfg.stepHint;
    if (document.activeElement !== el.stepValueInput) {
      el.stepValueInput.value = fmtPct(cfg.value, 1);
    }
    el.gaugeMinLabel.textContent = cfg.gaugeMinText;
    el.gaugeMaxLabel.textContent = cfg.gaugeMaxText;
    el.gaugeCurrentLabel.textContent = cfg.currentText();
    el.gaugeCurrentLabel.classList.toggle("is-danger", cfg.isDanger());

    // Build / update 20-dot tactile gauge
    const dotCount = 20;
    const frag = document.createDocumentFragment();
    const span = cfg.gaugeMax - cfg.gaugeMin;
    const filledIndex = Math.round(
      clamp((cfg.value - cfg.gaugeMin) / Math.max(1e-6, span), -0.05, 1) * (dotCount - 1)
    );
    const danger = cfg.isDanger();

    for (let i = 0; i < dotCount; i += 1) {
      const dotVal = roundTo(cfg.gaugeMin + (span * i) / (dotCount - 1), 4);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "gauge-dot";
      btn.dataset.val = String(dotVal);
      btn.setAttribute("aria-label", `${cfg.title} ${fmtPct(dotVal, 1)}`);
      btn.title = fmtPct(dotVal, 1);

      if (cfg.value >= dotVal - 1e-4) {
        if (danger) {
          btn.classList.add("is-danger");
        } else if (i === 0) {
          btn.classList.add("is-floor");
        } else if (i === filledIndex) {
          btn.classList.add("is-active");
        } else if (i >= filledIndex - 3) {
          btn.classList.add("is-high");
        } else {
          btn.classList.add("is-mid");
        }
      }

      btn.addEventListener("pointerdown", (evt) => {
        evt.preventDefault();
        cfg.setValue(dotVal);
        renderTopbarAndPills();
        syncStepperPopoverContent();
        scheduleOptimize(110);
      });
      frag.appendChild(btn);
    }
    el.tactileGauge.replaceChildren(frag);

    // Quick preset buttons
    const pFrag = document.createDocumentFragment();
    for (const preset of cfg.presets) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "popover-preset-btn";
      if (preset.danger) btn.classList.add("is-danger");
      if (Math.abs(cfg.value - preset.value) < 1e-4) btn.classList.add("is-active");
      btn.textContent = preset.label;
      btn.addEventListener("click", () => {
        cfg.setValue(preset.value);
        closePopovers();
        renderTopbarAndPills();
        scheduleOptimize(0);
      });
      pFrag.appendChild(btn);
    }
    el.popoverPresets.replaceChildren(pFrag);
  }

  function positionAnchoredPopover(popoverEl, anchorEl) {
    if (window.innerWidth < 768) {
      popoverEl.style.left = "";
      popoverEl.style.top = "";
      return;
    }
    const rect = anchorEl.getBoundingClientRect();
    const popW = popoverEl.offsetWidth || 312;
    const popH = popoverEl.offsetHeight || 220;
    const margin = 12;

    let left = rect.left;
    if (left + popW > window.innerWidth - margin) {
      left = window.innerWidth - popW - margin;
    }
    left = Math.max(margin, left);

    let top = rect.bottom + 8;
    if (top + popH > window.innerHeight - margin) {
      top = Math.max(margin, rect.top - popH - 8);
    }

    popoverEl.style.left = `${Math.round(left)}px`;
    popoverEl.style.top = `${Math.round(top)}px`;
  }

  function openPopover(mode, anchorEl) {
    if (state.openPopover === mode) {
      closePopovers();
      return;
    }
    closePopovers();
    state.openPopover = mode;
    el.popoverBackdrop.hidden = false;

    if (mode === "preset") {
      el.presetMenu.hidden = false;
      el.presetMenuBtn.setAttribute("aria-expanded", "true");
      positionAnchoredPopover(el.presetMenu, anchorEl);
    } else {
      el.stepperPopover.hidden = false;
      syncStepperPopoverContent();
      if (mode === "risk") el.riskPillBtn.setAttribute("aria-expanded", "true");
      if (mode === "maxWeight") el.maxWeightPillBtn.setAttribute("aria-expanded", "true");
      positionAnchoredPopover(el.stepperPopover, anchorEl);
    }
    renderTopbarAndPills();
  }

  function closePopovers() {
    state.openPopover = null;
    el.popoverBackdrop.hidden = true;
    el.stepperPopover.hidden = true;
    el.presetMenu.hidden = true;
    el.riskPillBtn.setAttribute("aria-expanded", "false");
    el.maxWeightPillBtn.setAttribute("aria-expanded", "false");
    el.presetMenuBtn.setAttribute("aria-expanded", "false");
    renderTopbarAndPills();
  }

  function applyPreset(key) {
    const preset = PRESETS[key];
    if (!preset) return;
    if (Math.abs(state.maxWeight - preset.maxWeight) > 1e-9) {
      state.knownMinRisk = null;
    }
    state.riskLevel = preset.riskLevel;
    state.maxWeight = preset.maxWeight;
    closePopovers();
    renderTopbarAndPills();
    scheduleOptimize(0);
  }

  /* ========================================================================
     File Loading (Official Sample + Custom CSV Upload / Drag & Drop)
     ======================================================================== */
  async function loadOfficialSample() {
    if (!state.sampleCsvText) {
      const resp = await fetch("/sample_returns.csv");
      if (!resp.ok) throw new Error("Failed to fetch /sample_returns.csv");
      state.sampleCsvText = await resp.text();
    }
    state.filename = DEFAULT_FILENAME;
    state.isCustomFile = false;
    state.csvFile = new File([state.sampleCsvText], DEFAULT_FILENAME, { type: "text/csv" });
    state.parsedCsv = parseReturnsCsv(state.sampleCsvText);
    state.csvWarning = null;
    state.knownMinRisk = null;
    renderTopbarAndPills();
    await runOptimize();
  }

  async function handleUserFile(file) {
    if (!file) return;
    closePopovers();
    state.filename = file.name || "returns.csv";
    state.isCustomFile = true;
    state.csvFile = file;
    if (file.size > MAX_CLIENT_CSV_BYTES) {
      state.parsedCsv = null;
      state.csvWarning = null;
    } else {
      const text = await file.text();
      state.parsedCsv = parseReturnsCsv(text);
    }
    state.knownMinRisk = null;
    renderTopbarAndPills();
    await runOptimize();
  }

  /* ========================================================================
     Event Listeners
     ======================================================================== */
  function bindEvents() {
    // File upload triggers
    el.filePillBtn.addEventListener("click", () => el.csvFileInput.click());
    el.crumbFileBtn.addEventListener("click", () => el.csvFileInput.click());
    el.csvFileInput.addEventListener("change", () => {
      const file = el.csvFileInput.files?.[0];
      if (file) void handleUserFile(file);
      el.csvFileInput.value = "";
    });
    el.restoreSampleBtn.addEventListener("click", () => void loadOfficialSample());

    // Drag & Drop CSV anywhere on sheet
    let dragDepth = 0;
    el.sheet.addEventListener("dragenter", (evt) => {
      evt.preventDefault();
      dragDepth += 1;
      el.sheet.classList.add("is-dragover");
    });
    el.sheet.addEventListener("dragover", (evt) => {
      evt.preventDefault();
    });
    el.sheet.addEventListener("dragleave", (evt) => {
      evt.preventDefault();
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) el.sheet.classList.remove("is-dragover");
    });
    el.sheet.addEventListener("drop", (evt) => {
      evt.preventDefault();
      dragDepth = 0;
      el.sheet.classList.remove("is-dragover");
      const file = evt.dataTransfer?.files?.[0];
      if (file) void handleUserFile(file);
    });

    // Popover triggers
    el.riskPillBtn.addEventListener("click", () => openPopover("risk", el.riskPillBtn));
    el.maxWeightPillBtn.addEventListener("click", () =>
      openPopover("maxWeight", el.maxWeightPillBtn)
    );
    el.presetMenuBtn.addEventListener("click", () => openPopover("preset", el.presetMenuBtn));
    el.popoverBackdrop.addEventListener("click", closePopovers);

    // Preset menu items
    for (const opt of el.presetOptions) {
      opt.addEventListener("click", () => {
        if (opt.dataset.preset) applyPreset(opt.dataset.preset);
      });
    }

    // Stepper − / + buttons
    el.stepMinusBtn.addEventListener("click", () => {
      if (state.openPopover !== "risk" && state.openPopover !== "maxWeight") return;
      const cfg = getPopoverConfig(state.openPopover);
      cfg.setValue(cfg.value - cfg.step);
      renderTopbarAndPills();
      syncStepperPopoverContent();
      scheduleOptimize(110);
    });
    el.stepPlusBtn.addEventListener("click", () => {
      if (state.openPopover !== "risk" && state.openPopover !== "maxWeight") return;
      const cfg = getPopoverConfig(state.openPopover);
      cfg.setValue(cfg.value + cfg.step);
      renderTopbarAndPills();
      syncStepperPopoverContent();
      scheduleOptimize(110);
    });

    // Editable numeric input inside popover
    const commitInput = () => {
      if (state.openPopover !== "risk" && state.openPopover !== "maxWeight") return;
      const cfg = getPopoverConfig(state.openPopover);
      const raw = el.stepValueInput.value.replace("%", "").replace(",", ".").trim();
      const parsed = Number(raw);
      if (Number.isFinite(parsed) && parsed > 0) {
        cfg.setValue(parsed / 100);
        renderTopbarAndPills();
        syncStepperPopoverContent();
        scheduleOptimize(0);
      } else {
        el.stepValueInput.value = fmtPct(cfg.value, 1);
      }
    };
    el.stepValueInput.addEventListener("keydown", (evt) => {
      if (evt.key === "Enter") {
        evt.preventDefault();
        commitInput();
      }
    });
    el.stepValueInput.addEventListener("blur", commitInput);

    // Pointer drag across tactile 20-dot gauge
    let isDraggingGauge = false;
    el.tactileGauge.addEventListener("pointerdown", () => {
      isDraggingGauge = true;
    });
    window.addEventListener("pointerup", () => {
      isDraggingGauge = false;
    });
    el.tactileGauge.addEventListener("pointermove", (evt) => {
      if (!isDraggingGauge) return;
      if (state.openPopover !== "risk" && state.openPopover !== "maxWeight") return;
      const target = document.elementFromPoint(evt.clientX, evt.clientY);
      if (!target || !target.classList.contains("gauge-dot")) return;
      const val = Number(target.dataset.val);
      if (!Number.isFinite(val)) return;
      const cfg = getPopoverConfig(state.openPopover);
      if (Math.abs(cfg.value - val) < 1e-4) return;
      cfg.setValue(val);
      renderTopbarAndPills();
      syncStepperPopoverContent();
      scheduleOptimize(120);
    });

    // View tabs
    for (const tab of el.viewTabs) {
      tab.addEventListener("click", () => {
        state.activeView = tab.dataset.view || "allocation";
        renderKpisAndViewTabs();
        renderStageVisibility();
      });
    }

    // Copy cURL / Copy JSON
    el.copyCurlBtn.addEventListener("click", () => {
      void copyText(buildCurlCommand(), el.copyCurlBtn, el.copyCurlLabel, "¡Copiado!");
    });
    el.copyCurlPanelBtn.addEventListener("click", () => {
      void copyText(buildCurlCommand(), el.copyCurlPanelBtn, el.copyCurlPanelBtn, "¡Copiado!");
    });
    el.copyJsonBtn.addEventListener("click", () => {
      const txt = state.lastResponse?.ok ? JSON.stringify(state.lastResponse.payload, null, 2) : "{}";
      void copyText(txt, el.copyJsonBtn, el.copyJsonBtn, "¡Copiado!");
    });

    // Escape & Resize
    window.addEventListener("keydown", (evt) => {
      if (evt.key === "Escape" && state.openPopover) {
        closePopovers();
      }
    });
    window.addEventListener("resize", () => {
      if (!state.openPopover) return;
      if (state.openPopover === "risk") {
        positionAnchoredPopover(el.stepperPopover, el.riskPillBtn);
      } else if (state.openPopover === "maxWeight") {
        positionAnchoredPopover(el.stepperPopover, el.maxWeightPillBtn);
      } else if (state.openPopover === "preset") {
        positionAnchoredPopover(el.presetMenu, el.presetMenuBtn);
      }
    });
  }

  /* ========================================================================
     Boot
     ======================================================================== */
  bindEvents();
  void loadOfficialSample();
})();
