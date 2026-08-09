(() => {
  "use strict";

  const data = window.REPORT_DATA;
  if (!data || !Array.isArray(data.patients)) {
    document.body.innerHTML =
      '<div class="noscript">报告数据未能载入。请确认 data/report-data.js 与 index.html 保持在同一文件夹结构中。</div>';
    return;
  }

  const $ = (selector) => document.querySelector(selector);
  const patientsById = new Map(
    data.patients.map((patient) => [patient.id, patient])
  );

  const elements = {
    heroMeta: $("#heroMeta"),
    footerMeta: $("#footerMeta"),
    kpiGrid: $("#kpiGrid"),
    mainFinding: $("#mainFinding"),
    modelGrid: $("#modelGrid"),
    comparisonStrip: $("#comparisonStrip"),
    diagnosticGrid: $("#diagnosticGrid"),
    search: $("#searchInput"),
    split: $("#splitFilter"),
    label: $("#labelFilter"),
    model: $("#modelFilter"),
    outcome: $("#outcomeFilter"),
    agreement: $("#agreementFilter"),
    sort: $("#sortSelect"),
    reset: $("#resetFilters"),
    export: $("#exportCsv"),
    rows: $("#patientRows"),
    resultCount: $("#resultCount"),
    empty: $("#emptyState"),
    pageSize: $("#pageSize"),
    prev: $("#prevPage"),
    next: $("#nextPage"),
    pageStatus: $("#pageStatus"),
    drawer: $("#patientDrawer"),
    drawerBackdrop: $("#drawerBackdrop"),
    drawerBody: $("#drawerBody"),
    drawerTitle: $("#drawerTitle"),
    closeDrawer: $("#closeDrawer"),
  };

  const state = {
    query: "",
    split: "predefined_test",
    label: "all",
    model: "baseline",
    outcome: "all",
    agreement: "all",
    sort: "id-asc",
    page: 1,
    pageSize: 25,
    filtered: data.patients.slice(),
    lastFocused: null,
  };

  const formatInteger = (value) =>
    new Intl.NumberFormat("zh-CN").format(value);
  const formatNumber = (value, digits = 3) =>
    Number(value).toFixed(digits);
  const formatPercent = (value, digits = 1) =>
    `${(Number(value) * 100).toFixed(digits)}%`;

  const escapeHtml = (value) =>
    String(value)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#039;");

  const outcomeLabel = {
    TP: "TP · 真阳性",
    FP: "FP · 假阳性",
    TN: "TN · 真阴性",
    FN: "FN · 假阴性",
    unthresholded: "OOF · 未阈值化",
  };

  const probabilityRoleLabel = {
    uncalibrated_sigmoid: "OOF sigmoid 概率",
    platt_calibrated: "Platt 校准概率",
  };

  function outcomePill(outcome) {
    return `<span class="outcome outcome--${escapeHtml(outcome)}">${escapeHtml(outcomeLabel[outcome])}</span>`;
  }

  function modelResult(model) {
    return `
      <div class="model-result">
        <strong>${formatPercent(model.probability, 1)}</strong>
        ${outcomePill(model.outcome)}
      </div>
    `;
  }

  function renderOverview() {
    const test = data.splits.predefined_test;
    const modeling = data.splits.modeling_oof;
    const calibration = data.splits.calibration_holdout;
    const testPrevalence = test.positives / test.patients;
    const generated = new Date(data.meta.generatedAt);
    elements.heroMeta.textContent =
      `${formatInteger(data.dataset.patients)} 名患者 · ` +
      `${formatInteger(data.dataset.slides)} 张切片 · ` +
      `${formatInteger(data.dataset.tiles)} 个图块 · ` +
      `生成于 ${generated.toLocaleString("zh-CN")}`;
    elements.footerMeta.textContent =
      `seed ${data.meta.seed} · bootstrap ` +
      `${formatInteger(data.meta.bootstrapRepetitions)} 次`;

    const cards = [
      [
        "患者总数",
        formatInteger(data.dataset.patients),
        `${formatInteger(data.dataset.slides)} 张切片`,
      ],
      [
        "图块总数",
        formatInteger(data.dataset.tiles),
        `每患者 ${data.dataset.tiles_per_patient.min}–${data.dataset.tiles_per_patient.max} 个`,
      ],
      [
        "锁定 TEST",
        formatInteger(test.patients),
        `${test.positives} 例 MSI-H · 患病率 ${formatPercent(testPrevalence)}`,
      ],
      [
        "开发数据流",
        `${modeling.patients} / ${calibration.patients}`,
        "建模 OOF / 独立校准",
      ],
    ];
    elements.kpiGrid.innerHTML = cards
      .map(
        ([label, value, detail]) => `
          <article class="kpi-card">
            <span class="kpi-card__label">${escapeHtml(label)}</span>
            <strong class="kpi-card__value">${escapeHtml(value)}</strong>
            <span class="kpi-card__detail">${escapeHtml(detail)}</span>
          </article>
        `
      )
      .join("");

    const auc = data.comparison.auroc;
    const auprc = data.comparison.auprc;
    elements.mainFinding.textContent =
      `在相同 142 名 TEST 患者上，MIL 相对基线的 AUROC 差为 ` +
      `${formatNumber(auc.value)}（95% CI ${formatNumber(auc.lower)} 至 ` +
      `${formatNumber(auc.upper)}），AUPRC 差为 ${formatNumber(auprc.value)}` +
      `（${formatNumber(auprc.lower)} 至 ${formatNumber(auprc.upper)}）。` +
      "两个区间均跨越 0；MIL 的灵敏度更高，但特异度明显更低。";
  }

  function metricCell(label, value) {
    return (
      `<div><span>${escapeHtml(label)}</span>` +
      `<strong>${escapeHtml(value)}</strong></div>`
    );
  }

  function renderModels() {
    const cards = [
      [data.models.baseline, "baseline", "基线"],
      [data.models.mil, "primary", "主模型"],
    ];
    elements.modelGrid.innerHTML = cards
      .map(([model, roleClass, roleLabel]) => {
        const metrics = model.predefined_test_metrics;
        const ci = model.predefined_test_95ci;
        return `
          <article class="model-card">
            <div class="model-card__top">
              <div>
                <span class="model-card__role ${roleClass === "primary" ? "model-card__role--primary" : ""}">${roleLabel}</span>
                <h3>${escapeHtml(model.name)}</h3>
              </div>
              <div class="model-card__auc">
                <strong>${formatNumber(metrics.auroc)}</strong>
                <span>AUROC</span>
              </div>
            </div>
            <div class="metric-list">
              ${metricCell("AUPRC", formatNumber(metrics.auprc))}
              ${metricCell("灵敏度", formatPercent(metrics.sensitivity))}
              ${metricCell("特异度", formatPercent(metrics.specificity))}
              ${metricCell("PPV", formatPercent(metrics.ppv))}
              ${metricCell("NPV", formatPercent(metrics.npv))}
              ${metricCell("Brier", formatNumber(metrics.brier))}
            </div>
            <div class="model-card__bottom">
              <span>AUROC 95% CI ${formatNumber(ci.auroc.lower)}–${formatNumber(ci.auroc.upper)}</span>
              <span>TP/FP/TN/FN ${metrics.tp}/${metrics.fp}/${metrics.tn}/${metrics.fn}</span>
              <span>阈值 ${formatNumber(model.threshold_from_calibration_holdout, 4)}</span>
            </div>
          </article>
        `;
      })
      .join("");

    const auc = data.comparison.auroc;
    const auprc = data.comparison.auprc;
    elements.comparisonStrip.innerHTML = `
      <div>
        <span>MIL − 基线 · AUROC</span>
        <strong>${formatNumber(auc.value)}</strong>
        <span>95% CI ${formatNumber(auc.lower)}–${formatNumber(auc.upper)}</span>
      </div>
      <div>
        <span>MIL − 基线 · AUPRC</span>
        <strong>+${formatNumber(auprc.value)}</strong>
        <span>95% CI ${formatNumber(auprc.lower)}–${formatNumber(auprc.upper)}</span>
      </div>
      <div class="comparison-strip__note">
        配对 bootstrap 区间均跨越 0，不能据此宣称主模型优于基线。
      </div>
    `;

    elements.diagnosticGrid.innerHTML = [
      data.models.baseline,
      data.models.mil,
    ]
      .map(
        (model) => `
          <figure>
            <a href="${escapeHtml(model.chart)}" target="_blank" rel="noopener">
              <img src="${escapeHtml(model.chart)}" alt="${escapeHtml(model.name)} 的 ROC、PR 和校准诊断图">
            </a>
            <figcaption>${escapeHtml(model.name)} · 点击图片单独查看</figcaption>
          </figure>
        `
      )
      .join("");
  }

  function applyFilters() {
    const query = state.query.trim().toLowerCase();
    const filtered = data.patients.filter((patient) => {
      if (
        query &&
        !patient.id.toLowerCase().includes(query) &&
        !patient.slideIds.some((slide) =>
          slide.toLowerCase().includes(query)
        )
      ) {
        return false;
      }
      if (state.split !== "all" && patient.split !== state.split) {
        return false;
      }
      if (
        state.label !== "all" &&
        patient.label !== Number(state.label)
      ) {
        return false;
      }
      if (
        state.outcome !== "all" &&
        patient[state.model].outcome !== state.outcome
      ) {
        return false;
      }
      if (
        state.agreement !== "all" &&
        patient.agreement !== state.agreement
      ) {
        return false;
      }
      return true;
    });

    const sorters = {
      "id-asc": (a, b) => a.id.localeCompare(b.id),
      "tiles-desc": (a, b) =>
        b.tileCount - a.tileCount || a.id.localeCompare(b.id),
      "baseline-desc": (a, b) =>
        b.baseline.probability - a.baseline.probability ||
        a.id.localeCompare(b.id),
      "mil-desc": (a, b) =>
        b.mil.probability - a.mil.probability ||
        a.id.localeCompare(b.id),
      "difference-desc": (a, b) =>
        b.probabilityDifference - a.probabilityDifference ||
        a.id.localeCompare(b.id),
    };
    filtered.sort(sorters[state.sort]);
    state.filtered = filtered;
    const maxPage = Math.max(
      1,
      Math.ceil(filtered.length / state.pageSize)
    );
    state.page = Math.min(state.page, maxPage);
    renderTable();
  }

  function agreementText(patient) {
    if (patient.agreement === "agree") return ["预测一致", "agree"];
    if (patient.agreement === "disagree") return ["预测分歧", "disagree"];
    return ["未阈值化", "unthresholded"];
  }

  function renderTable() {
    const total = state.filtered.length;
    const start = (state.page - 1) * state.pageSize;
    const pageRows = state.filtered.slice(start, start + state.pageSize);
    elements.rows.innerHTML = pageRows
      .map((patient) => {
        const [agreementLabel, agreementClass] = agreementText(patient);
        return `
          <tr>
            <td>
              <div class="patient-cell">
                <img class="patient-thumb" src="${escapeHtml(patient.gallery[0].thumb)}" alt="${escapeHtml(patient.id)} 的代表病理图块" loading="lazy" decoding="async" width="52" height="52">
                <div>
                  <strong>${escapeHtml(patient.id)}</strong>
                  <span>${escapeHtml(patient.slideIds[0])}${patient.slideCount > 1 ? ` 等 ${patient.slideCount} 张` : ""}</span>
                </div>
              </div>
            </td>
            <td><span class="badge badge--split">${escapeHtml(patient.splitLabel)}</span></td>
            <td><span class="badge ${patient.label ? "badge--positive" : "badge--negative"}">${escapeHtml(patient.labelText)}</span></td>
            <td class="count-cell"><strong>${formatInteger(patient.tileCount)}</strong><span>${patient.slideCount} 张切片</span></td>
            <td>${modelResult(patient.baseline)}</td>
            <td>${modelResult(patient.mil)}</td>
            <td>
              <span class="agreement agreement--${agreementClass}">${agreementLabel}</span>
              <span class="model-result"><span>ΔP ${formatPercent(patient.probabilityDifference, 1)}</span></span>
            </td>
            <td><button class="preview-button" type="button" data-patient="${escapeHtml(patient.id)}" aria-label="预览 ${escapeHtml(patient.id)}">›</button></td>
          </tr>
        `;
      })
      .join("");

    elements.empty.hidden = total !== 0;
    elements.resultCount.innerHTML =
      `筛选后 <strong>${formatInteger(total)}</strong> / ` +
      `${formatInteger(data.patients.length)} 名患者` +
      (total
        ? ` · 当前显示 ${formatInteger(start + 1)}–` +
          `${formatInteger(Math.min(start + state.pageSize, total))}`
        : "");
    const totalPages = Math.max(
      1,
      Math.ceil(total / state.pageSize)
    );
    elements.pageStatus.textContent = `第 ${state.page} / ${totalPages} 页`;
    elements.prev.disabled = state.page <= 1;
    elements.next.disabled = state.page >= totalPages;
  }

  function predictionCard(title, model) {
    const thresholdText =
      model.threshold === null
        ? "未应用"
        : formatPercent(model.threshold, 2);
    const predictionText =
      model.prediction === null
        ? "仅 OOF 概率"
        : model.prediction === 1
          ? "预测 MSI-H"
          : "预测 non-MSI-H";
    const marker =
      model.threshold === null
        ? ""
        : `<b style="left:${Math.min(100, model.threshold * 100)}%" aria-hidden="true"></b>`;
    return `
      <article class="prediction-card">
        <h5>${escapeHtml(title)}</h5>
        <div class="prediction-card__value">
          <strong>${formatPercent(model.probability, 2)}</strong>
          ${outcomePill(model.outcome)}
        </div>
        <div class="probability-track" aria-label="MSI-H 概率 ${formatPercent(model.probability, 2)}">
          <i style="width:${Math.min(100, model.probability * 100)}%"></i>
          ${marker}
        </div>
        <dl>
          <dt>概率类型</dt><dd>${escapeHtml(probabilityRoleLabel[model.probabilityRole])}</dd>
          <dt>工作阈值</dt><dd>${thresholdText}</dd>
          <dt>分类结果</dt><dd>${predictionText}</dd>
          <dt>原始 logit</dt><dd>${formatNumber(model.logit, 4)}</dd>
          <dt>外折</dt><dd>${model.outerFold === null ? "—" : model.outerFold + 1}</dd>
        </dl>
      </article>
    `;
  }

  function openDrawer(patientId, trigger) {
    const patient = patientsById.get(patientId);
    if (!patient) return;
    state.lastFocused = trigger || document.activeElement;
    elements.drawerTitle.textContent = patient.id;
    const gallery = patient.gallery
      .map((item) => {
        const detail =
          item.rank === null
            ? `坐标 (${formatInteger(item.x)}, ${formatInteger(item.y)})`
            : `注意力 #${item.rank} · ${formatNumber(item.attention, 4)}`;
        return `
          <figure>
            <a href="${escapeHtml(item.thumb)}" target="_blank" rel="noopener" title="单独打开预览图">
              <img src="${escapeHtml(item.thumb)}" alt="${escapeHtml(patient.id)} ${escapeHtml(detail)}" loading="lazy" decoding="async" width="256" height="256">
            </a>
            <figcaption>${escapeHtml(detail)}<br>${escapeHtml(item.slideId)}</figcaption>
          </figure>
        `;
      })
      .join("");

    const [agreementLabel, agreementClass] = agreementText(patient);
    elements.drawerBody.innerHTML = `
      <div class="patient-hero">
        <div>
          <h3>${escapeHtml(patient.id)}</h3>
          <p>${escapeHtml(patient.previewMode)}</p>
        </div>
        <div class="patient-hero__badges">
          <span class="badge badge--split">${escapeHtml(patient.splitLabel)}</span>
          <span class="badge ${patient.label ? "badge--positive" : "badge--negative"}">${escapeHtml(patient.labelText)}</span>
          <span class="agreement agreement--${agreementClass}">${agreementLabel}</span>
        </div>
      </div>
      <div class="detail-grid">
        <div class="detail-stat"><span>患者图块</span><strong>${formatInteger(patient.tileCount)}</strong></div>
        <div class="detail-stat"><span>切片数量</span><strong>${patient.slideCount}</strong></div>
        <div class="detail-stat"><span>模型概率差</span><strong>${formatPercent(patient.probabilityDifference, 1)}</strong></div>
      </div>
      <section class="drawer-section">
        <div class="drawer-section__head">
          <h4>双模型预测</h4>
          <span>红色标记为校准阈值</span>
        </div>
        <div class="prediction-grid">
          ${predictionCard("均值池化基线", patient.baseline)}
          ${predictionCard("门控注意力 MIL", patient.mil)}
        </div>
      </section>
      <section class="drawer-section">
        <div class="drawer-section__head">
          <h4>病理图块预览</h4>
          <span>${escapeHtml(patient.previewMode)} · 点击图片单独查看</span>
        </div>
        <div class="gallery">${gallery}</div>
      </section>
      <section class="drawer-section">
        <div class="drawer-section__head"><h4>关联切片</h4></div>
        <div class="slide-list">${patient.slideIds.map(escapeHtml).join("<br>")}</div>
      </section>
    `;
    elements.drawer.hidden = false;
    elements.drawerBackdrop.hidden = false;
    document.body.classList.add("drawer-open");
    elements.closeDrawer.focus();
  }

  function closeDrawer() {
    if (elements.drawer.hidden) return;
    elements.drawer.hidden = true;
    elements.drawerBackdrop.hidden = true;
    document.body.classList.remove("drawer-open");
    if (
      state.lastFocused &&
      typeof state.lastFocused.focus === "function"
    ) {
      state.lastFocused.focus();
    }
  }

  function exportFilteredCsv() {
    const headers = [
      "patient_id",
      "split",
      "label",
      "tile_count",
      "slide_count",
      "baseline_probability",
      "baseline_threshold",
      "baseline_prediction",
      "baseline_outcome",
      "mil_probability",
      "mil_threshold",
      "mil_prediction",
      "mil_outcome",
      "agreement",
    ];
    const quote = (value) =>
      `"${String(value ?? "").replaceAll('"', '""')}"`;
    const lines = [headers.join(",")];
    state.filtered.forEach((patient) => {
      lines.push(
        [
          patient.id,
          patient.split,
          patient.label,
          patient.tileCount,
          patient.slideCount,
          patient.baseline.probability,
          patient.baseline.threshold,
          patient.baseline.prediction,
          patient.baseline.outcome,
          patient.mil.probability,
          patient.mil.threshold,
          patient.mil.prediction,
          patient.mil.outcome,
          patient.agreement,
        ]
          .map(quote)
          .join(",")
      );
    });
    const blob = new Blob(["\uFEFF", lines.join("\r\n")], {
      type: "text/csv;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "tcga_crc_msi_filtered_patients.csv";
    link.click();
    URL.revokeObjectURL(url);
  }

  function resetFilters() {
    state.query = "";
    state.split = "predefined_test";
    state.label = "all";
    state.model = "baseline";
    state.outcome = "all";
    state.agreement = "all";
    state.sort = "id-asc";
    state.page = 1;
    elements.search.value = "";
    elements.split.value = "predefined_test";
    elements.label.value = "all";
    elements.model.value = "baseline";
    elements.outcome.value = "all";
    elements.agreement.value = "all";
    elements.sort.value = "id-asc";
    applyFilters();
  }

  function bindControls() {
    const bindings = [
      [
        elements.search,
        "input",
        () => {
          state.query = elements.search.value;
          state.page = 1;
          applyFilters();
        },
      ],
      [
        elements.split,
        "change",
        () => {
          state.split = elements.split.value;
          state.page = 1;
          applyFilters();
        },
      ],
      [
        elements.label,
        "change",
        () => {
          state.label = elements.label.value;
          state.page = 1;
          applyFilters();
        },
      ],
      [
        elements.model,
        "change",
        () => {
          state.model = elements.model.value;
          state.page = 1;
          applyFilters();
        },
      ],
      [
        elements.outcome,
        "change",
        () => {
          state.outcome = elements.outcome.value;
          state.page = 1;
          applyFilters();
        },
      ],
      [
        elements.agreement,
        "change",
        () => {
          state.agreement = elements.agreement.value;
          state.page = 1;
          applyFilters();
        },
      ],
      [
        elements.sort,
        "change",
        () => {
          state.sort = elements.sort.value;
          state.page = 1;
          applyFilters();
        },
      ],
      [
        elements.pageSize,
        "change",
        () => {
          state.pageSize = Number(elements.pageSize.value);
          state.page = 1;
          applyFilters();
        },
      ],
      [elements.reset, "click", resetFilters],
      [elements.export, "click", exportFilteredCsv],
      [
        elements.prev,
        "click",
        () => {
          state.page = Math.max(1, state.page - 1);
          renderTable();
        },
      ],
      [
        elements.next,
        "click",
        () => {
          state.page += 1;
          renderTable();
        },
      ],
      [elements.closeDrawer, "click", closeDrawer],
      [elements.drawerBackdrop, "click", closeDrawer],
    ];
    bindings.forEach(([element, event, handler]) =>
      element.addEventListener(event, handler)
    );

    elements.rows.addEventListener("click", (event) => {
      const button = event.target.closest("[data-patient]");
      if (button) openDrawer(button.dataset.patient, button);
    });

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") closeDrawer();
      if (
        event.key === "/" &&
        document.activeElement !== elements.search &&
        !["INPUT", "SELECT", "TEXTAREA"].includes(
          document.activeElement.tagName
        )
      ) {
        event.preventDefault();
        elements.search.focus();
      }
      if (event.key === "Tab" && !elements.drawer.hidden) {
        const focusable = Array.from(
          elements.drawer.querySelectorAll(
            'button, a[href], input, select, [tabindex]:not([tabindex="-1"])'
          )
        ).filter((node) => !node.disabled);
        if (focusable.length) {
          const first = focusable[0];
          const last = focusable[focusable.length - 1];
          if (event.shiftKey && document.activeElement === first) {
            event.preventDefault();
            last.focus();
          } else if (
            !event.shiftKey &&
            document.activeElement === last
          ) {
            event.preventDefault();
            first.focus();
          }
        }
      }
    });
  }

  renderOverview();
  renderModels();
  bindControls();
  applyFilters();
})();
