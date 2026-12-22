"use strict";

const element = (id) => document.getElementById(id);
const view = { reportId: null, page: null, marks: [] };
let reports = [];
let pollTimer = null;

function node(tag, className, text) {
  const created = document.createElement(tag);
  if (className) created.className = className;
  if (text !== undefined) created.textContent = text;
  return created;
}

async function request(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error("This page cannot reach its server. Check that the application is running.");
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(typeof body.detail === "string" ? body.detail : `The request failed (HTTP ${response.status}).`);
  }
  return body;
}

/* Reports */

async function loadReports(selected) {
  reports = await request("/api/reports");
  const select = element("report");
  const wanted = selected ?? select.value;
  const options = reports.map((r) => new Option(r.filename, r.document_id));
  select.replaceChildren(...(options.length ? options : [new Option("No reports yet", "")]));
  if (reports.some((r) => r.document_id === wanted)) select.value = wanted;
  showReportStatus();
}

function currentReport() {
  return reports.find((r) => r.document_id === element("report").value);
}

function showReportStatus() {
  const report = currentReport();
  const status = element("report-status");
  status.classList.toggle("failure", report?.state === "failed");
  document.querySelector("#ask button").disabled = report?.state !== "ready";

  if (!report) {
    status.textContent = "Add an annual report to begin.";
  } else if (report.state === "failed") {
    status.textContent = report.error;
  } else if (report.state === "processing") {
    status.textContent = report.page_count
      ? `Reading page ${report.pages_done} of ${report.page_count}.`
      : "Waiting to be read.";
  } else {
    const blank = report.pages_without_text.length;
    status.textContent = `${report.page_count} pages.` +
      (blank ? ` ${blank} without readable text (blank or images only) cannot be searched.` : "");
  }

  clearTimeout(pollTimer);
  if (reports.some((r) => r.state === "processing")) {
    pollTimer = setTimeout(() => loadReports().catch(showReportError), 700);
  }
}

function showReportError(error) {
  element("report-status").classList.add("failure");
  element("report-status").textContent = error.message;
}

element("report").addEventListener("change", showReportStatus);

element("file").addEventListener("change", async (event) => {
  const [file] = event.target.files;
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  element("report-status").textContent = `Uploading ${file.name}.`;
  try {
    const { document_id: id } = await request("/api/reports", { method: "POST", body: form });
    await loadReports(id);
  } catch (error) {
    showReportError(error);
  }
  event.target.value = "";
});

/* Questions */

element("ask").addEventListener("submit", async (event) => {
  event.preventDefault();
  const report = currentReport();
  const question = element("question").value.trim();
  if (!report || question.length < 3) return;

  const article = node("article");
  const pending = node("p", "note", "Searching the report and checking the answer.");
  article.append(node("h2", "", question), pending);
  element("answers").prepend(article);
  const button = event.target.querySelector("button");
  button.disabled = true;
  try {
    const result = await request(`/api/reports/${report.document_id}/questions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    pending.remove();
    renderAnswer(article, report, result);
  } catch (error) {
    pending.className = "failure";
    pending.textContent = error.message;
  }
  button.disabled = currentReport()?.state !== "ready";
});

element("question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    element("ask").requestSubmit();
  }
});

function renderAnswer(article, report, result) {
  article.append(node("p", result.found ? "answer" : "answer absent", result.answer));
  if (result.note) article.append(node("p", "note", result.note));

  if (result.calculations.length) {
    const list = node("ul", "working");
    for (const { description, expression, result: value } of result.calculations) {
      list.append(node("li", "", `${description}: ${expression} = ${value.toLocaleString("en-IN")}`));
    }
    article.append(list);
  }

  const sources = result.citations.map((citation) => renderSource(report, citation));
  article.append(...sources);
  sources[0]?.click();
}

function renderSource(report, citation) {
  const button = node("button", "source");
  button.type = "button";
  button.setAttribute("aria-pressed", "false");
  const printed = citation.printed_label && citation.printed_label !== String(citation.page)
    ? ` (printed as ${citation.printed_label})` : "";
  button.append(
    node("span", "source-title", `Page ${citation.page}${printed}`),
    node("span", "source-section", [citation.section, citation.units].filter(Boolean).join(", ")),
    renderExcerpt(citation),
  );
  button.addEventListener("click", () => {
    for (const other of document.querySelectorAll(".source")) other.setAttribute("aria-pressed", "false");
    button.setAttribute("aria-pressed", "true");
    showPage(report, citation.page, citation.marks);
  });
  return button;
}

function renderExcerpt(citation) {
  const isTable = citation.lines.some((line) => line.kind === "table_row");
  if (!isTable) {
    return node("span", "source-text", citation.lines.map((line) => line.text).join(" "));
  }
  const table = node("table");
  const addRow = (text, tag) => {
    const row = table.insertRow();
    for (const value of text.split(" | ")) row.append(node(tag, "", value));
  };
  if (citation.header) addRow(citation.header, "th");
  for (const line of citation.lines) addRow(line.text, line.kind === "table_header" ? "th" : "td");
  return table;
}

/* Source page */

function showPage(report, page, marks) {
  Object.assign(view, { report, page, marks });
  const query = new URLSearchParams(marks.map((mark) => ["mark", mark.join(",")]));
  const image = element("page-image");
  image.src = `/api/reports/${report.document_id}/pages/${page}.png?${query}`;
  image.alt = `Page ${page} of ${report.filename}`;
  image.hidden = false;
  element("page-empty").hidden = true;
  element("page-bar").hidden = false;
  element("page-label").textContent = `Page ${page} of ${report.page_count}`;
  element("previous").disabled = page <= 1;
  element("next").disabled = page >= report.page_count;
}

element("page-image").addEventListener("load", (event) => {
  // Bring the first highlighted line into view. Page images are rendered at twice PDF scale.
  const image = event.target;
  const top = Math.min(...view.marks.map((mark) => mark[1]));
  if (Number.isFinite(top)) {
    const scale = (image.clientWidth / image.naturalWidth) * 2;
    image.parentElement.scrollTo({ top: Math.max(0, top * scale - 160) });
  }
});
element("previous").addEventListener("click", () => showPage(view.report, view.page - 1, []));
element("next").addEventListener("click", () => showPage(view.report, view.page + 1, []));

loadReports().catch(showReportError);
