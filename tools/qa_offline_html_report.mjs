import { spawn } from "node:child_process";
import {
  existsSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { basename, isAbsolute, join, resolve, sep } from "node:path";
import { pathToFileURL } from "node:url";

class CdpClient {
  constructor(webSocketUrl) {
    this.webSocketUrl = webSocketUrl;
    this.socket = null;
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = new Map();
  }

  async connect() {
    this.socket = new WebSocket(this.webSocketUrl);
    await new Promise((resolvePromise, rejectPromise) => {
      const timer = setTimeout(
        () => rejectPromise(new Error("Timed out connecting to Chrome DevTools")),
        10_000
      );
      this.socket.addEventListener(
        "open",
        () => {
          clearTimeout(timer);
          resolvePromise();
        },
        { once: true }
      );
      this.socket.addEventListener(
        "error",
        () => {
          clearTimeout(timer);
          rejectPromise(new Error("Chrome DevTools WebSocket connection failed"));
        },
        { once: true }
      );
    });

    this.socket.addEventListener("message", (event) => {
      const message = JSON.parse(String(event.data));
      if (message.id) {
        const waiter = this.pending.get(message.id);
        if (!waiter) return;
        this.pending.delete(message.id);
        if (message.error) {
          waiter.reject(
            new Error(`${waiter.method}: ${message.error.message}`)
          );
        } else {
          waiter.resolve(message.result ?? {});
        }
        return;
      }
      const handlers = this.listeners.get(message.method) ?? [];
      handlers.forEach((handler) => handler(message.params ?? {}));
    });
  }

  call(method, params = {}) {
    const id = this.nextId++;
    return new Promise((resolvePromise, rejectPromise) => {
      this.pending.set(id, {
        method,
        resolve: resolvePromise,
        reject: rejectPromise,
      });
      this.socket.send(JSON.stringify({ id, method, params }));
    });
  }

  on(method, handler) {
    const handlers = this.listeners.get(method) ?? [];
    handlers.push(handler);
    this.listeners.set(method, handlers);
    return () => {
      const current = this.listeners.get(method) ?? [];
      this.listeners.set(
        method,
        current.filter((item) => item !== handler)
      );
    };
  }

  waitFor(method, timeoutMs = 15_000) {
    return new Promise((resolvePromise, rejectPromise) => {
      const timer = setTimeout(() => {
        unsubscribe();
        rejectPromise(new Error(`Timed out waiting for ${method}`));
      }, timeoutMs);
      const unsubscribe = this.on(method, (params) => {
        clearTimeout(timer);
        unsubscribe();
        resolvePromise(params);
      });
    });
  }

  close() {
    if (this.socket?.readyState === WebSocket.OPEN) {
      this.socket.close();
    }
  }
}

function parseArgs(argv) {
  const values = {};
  for (let index = 0; index < argv.length; index += 2) {
    const key = argv[index];
    const value = argv[index + 1];
    if (!key?.startsWith("--") || value === undefined) {
      throw new Error(
        "Usage: node qa_offline_html_report.mjs --report <folder> --chrome <exe> [--screenshot <png>]"
      );
    }
    values[key.slice(2)] = value;
  }
  if (!values.report || !values.chrome) {
    throw new Error("--report and --chrome are required");
  }
  return values;
}

function waitForFile(filePath, child, timeoutMs = 20_000) {
  return new Promise((resolvePromise, rejectPromise) => {
    const started = Date.now();
    const poll = () => {
      if (existsSync(filePath)) {
        resolvePromise();
        return;
      }
      if (child.exitCode !== null) {
        rejectPromise(
          new Error(`Chrome exited before DevTools became ready (${child.exitCode})`)
        );
        return;
      }
      if (Date.now() - started > timeoutMs) {
        rejectPromise(new Error("Timed out waiting for Chrome DevTools port"));
        return;
      }
      setTimeout(poll, 100);
    };
    poll();
  });
}

async function evaluate(client, expression) {
  const response = await client.call("Runtime.evaluate", {
    expression,
    awaitPromise: true,
    returnByValue: true,
    userGesture: true,
  });
  if (response.exceptionDetails) {
    const detail =
      response.exceptionDetails.exception?.description ??
      response.exceptionDetails.text ??
      "Unknown evaluation error";
    throw new Error(detail);
  }
  return response.result?.value;
}

function assertion(name, actual, expected) {
  const passed =
    typeof expected === "function" ? Boolean(expected(actual)) : actual === expected;
  return { name, passed, actual, expected: String(expected) };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const reportFolder = resolve(args.report);
  const chromePath = isAbsolute(args.chrome) ? args.chrome : resolve(args.chrome);
  const indexPath = join(reportFolder, "index.html");
  if (!existsSync(indexPath)) {
    throw new Error(`Report entry point does not exist: ${indexPath}`);
  }
  if (!existsSync(chromePath)) {
    throw new Error(`Chrome executable does not exist: ${chromePath}`);
  }

  const profile = mkdtempSync(join(tmpdir(), "tcga-html-qa-"));
  const chromeStderr = [];
  const chrome = spawn(
    chromePath,
    [
      "--headless=new",
      "--disable-gpu",
      "--disable-background-networking",
      "--disable-component-update",
      "--disable-default-apps",
      "--disable-extensions",
      "--disable-sync",
      "--metrics-recording-only",
      "--no-default-browser-check",
      "--no-first-run",
      "--allow-file-access-from-files",
      "--remote-debugging-port=0",
      `--user-data-dir=${profile}`,
      "about:blank",
    ],
    {
      stdio: ["ignore", "ignore", "pipe"],
      windowsHide: true,
    }
  );
  chrome.stderr.setEncoding("utf8");
  chrome.stderr.on("data", (chunk) => chromeStderr.push(chunk));

  let client;
  try {
    const portFile = join(profile, "DevToolsActivePort");
    await waitForFile(portFile, chrome);
    const [port] = readFileSync(portFile, "utf8").trim().split(/\r?\n/);
    const targets = await fetch(`http://127.0.0.1:${port}/json/list`).then(
      (response) => response.json()
    );
    const target = targets.find((item) => item.type === "page");
    if (!target?.webSocketDebuggerUrl) {
      throw new Error("Chrome did not expose a page target");
    }

    client = new CdpClient(target.webSocketDebuggerUrl);
    await client.connect();

    const runtimeErrors = [];
    const consoleErrors = [];
    const networkFailures = [];
    const logErrors = [];
    client.on("Runtime.exceptionThrown", ({ exceptionDetails }) => {
      runtimeErrors.push(
        exceptionDetails.exception?.description ?? exceptionDetails.text
      );
    });
    client.on("Runtime.consoleAPICalled", ({ type, args: consoleArgs }) => {
      if (type === "error" || type === "warning") {
        consoleErrors.push(
          consoleArgs
            .map((item) => item.value ?? item.description ?? "")
            .join(" ")
        );
      }
    });
    client.on("Network.loadingFailed", (failure) => {
      if (!failure.canceled) {
        networkFailures.push({
          errorText: failure.errorText,
          blockedReason: failure.blockedReason ?? null,
        });
      }
    });
    client.on("Log.entryAdded", ({ entry }) => {
      if (entry.level === "error" || entry.level === "warning") {
        logErrors.push(`${entry.level}: ${entry.text}`);
      }
    });

    await Promise.all([
      client.call("Page.enable"),
      client.call("Runtime.enable"),
      client.call("Network.enable"),
      client.call("Log.enable"),
      client.call("Emulation.setDeviceMetricsOverride", {
        width: 1440,
        height: 1000,
        deviceScaleFactor: 1,
        mobile: false,
      }),
    ]);

    const loaded = client.waitFor("Page.loadEventFired");
    const fileUrl = pathToFileURL(indexPath).href;
    const navigation = await client.call("Page.navigate", { url: fileUrl });
    if (navigation.errorText) {
      throw new Error(`Navigation failed: ${navigation.errorText}`);
    }
    await loaded;
    await evaluate(
      client,
      `new Promise((resolve) => {
        const deadline = Date.now() + 15000;
        const poll = () => {
          if (
            document.readyState === "complete" &&
            document.querySelectorAll("#patientRows tr").length > 0
          ) {
            resolve(true);
          } else if (Date.now() > deadline) {
            resolve(false);
          } else {
            setTimeout(poll, 50);
          }
        };
        poll();
      })`
    );

    const checks = [];
    const initial = await evaluate(
      client,
      `({
        protocol: location.protocol,
        title: document.title,
        patientCount: window.REPORT_DATA?.patients?.length,
        testCount: window.REPORT_DATA?.splits?.predefined_test?.patients,
        resultCount: document.querySelector("#resultCount")?.textContent.replace(/\\s+/g, " ").trim(),
        rowCount: document.querySelectorAll("#patientRows tr").length,
        pageStatus: document.querySelector("#pageStatus")?.textContent.trim(),
        modelCards: document.querySelectorAll("#modelGrid .model-card").length,
        kpiCards: document.querySelectorAll("#kpiGrid .kpi-card").length,
        externalResources: performance.getEntriesByType("resource")
          .map((item) => item.name)
          .filter((name) => !name.startsWith("file:"))
      })`
    );
    checks.push(assertion("file protocol", initial.protocol, "file:"));
    checks.push(assertion("patient data count", initial.patientCount, 423));
    checks.push(assertion("locked TEST count", initial.testCount, 142));
    checks.push(
      assertion("default TEST result count", initial.resultCount, (value) =>
        value.includes("142") && value.includes("423")
      )
    );
    checks.push(assertion("default page rows", initial.rowCount, 25));
    checks.push(
      assertion("default pagination", initial.pageStatus, (value) =>
        value.includes("1") && value.includes("6")
      )
    );
    checks.push(assertion("model metric cards", initial.modelCards, 2));
    checks.push(assertion("macro KPI cards", initial.kpiCards, 4));
    checks.push(assertion("no external resources", initial.externalResources.length, 0));

    const search = await evaluate(
      client,
      `(() => {
        const input = document.querySelector("#searchInput");
        input.value = "TCGA-A6-2671";
        input.dispatchEvent(new Event("input", { bubbles: true }));
        return {
          count: document.querySelectorAll("#patientRows tr").length,
          result: document.querySelector("#resultCount").textContent.replace(/\\s+/g, " ").trim(),
          first: document.querySelector("#patientRows tr strong")?.textContent.trim()
        };
      })()`
    );
    checks.push(assertion("patient search row count", search.count, 1));
    checks.push(assertion("patient search target", search.first, "TCGA-A6-2671"));

    const filterCounts = await evaluate(
      client,
      `(() => {
        const set = (id, value, eventName = "change") => {
          const element = document.querySelector(id);
          element.value = value;
          element.dispatchEvent(new Event(eventName, { bubbles: true }));
        };
        document.querySelector("#resetFilters").click();
        set("#splitFilter", "all");
        const all = Number(document.querySelector("#resultCount strong").textContent.replace(/[^0-9]/g, ""));
        set("#splitFilter", "predefined_test");
        set("#modelFilter", "baseline");
        set("#outcomeFilter", "FP");
        const baselineFp = Number(document.querySelector("#resultCount strong").textContent.replace(/[^0-9]/g, ""));
        set("#modelFilter", "mil");
        const milFp = Number(document.querySelector("#resultCount strong").textContent.replace(/[^0-9]/g, ""));
        set("#outcomeFilter", "all");
        set("#agreementFilter", "disagree");
        const disagreement = Number(document.querySelector("#resultCount strong").textContent.replace(/[^0-9]/g, ""));
        return { all, baselineFp, milFp, disagreement };
      })()`
    );
    checks.push(assertion("all-patient split filter", filterCounts.all, 423));
    checks.push(assertion("baseline TEST false positives", filterCounts.baselineFp, 40));
    checks.push(assertion("MIL TEST false positives", filterCounts.milFp, 76));
    checks.push(assertion("TEST model disagreements", filterCounts.disagreement, 41));

    const pagination = await evaluate(
      client,
      `(() => {
        document.querySelector("#resetFilters").click();
        const firstPagePatient = document.querySelector("#patientRows tr strong")?.textContent.trim();
        document.querySelector("#nextPage").click();
        return {
          status: document.querySelector("#pageStatus").textContent.trim(),
          firstPagePatient,
          secondPagePatient: document.querySelector("#patientRows tr strong")?.textContent.trim()
        };
      })()`
    );
    checks.push(
      assertion("next-page status", pagination.status, (value) =>
        value.includes("2") && value.includes("6")
      )
    );
    checks.push(
      assertion(
        "next-page rows changed",
        pagination.secondPagePatient !== pagination.firstPagePatient,
        true
      )
    );

    const sortResult = await evaluate(
      client,
      `(() => {
        document.querySelector("#resetFilters").click();
        const select = document.querySelector("#sortSelect");
        select.value = "mil-desc";
        select.dispatchEvent(new Event("change", { bubbles: true }));
        const expected = window.REPORT_DATA.patients
          .filter((patient) => patient.split === "predefined_test")
          .slice()
          .sort((a, b) => b.mil.probability - a.mil.probability || a.id.localeCompare(b.id))[0].id;
        return {
          first: document.querySelector("#patientRows tr strong")?.textContent.trim(),
          expected
        };
      })()`
    );
    checks.push(assertion("MIL probability sorting", sortResult.first, sortResult.expected));

    const drawer = await evaluate(
      client,
      `new Promise(async (resolve) => {
        document.querySelector("#resetFilters").click();
        const input = document.querySelector("#searchInput");
        input.value = "TCGA-A6-2671";
        input.dispatchEvent(new Event("input", { bubbles: true }));
        document.querySelector("[data-patient='TCGA-A6-2671']").click();
        const images = Array.from(document.querySelectorAll("#drawerBody .gallery img"));
        images.forEach((image) => { image.loading = "eager"; });
        await Promise.all(images.map((image) => {
          if (image.complete) return Promise.resolve();
          return new Promise((done) => {
            image.addEventListener("load", done, { once: true });
            image.addEventListener("error", done, { once: true });
            setTimeout(done, 5000);
          });
        }));
        resolve({
          hidden: document.querySelector("#patientDrawer").hidden,
          title: document.querySelector("#drawerTitle").textContent.trim(),
          galleryCount: images.length,
          brokenImages: images.filter((image) => !image.complete || image.naturalWidth === 0)
            .map((image) => image.getAttribute("src")),
          predictionCards: document.querySelectorAll("#drawerBody .prediction-card").length
        });
      })`
    );
    checks.push(assertion("patient drawer opens", drawer.hidden, false));
    checks.push(assertion("drawer patient title", drawer.title, "TCGA-A6-2671"));
    checks.push(
      assertion("drawer has preview gallery", drawer.galleryCount, (value) => value > 0)
    );
    checks.push(assertion("drawer preview images load", drawer.brokenImages.length, 0));
    checks.push(assertion("drawer model cards", drawer.predictionCards, 2));

    const escapeClosed = await evaluate(
      client,
      `(() => {
        document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
        return document.querySelector("#patientDrawer").hidden;
      })()`
    );
    checks.push(assertion("Escape closes drawer", escapeClosed, true));

    const visibleImages = await evaluate(
      client,
      `new Promise(async (resolve) => {
        document.querySelector("#resetFilters").click();
        const images = Array.from(document.querySelectorAll("img"));
        images.forEach((image) => { image.loading = "eager"; });
        await Promise.all(images.map((image) => {
          if (image.complete) return Promise.resolve();
          return new Promise((done) => {
            image.addEventListener("load", done, { once: true });
            image.addEventListener("error", done, { once: true });
            setTimeout(done, 5000);
          });
        }));
        resolve({
          total: images.length,
          broken: images.filter((image) => !image.complete || image.naturalWidth === 0)
            .map((image) => image.getAttribute("src"))
        });
      })`
    );
    checks.push(assertion("visible report images load", visibleImages.broken.length, 0));

    if (args.screenshot) {
      const screenshotPath = resolve(args.screenshot);
      const screenshot = await client.call("Page.captureScreenshot", {
        format: "png",
        fromSurface: true,
        captureBeyondViewport: false,
      });
      writeFileSync(screenshotPath, Buffer.from(screenshot.data, "base64"));
    }

    await new Promise((resolvePromise) => setTimeout(resolvePromise, 300));
    checks.push(assertion("no runtime exceptions", runtimeErrors.length, 0));
    checks.push(assertion("no console warnings/errors", consoleErrors.length, 0));
    checks.push(assertion("no network loading failures", networkFailures.length, 0));
    checks.push(assertion("no browser log warnings/errors", logErrors.length, 0));

    const failed = checks.filter((check) => !check.passed);
    const output = {
      status: failed.length ? "FAIL" : "PASS",
      browser: "Google Chrome headless",
      url: fileUrl,
      copiedPathHasSpaces: reportFolder.includes(" "),
      copiedPathHasNonAscii: /[^\x00-\x7F]/.test(reportFolder),
      initial,
      filterCounts,
      drawer,
      visibleImages,
      diagnostics: {
        runtimeErrors,
        consoleErrors,
        networkFailures,
        logErrors,
      },
      checks,
      screenshot: args.screenshot ? resolve(args.screenshot) : null,
    };
    process.stdout.write(`${JSON.stringify(output, null, 2)}\n`);
    if (failed.length) process.exitCode = 1;
  } finally {
    client?.close();
    if (chrome.exitCode === null) chrome.kill();
    await new Promise((resolvePromise) => {
      if (chrome.exitCode !== null) {
        resolvePromise();
        return;
      }
      const timer = setTimeout(resolvePromise, 3_000);
      chrome.once("exit", () => {
        clearTimeout(timer);
        resolvePromise();
      });
    });
    const safeTempRoot = resolve(tmpdir()) + sep;
    const resolvedProfile = resolve(profile);
    if (
      resolvedProfile.startsWith(safeTempRoot) &&
      basename(resolvedProfile).startsWith("tcga-html-qa-")
    ) {
      try {
        rmSync(resolvedProfile, { recursive: true, force: true });
      } catch {
        // Chrome can retain a short-lived file handle on Windows; QA is complete.
      }
    }
    if (chrome.exitCode && chromeStderr.length) {
      process.stderr.write(chromeStderr.join("").slice(-2_000));
    }
  }
}

main().catch((error) => {
  process.stderr.write(`${error.stack ?? error.message}\n`);
  process.exitCode = 1;
});
