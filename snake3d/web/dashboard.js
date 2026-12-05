const POLL_INTERVAL_MS = 2000;

function requiredElement(id) {
  const element = document.getElementById(id);
  if (!element) throw new Error(`缺少网页元素 #${id}`);
  return element;
}

const elements = {
  generationCount: requiredElement("generation-count"),
  latestGeneration: requiredElement("latest-generation"),
  selectedLabel: requiredElement("selected-label"),
  selectedGeneration: requiredElement("selected-generation"),
  successRate: requiredElement("success-rate"),
  mouseSurvival: requiredElement("mouse-survival"),
  duelRate: requiredElement("duel-rate"),
  updated: requiredElement("metrics-updated"),
  status: requiredElement("metrics-status"),
  canvas: requiredElement("evolution-chart"),
};

const context = elements.canvas.getContext("2d");
if (!context) throw new Error("当前浏览器无法创建 Canvas 2D 上下文");

// 这个面板读两种训练曲线：只训猫（snake3d.evolve）或猫鼠共进化（snake3d.coevolve）。
// 共进化的每条记录多一个 mouse_survival_vs_instinct，用它判断是哪一种。
// 三条线都是 0–100% 的胜率/存活率，所以纵轴固定 0–100%，不做归一化。
const SERIES_COLORS = {
  eval_success_rate: "#a8ff60", // 猫胜率（对脚本鼠）
  mouse_survival_vs_instinct: "#65c7ff", // 鼠存活率（对本能猫）
  cat_win_vs_best_mouse: "#f2c14e", // 互搏猫胜率（参考）
};
const EVOLUTION_SERIES = ["eval_success_rate"];
const COEVOLUTION_SERIES = Object.keys(SERIES_COLORS);

let generations = [];
let pollTimer = null;
let polling = false;
let disposed = false;

function finiteNumber(value) {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function formatRate(value) {
  const number = finiteNumber(value);
  return number === null ? "--" : `${(number * 100).toFixed(1)}%`;
}

function drawGrid(width, height, plot) {
  context.clearRect(0, 0, width, height);
  context.fillStyle = "#0b1214";
  context.fillRect(0, 0, width, height);
  context.font = "9px 'Cascadia Code', monospace";
  context.textBaseline = "middle";

  for (let index = 0; index <= 4; index += 1) {
    const ratio = index / 4;
    const y = plot.top + ratio * plot.height;
    context.beginPath();
    context.strokeStyle = "rgba(167, 196, 186, 0.12)";
    context.lineWidth = 1;
    context.moveTo(plot.left, y);
    context.lineTo(plot.left + plot.width, y);
    context.stroke();

    context.fillStyle = "#71857d";
    context.textAlign = "right";
    context.fillText(`${Math.round((1 - ratio) * 100)}%`, plot.left - 7, y);
  }

  context.beginPath();
  context.strokeStyle = "rgba(167, 196, 186, 0.2)";
  context.moveTo(plot.left, plot.top);
  context.lineTo(plot.left, plot.top + plot.height);
  context.lineTo(plot.left + plot.width, plot.top + plot.height);
  context.stroke();
}

function drawEmptyChart(plot) {
  context.fillStyle = "#81958e";
  context.font = "12px 'Microsoft YaHei', sans-serif";
  context.textAlign = "center";
  context.textBaseline = "middle";
  context.fillText("暂无逐代训练指标", plot.left + plot.width / 2, plot.top + plot.height / 2);
}

function isCoevolution(records) {
  return records.some(
    (record) => finiteNumber(record?.mouse_survival_vs_instinct) !== null,
  );
}

function drawSeries(records, key, plot) {
  const values = records.map((record) => finiteNumber(record?.[key]));
  const denominator = Math.max(records.length - 1, 1);

  context.beginPath();
  context.strokeStyle = SERIES_COLORS[key];
  context.lineWidth = 1.8;
  context.lineJoin = "round";
  context.lineCap = "round";

  let hasPreviousPoint = false;
  values.forEach((value, index) => {
    if (value === null) {
      hasPreviousPoint = false;
      return;
    }
    const x = records.length === 1
      ? plot.left + plot.width / 2
      : plot.left + (index / denominator) * plot.width;
    // 纵轴固定 0–100%（绝对刻度），不做最大最小归一化。
    const y = plot.top + (1 - value) * plot.height;
    if (!hasPreviousPoint) context.moveTo(x, y);
    else context.lineTo(x, y);
    hasPreviousPoint = true;
  });
  context.stroke();

  values.forEach((value, index) => {
    if (value === null || (records.length > 24 && index !== values.length - 1)) return;
    const x = records.length === 1
      ? plot.left + plot.width / 2
      : plot.left + (index / denominator) * plot.width;
    const y = plot.top + (1 - value) * plot.height;
    context.beginPath();
    context.fillStyle = SERIES_COLORS[key];
    context.arc(x, y, index === values.length - 1 ? 3 : 2, 0, Math.PI * 2);
    context.fill();
  });
}

function drawGenerationLabels(records, plot) {
  if (records.length === 0) return;
  const first = records[0]?.generation ?? 0;
  const last = records[records.length - 1]?.generation ?? records.length - 1;
  context.fillStyle = "#71857d";
  context.font = "9px 'Cascadia Code', monospace";
  context.textBaseline = "top";
  context.textAlign = "left";
  context.fillText(`G${String(first)}`, plot.left, plot.top + plot.height + 8);
  if (records.length > 1) {
    context.textAlign = "right";
    context.fillText(`G${String(last)}`, plot.left + plot.width, plot.top + plot.height + 8);
  }
}

function drawChart() {
  const bounds = elements.canvas.getBoundingClientRect();
  const width = Math.max(1, Math.round(bounds.width || elements.canvas.clientWidth || 248));
  const height = Math.max(1, Math.round(bounds.height || elements.canvas.clientHeight || 190));
  const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
  const targetWidth = Math.round(width * pixelRatio);
  const targetHeight = Math.round(height * pixelRatio);
  if (elements.canvas.width !== targetWidth || elements.canvas.height !== targetHeight) {
    elements.canvas.width = targetWidth;
    elements.canvas.height = targetHeight;
  }
  context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);

  const plot = {
    left: 40,
    top: 12,
    width: Math.max(1, width - 52),
    height: Math.max(1, height - 42),
  };
  drawGrid(width, height, plot);
  if (generations.length === 0) {
    drawEmptyChart(plot);
    return;
  }
  const keys = isCoevolution(generations) ? COEVOLUTION_SERIES : EVOLUTION_SERIES;
  keys.forEach((key) => drawSeries(generations, key, plot));
  drawGenerationLabels(generations, plot);
}

function updateSummary(data) {
  const latest = data.latest && typeof data.latest === "object"
    ? data.latest
    : (generations[generations.length - 1] ?? null);
  const coevolution = isCoevolution(generations);
  const selected = coevolution && data.selected && typeof data.selected === "object"
    ? data.selected
    : null;
  const generationCount = finiteNumber(data.generation_count) ?? generations.length;
  elements.generationCount.textContent = String(generationCount);
  elements.latestGeneration.textContent = latest?.generation === undefined
    ? "--"
    : `G${String(latest.generation)}`;
  elements.selectedLabel.textContent = coevolution
    ? "入选的猫 / 鼠基因（第几代）"
    : "入选的猫基因（第几代）";
  elements.selectedGeneration.textContent = selected
    ? `${selected.cat_generation ?? "--"} / ${selected.mouse_generation ?? "--"}`
    : String(data.selected_generation ?? "--");
  // 共进化：展示「入选的那个基因」在固定基线上的成绩（它是按这个成绩挑出来的）；
  // 只训猫：入选代的成绩记录在 metrics 的 generations 里，按代号找出来。
  const selectedRecord = !coevolution && Number.isInteger(data.selected_generation)
    ? (generations.find((record) => record?.generation === data.selected_generation) ?? latest)
    : latest;
  elements.successRate.textContent = formatRate(
    selected ? selected.cat_win_vs_scripted : selectedRecord?.eval_success_rate,
  );
  elements.mouseSurvival.textContent = formatRate(
    selected ? selected.mouse_survival_vs_instinct : latest?.mouse_survival_vs_instinct,
  );
  elements.duelRate.textContent = formatRate(latest?.cat_win_vs_best_mouse);
}

function updateTimestamp(seconds) {
  const timestamp = finiteNumber(seconds);
  if (timestamp === null) {
    elements.updated.textContent = "指标更新时间未知";
    return;
  }
  const date = new Date(timestamp * 1000);
  if (Number.isNaN(date.getTime())) {
    elements.updated.textContent = "指标更新时间未知";
    return;
  }
  elements.updated.textContent = `文件更新于 ${date.toLocaleString("zh-CN", { hour12: false })}`;
}

async function loadMetrics() {
  if (polling || disposed) return;
  polling = true;
  try {
    const response = await fetch("/api/evolution", {
      headers: { Accept: "application/json" },
      cache: "no-store",
    });
    let data = null;
    try {
      data = await response.json();
    } catch {
      throw new Error(`指标接口返回了非 JSON 内容（HTTP ${response.status}）`);
    }
    if (!response.ok) {
      throw new Error(data?.detail || `指标请求失败（HTTP ${response.status}）`);
    }
    if (!data || !Array.isArray(data.generations)) {
      throw new Error("指标数据缺少有效的 generations 字段");
    }
    if (disposed) return;

    generations = data.generations;
    updateSummary(data);
    updateTimestamp(data.updated_at);
    elements.status.classList.remove("error");
    elements.status.textContent = data.updated_recently === true
      ? "指标最近 30 秒内有更新；这不代表训练进程仍在运行"
      : "指标已加载；文件近期未更新不代表训练进程已停止";
    drawChart();
  } catch (error) {
    if (disposed) return;
    elements.status.classList.add("error");
    elements.status.textContent = `指标读取失败：${error.message}；2 秒后重试`;
    drawChart();
  } finally {
    polling = false;
  }
}

function cleanup() {
  if (disposed) return;
  disposed = true;
  if (pollTimer !== null) window.clearInterval(pollTimer);
  resizeObserver?.disconnect();
  if (!resizeObserver) window.removeEventListener("resize", drawChart);
  window.removeEventListener("beforeunload", cleanup);
}

const resizeObserver = typeof ResizeObserver === "function"
  ? new ResizeObserver(drawChart)
  : null;
if (resizeObserver) resizeObserver.observe(elements.canvas);
else window.addEventListener("resize", drawChart);

window.addEventListener("beforeunload", cleanup);
drawChart();
loadMetrics();
pollTimer = window.setInterval(loadMetrics, POLL_INTERVAL_MS);