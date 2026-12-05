import { CatScene } from "./scene.js";
import { KeyboardControls, actionFromKeys } from "./controls.js";

function requiredElement(id) {
  const element = document.getElementById(id);
  if (!element) throw new Error(`缺少网页元素 #${id}`);
  return element;
}

const elements = {
  connection: requiredElement("connection"),
  status: requiredElement("status"),
  sessionError: requiredElement("session-error"),
  controlMode: requiredElement("control-mode"),
  policyStatus: requiredElement("policy-status"),
  aiModeButton: requiredElement("ai-mode-button"),
  manualModeButton: requiredElement("manual-mode-button"),
  scoreCat: requiredElement("score-cat"),
  scoreMouse: requiredElement("score-mouse"),
  roundPhase: requiredElement("round-phase"),
  timeLeft: requiredElement("time-left"),
  stepCount: requiredElement("step-count"),
  preyStatus: requiredElement("prey-status"),
  preyDistance: requiredElement("prey-distance"),
  preyVisible: requiredElement("prey-visible"),
  preySeesCat: requiredElement("prey-sees-cat"),
  collisions: requiredElement("collisions"),
  rulesLine: requiredElement("rules-line"),
  cameraMode: requiredElement("camera-mode"),
  pauseButton: requiredElement("pause-button"),
  resetButton: requiredElement("reset-button"),
  cameraButton: requiredElement("camera-button"),
  mouseButton: requiredElement("mouse-button"),
};

const scene = new CatScene(requiredElement("scene-container"));
const keyboard = new KeyboardControls(window);

let socket = null;
let actionTimer = null;
let animationFrame = null;
let previousFrameTime = null;
let latestState = null;
let paused = false;
let disposed = false;

// 本次会话（打开页面以来）的比分：猫赢几局、鼠赢几局。
const sessionScore = { cat: 0, mouse: 0 };
let roundResultCounted = false;

const preyStateLabels = {
  wander: "游荡",
  alert: "警觉",
  flee: "逃跑",
  return: "返巢",
  rest: "休息",
};

// 一局结束时服务器会把结束画面连发几秒，所以每局只记一次分。
function trackRoundResult(state) {
  if (!(state.terminated || state.truncated)) {
    roundResultCounted = false; // 新的一局已经开始
    return;
  }
  if (roundResultCounted) return;
  roundResultCounted = true;
  const outcome = state.info?.outcome;
  if (outcome === "cat") sessionScore.cat += 1;
  else if (outcome === "mouse") sessionScore.mouse += 1;
}

function showError(message) {
  elements.sessionError.textContent = `错误：${message}`;
  elements.sessionError.hidden = false;
}

function clearError() {
  elements.sessionError.textContent = "";
  elements.sessionError.hidden = true;
}

function displayNumber(value) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(2) : "--";
}

function updatePauseButton() {
  // 只改按钮里的文字，保留后面的快捷键标签 <kbd>。
  elements.pauseButton.querySelector("span").textContent = paused ? "继续模拟" : "暂停模拟";
  elements.pauseButton.setAttribute("aria-pressed", String(paused));
}

function updateStatus() {
  if (!latestState) {
    elements.status.textContent = "等待环境状态";
    delete elements.status.dataset.result;
    return;
  }
  const info = latestState?.info ?? {};
  const steps = Number(info.steps ?? 0);
  let text;
  let result = "";
  if (info.outcome === "cat") {
    text = `猫胜：第 ${steps} 步抓到老鼠，稍后自动开下一局`;
    result = "cat";
  } else if (info.outcome === "mouse") {
    text = `鼠胜：${steps} 步过去猫没抓到，稍后自动开下一局`;
    result = "mouse";
  } else if (latestState?.terminated) {
    text = "本回合已结束，稍后自动开下一局";
  } else if (latestState?.truncated) {
    text = "本回合已达到时长上限，稍后自动开下一局";
  } else if (paused) {
    text = "已暂停";
  } else if (info.phase === "prep") {
    text = "准备阶段：猫不能动，老鼠先找地方躲";
  } else {
    text = "追捕中";
  }
  elements.status.textContent = text;
  if (result) elements.status.dataset.result = result;
  else delete elements.status.dataset.result;
}

function updateModeControls(state) {
  const mode = state.control_mode === "ai" ? "ai" : "manual";
  const isAi = mode === "ai";
  elements.controlMode.textContent = isAi ? "AI 自动演示" : "人工控制";
  elements.aiModeButton.setAttribute("aria-pressed", String(isAi));
  elements.manualModeButton.setAttribute("aria-pressed", String(!isAi));

  const policy = state.policy;
  if (!policy || typeof policy !== "object") {
    elements.policyStatus.textContent = "AI 策略状态未知";
    elements.policyStatus.dataset.available = "unknown";
    elements.aiModeButton.disabled = true;
  } else {
    const available = policy.available === true;
    elements.policyStatus.dataset.available = String(available);
    elements.aiModeButton.disabled = !available;
    if (available) {
      elements.policyStatus.textContent = `AI 策略已加载：${policy.name || "未命名策略"}`;
      if (policy.note) elements.policyStatus.title = String(policy.note);
    } else {
      const reason = policy.error ? `：${policy.error}` : "";
      elements.policyStatus.textContent = `AI 策略不可用${reason}，仍可人工控制`;
    }
  }
  elements.manualModeButton.disabled = false;
}

// 老鼠是脚本鼠还是学习型鼠（共进化训练出的线性策略）。没训练出鼠基因时按钮禁用。
function updateMouseControls(state) {
  const mousePolicy = state.mouse_policy ?? {};
  const available = mousePolicy.available === true;
  const learned = mousePolicy.mode === "learned";
  elements.mouseButton.querySelector("span").textContent = learned
    ? "老鼠：学习型鼠"
    : "老鼠：脚本鼠";
  elements.mouseButton.setAttribute("aria-pressed", String(learned));
  elements.mouseButton.disabled = !available;
  elements.mouseButton.title = available
    ? `切换老鼠（当前：${learned ? "学习型鼠" : "脚本鼠"}）；切换后本局重开`
    : `学习型鼠不可用：还没有训练出鼠基因${
      mousePolicy.error ? `（${mousePolicy.error}）` : ""
    }`;
}

function updateHud(state) {
  const info = state.info ?? {};
  const config = state.config ?? {};
  const preyType = info.prey_type ?? state.prey?.kind;
  const preyState = info.prey_state ?? state.prey?.state;
  const learnedMouse = state.mouse_policy?.mode === "learned";
  trackRoundResult(state);
  elements.scoreCat.textContent = String(sessionScore.cat);
  elements.scoreMouse.textContent = String(sessionScore.mouse);

  // 回合规则：dt 秒/步；episode_step_limit = 0 表示不限时（旧行为）。
  const dt = Number(config.dt) || 0.1;
  const limit = Number(config.episode_step_limit ?? 0);
  const prepSteps = Number(config.prep_steps ?? 0);
  const steps = Number(info.steps ?? 0);
  const timed = limit > 0;
  const inPrep = timed && info.phase === "prep";
  elements.roundPhase.textContent = !timed
    ? "不限时"
    : (inPrep ? `准备（${steps}/${prepSteps}）` : `追捕（第 ${steps - prepSteps} 步）`);
  elements.timeLeft.textContent = timed ? (Math.max(0, limit - steps) * dt).toFixed(1) : "--";
  elements.stepCount.textContent = timed ? `${steps} / ${limit}` : String(steps);

  // 学习型鼠不走内置状态机，info 里的 prey_state 是状态机残留的旧值，不展示。
  let preyText = learnedMouse
    ? "学习型鼠"
    : (preyState
      ? (preyStateLabels[preyState] ?? String(preyState))
      : (preyType === "apple" ? "静止，等待捕获" : "未知"));
  if (preyType === "mouse") {
    const cooldown = Number(info.nest_cooldown_remaining ?? 0);
    if (info.prey_in_nest) preyText += " · 在巢里";
    else if (cooldown > 0) preyText += ` · 离巢冷却 ${cooldown.toFixed(1)} 秒`;
  }
  elements.preyStatus.textContent = preyText;
  // 这是观战者看到的真实距离；猫自己的观测里，看不见老鼠时距离是 0。
  elements.preyDistance.textContent = displayNumber(info.distance_to_prey);
  elements.preyVisible.textContent = preyType === "mouse"
    ? (info.prey_visible ? "看得见" : "看不见")
    : "--";
  // 鼠的对称视角：看不见 = 猫在它的盲区里（或被墙挡住），此时它不会逃跑。
  elements.preySeesCat.textContent = preyType === "mouse"
    ? (info.mouse_sees_cat ? "看得见" : "看不见（猫在盲区）")
    : "--";
  elements.collisions.textContent = String(info.collisions ?? 0);
  if (timed && !elements.rulesLine.dataset.filled) {
    const mouseFov = Number(config.mouse_fov_deg);
    const mouseRange = Number(config.mouse_view_range);
    elements.rulesLine.textContent = [
      `一局 ${(limit * dt).toFixed(0)} 秒（准备 ${(prepSteps * dt).toFixed(1)} 秒）`,
      `猫视野 ${Number(config.fov_deg)}° / ${Number(config.view_range)} 米`,
      Number.isFinite(mouseFov) && mouseFov > 0
        ? `鼠视野 ${mouseFov}° / ${mouseRange} 米（身后是盲区）`
        : "",
      `猫 ${Number(config.cat_speed).toFixed(2)} 米/秒 · 鼠 ${Number(config.mouse_speed).toFixed(2)} 米/秒`,
      `巢内最多待 ${Number(config.nest_max_stay)} 秒`,
    ].filter(Boolean).join(" · ");
    elements.rulesLine.dataset.filled = "true";
  }
  updateModeControls(state);
  updateMouseControls(state);
  updateStatus();
}

function updateCameraMode() {
  const label = scene.cameraMode === "head" ? "头部视角" : "自由视角";
  elements.cameraMode.textContent = label;
  elements.cameraButton.querySelector("span").textContent = scene.cameraMode === "head"
    ? "切换自由视角"
    : "切换头部视角";
}

function sendMessage(message) {
  if (!socket || socket.readyState !== WebSocket.OPEN) {
    showError("WebSocket 尚未连接，请稍后重试或刷新页面");
    return false;
  }

  try {
    socket.send(JSON.stringify(message));
    return true;
  } catch (error) {
    showError(`消息发送失败：${error.message}`);
    return false;
  }
}

function stopActionTimer() {
  if (actionTimer !== null) {
    window.clearInterval(actionTimer);
    actionTimer = null;
  }
}

function startActionTimer() {
  stopActionTimer();
  actionTimer = window.setInterval(() => {
    if (!paused) sendMessage(actionFromKeys(keyboard.pressedKeys));
  }, 100);
}

function handleSnapshot(state) {
  latestState = state;
  try {
    scene.update(state);
    updateHud(state);
  } catch (error) {
    showError(`快照渲染失败：${error.message}`);
  }
}

function connect() {
  elements.connection.textContent = "连接中";
  elements.status.textContent = "正在建立会话";

  const protocol = window.location.protocol === "https:" ? "wss" : "ws";
  try {
    socket = new WebSocket(`${protocol}://${window.location.host}/ws`);
  } catch (error) {
    elements.connection.textContent = "连接失败";
    showError(error.message);
    return;
  }

  socket.addEventListener("open", () => {
    elements.connection.textContent = "已连接";
    clearError();
    updateStatus();
    startActionTimer();
  });

  socket.addEventListener("message", (event) => {
    let message;
    try {
      message = JSON.parse(event.data);
    } catch {
      showError("服务器返回了无法解析的消息");
      return;
    }

    if (message.type === "state") {
      handleSnapshot(message);
    } else if (message.type === "error") {
      showError(message.message || "服务器拒绝了本次操作");
    } else {
      showError(`未知服务器消息类型：${String(message.type)}`);
    }
  });

  socket.addEventListener("error", () => {
    elements.connection.textContent = "连接错误";
    showError("WebSocket 连接异常");
  });

  socket.addEventListener("close", () => {
    stopActionTimer();
    if (disposed) return;
    elements.connection.textContent = "已断开";
    elements.status.textContent = "连接已断开，请刷新页面重新连接";
    elements.aiModeButton.disabled = true;
    elements.manualModeButton.disabled = true;
  });
}

function setControlMode(mode) {
  clearError();
  sendMessage({ type: "mode", mode });
}

function handleAiMode() {
  setControlMode("ai");
}

function handleManualMode() {
  setControlMode("manual");
}

function handlePause() {
  paused = !paused;
  updatePauseButton();
  updateStatus();
}

function handleReset() {
  clearError();
  if (!sendMessage({ type: "reset" })) return;
  latestState = null;
  paused = false;
  roundResultCounted = false;
  keyboard.pressedKeys.clear();
  updatePauseButton();
  updateStatus();
}

function handleCameraToggle() {
  scene.toggleCamera();
  updateCameraMode();
}

function handleMouseToggle() {
  if (elements.mouseButton.disabled) return;
  clearError();
  const learned = latestState?.mouse_policy?.mode === "learned";
  sendMessage({ type: "mouse", mouse: learned ? "script" : "learned" });
}

function isEditableTarget(target) {
  if (!target) return false;
  const tagName = target.tagName?.toLowerCase();
  return target.isContentEditable
    || tagName === "input" || tagName === "textarea" || tagName === "select";
}

// 按钮上标了快捷键，这里让它们真的生效：P 暂停、R 复位、M 换老鼠、Tab 切视角。
function handleShortcut(event) {
  if (event.repeat || isEditableTarget(event.target)) return;
  if (event.code === "KeyP") {
    event.preventDefault();
    handlePause();
  } else if (event.code === "KeyR") {
    event.preventDefault();
    handleReset();
  } else if (event.code === "KeyM") {
    event.preventDefault();
    handleMouseToggle();
  } else if (event.code === "Tab") {
    event.preventDefault();
    handleCameraToggle();
  }
}

function handleResize() {
  scene.resize();
}

function animate(frameTime) {
  if (disposed) return;
  const dtSeconds = previousFrameTime === null ? 0 : Math.min((frameTime - previousFrameTime) / 1000, 0.1);
  previousFrameTime = frameTime;
  scene.updateCamera(dtSeconds, keyboard.pressedKeys);
  animationFrame = window.requestAnimationFrame(animate);
}

function cleanup() {
  if (disposed) return;
  disposed = true;
  stopActionTimer();
  if (animationFrame !== null) window.cancelAnimationFrame(animationFrame);
  window.removeEventListener("resize", handleResize);
  window.removeEventListener("beforeunload", cleanup);
  window.removeEventListener("keydown", handleShortcut);
  elements.pauseButton.removeEventListener("click", handlePause);
  elements.resetButton.removeEventListener("click", handleReset);
  elements.cameraButton.removeEventListener("click", handleCameraToggle);
  elements.mouseButton.removeEventListener("click", handleMouseToggle);
  elements.aiModeButton.removeEventListener("click", handleAiMode);
  elements.manualModeButton.removeEventListener("click", handleManualMode);
  keyboard.dispose();
  scene.dispose();
  if (socket && socket.readyState < WebSocket.CLOSING) socket.close();
}

elements.pauseButton.addEventListener("click", handlePause);
elements.resetButton.addEventListener("click", handleReset);
elements.cameraButton.addEventListener("click", handleCameraToggle);
elements.mouseButton.addEventListener("click", handleMouseToggle);
elements.aiModeButton.addEventListener("click", handleAiMode);
elements.manualModeButton.addEventListener("click", handleManualMode);
window.addEventListener("resize", handleResize);
window.addEventListener("beforeunload", cleanup);
window.addEventListener("keydown", handleShortcut);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) keyboard.pressedKeys.clear();
});

updatePauseButton();
updateCameraMode();
connect();
animationFrame = window.requestAnimationFrame(animate);