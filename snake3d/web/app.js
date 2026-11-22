import { SnakeScene } from "./scene.js";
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
  captures: requiredElement("captures"),
  preyType: requiredElement("prey-type"),
  preyStatus: requiredElement("prey-status"),
  preyDistance: requiredElement("prey-distance"),
  firstCaptureSteps: requiredElement("first-capture-steps"),
  meanCaptureSteps: requiredElement("mean-capture-steps"),
  collisions: requiredElement("collisions"),
  cameraMode: requiredElement("camera-mode"),
  pauseButton: requiredElement("pause-button"),
  resetButton: requiredElement("reset-button"),
  cameraButton: requiredElement("camera-button"),
};

const scene = new SnakeScene(requiredElement("scene-container"));
const keyboard = new KeyboardControls(window);

let socket = null;
let actionTimer = null;
let animationFrame = null;
let previousFrameTime = null;
let latestState = null;
let paused = false;
let disposed = false;

const preyTypeLabels = {
  mouse: "老鼠",
  apple: "苹果",
};

const preyStateLabels = {
  wander: "游荡",
  alert: "警觉",
  flee: "逃离",
  return: "返巢",
  rest: "休息",
};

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
  elements.pauseButton.textContent = paused ? "继续" : "暂停";
  elements.pauseButton.setAttribute("aria-pressed", String(paused));
}

function updateStatus() {
  if (latestState?.terminated) {
    elements.status.textContent = "回合结束，请复位后再试";
  } else if (latestState?.truncated) {
    elements.status.textContent = "本回合已达到时长上限";
  } else {
    elements.status.textContent = paused ? "已暂停" : "运行中";
  }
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

function updateHud(state) {
  const info = state.info ?? {};
  const preyType = info.prey_type ?? state.prey?.kind;
  const preyState = info.prey_state ?? state.prey?.state;
  elements.captures.textContent = String(info.captures ?? 0);
  elements.preyType.textContent = preyTypeLabels[preyType] ?? (preyType ? String(preyType) : "未知");
  elements.preyStatus.textContent = preyState
    ? (preyStateLabels[preyState] ?? String(preyState))
    : (preyType === "apple" ? "静止，等待捕获" : "未知");
  elements.preyDistance.textContent = displayNumber(info.distance_to_prey);
  const captureSteps = Array.isArray(info.capture_steps) ? info.capture_steps : [];
  elements.firstCaptureSteps.textContent = captureSteps.length ? String(captureSteps[0]) : "--";
  elements.meanCaptureSteps.textContent =
    typeof info.mean_capture_steps === "number" ? info.mean_capture_steps.toFixed(1) : "--";
  elements.collisions.textContent = String(info.collisions ?? 0);
  updateModeControls(state);
  updateStatus();
}

function updateCameraMode() {
  const label = scene.cameraMode === "head" ? "头部视角" : "自由视角";
  elements.cameraMode.textContent = label;
  elements.cameraButton.textContent = scene.cameraMode === "head" ? "切换自由视角" : "切换头部视角";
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
  keyboard.pressedKeys.clear();
  updatePauseButton();
  updateStatus();
}

function handleCameraToggle() {
  scene.toggleCamera();
  updateCameraMode();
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
  elements.pauseButton.removeEventListener("click", handlePause);
  elements.resetButton.removeEventListener("click", handleReset);
  elements.cameraButton.removeEventListener("click", handleCameraToggle);
  elements.aiModeButton.removeEventListener("click", handleAiMode);
  elements.manualModeButton.removeEventListener("click", handleManualMode);
  keyboard.dispose();
  scene.dispose();
  if (socket && socket.readyState < WebSocket.CLOSING) socket.close();
}

elements.pauseButton.addEventListener("click", handlePause);
elements.resetButton.addEventListener("click", handleReset);
elements.cameraButton.addEventListener("click", handleCameraToggle);
elements.aiModeButton.addEventListener("click", handleAiMode);
elements.manualModeButton.addEventListener("click", handleManualMode);
window.addEventListener("resize", handleResize);
window.addEventListener("beforeunload", cleanup);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) keyboard.pressedKeys.clear();
});

updatePauseButton();
updateCameraMode();
connect();
animationFrame = window.requestAnimationFrame(animate);