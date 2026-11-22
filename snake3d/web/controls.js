const CONTROL_CODES = new Set([
  "ArrowLeft",
  "ArrowRight",
  "ArrowUp",
  "ArrowDown",
  "KeyA",
  "KeyD",
  "KeyW",
  "KeyS",
  "Space",
]);

function isEditableTarget(target) {
  if (!target) return false;
  const tagName = target.tagName?.toLowerCase();
  return target.isContentEditable || tagName === "input" || tagName === "textarea" || tagName === "select";
}

function clamp(value, minimum, maximum) {
  const number = Number(value);
  return Number.isFinite(number) ? Math.min(maximum, Math.max(minimum, number)) : 0;
}

export function createActionMessage({ turn = 0, speed = 0, brake = false } = {}) {
  // 动作只有 [转向, 速度]：空格是「松开油门」，不是旧的休息动作。
  return {
    type: "action",
    turn: clamp(turn, -1, 1),
    speed: brake ? 0 : clamp(speed, 0, 1),
  };
}

export function actionFromKeys(pressedKeys) {
  const left = pressedKeys.has("ArrowLeft");
  const right = pressedKeys.has("ArrowRight");
  const forward = pressedKeys.has("ArrowUp");
  const slow = pressedKeys.has("ArrowDown");
  const brake = pressedKeys.has("Space");

  return createActionMessage({
    turn: Number(right) - Number(left),
    speed: forward ? 1 : slow ? 0.3 : 0.65,
    brake,
  });
}

export class KeyboardControls {
  constructor(target = window) {
    this.target = target;
    this.pressedKeys = new Set();

    this.handleKeyDown = (event) => {
      if (!CONTROL_CODES.has(event.code) || isEditableTarget(event.target)) return;
      event.preventDefault();
      this.pressedKeys.add(event.code);
    };
    this.handleKeyUp = (event) => {
      if (!CONTROL_CODES.has(event.code)) return;
      if (!isEditableTarget(event.target)) event.preventDefault();
      this.pressedKeys.delete(event.code);
    };
    this.clear = () => this.pressedKeys.clear();

    target.addEventListener("keydown", this.handleKeyDown);
    target.addEventListener("keyup", this.handleKeyUp);
    target.addEventListener("blur", this.clear);
  }

  dispose() {
    this.target.removeEventListener("keydown", this.handleKeyDown);
    this.target.removeEventListener("keyup", this.handleKeyUp);
    this.target.removeEventListener("blur", this.clear);
    this.clear();
  }
}