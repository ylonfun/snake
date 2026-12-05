import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

function applyTransform(object, position, quaternion) {
  object.position.fromArray(position);
  if (quaternion) {
    object.quaternion.set(quaternion[1], quaternion[2], quaternion[3], quaternion[0]);
  }
}

function disposeGeometries(object) {
  const geometries = new Set();
  object.traverse((child) => {
    if (child.geometry) geometries.add(child.geometry);
  });
  geometries.forEach((geometry) => geometry.dispose());
}

function removeStaleMeshes(group, meshes, seen) {
  for (const [key, mesh] of meshes) {
    if (!seen.has(key)) {
      group.remove(mesh);
      disposeGeometries(mesh);
      meshes.delete(key);
    }
  }
}

function segmentGeometry(config) {
  const radius = Math.max(0.001, config.segment_radius);
  const middleLength = Math.max(0.001, config.segment_length - 2 * radius);
  const geometry = new THREE.CapsuleGeometry(radius, middleLength, 5, 12);
  geometry.rotateX(Math.PI / 2);
  return geometry;
}

export class CatScene {
  constructor(container) {
    this.container = container;
    this._cameraMode = 'free';
    this._disposed = false;
    this._arenaSize = null;
    this.state = null;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0b1518);
    this.scene.fog = new THREE.Fog(0x0b1518, 42, 110);

    this.freeCamera = new THREE.PerspectiveCamera(52, 1, 0.05, 500);
    this.freeCamera.up.set(0, 0, 1);
    this.freeCamera.position.set(13, -18, 14);
    this.freeCamera.lookAt(0, 0, 0);

    this.headCamera = new THREE.PerspectiveCamera(76, 1, 0.04, 500);
    this.headCamera.up.set(0, 0, 1);
    this.headAlignment = new THREE.Quaternion().setFromAxisAngle(
      new THREE.Vector3(0, 1, 0),
      Math.PI,
    );

    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.domElement.setAttribute('aria-label', '可交互的猫抓老鼠三维画布');
    this.container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.freeCamera, this.renderer.domElement);
    this.controls.target.set(0, 0, 0);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 2;
    this.controls.maxDistance = 90;
    this.controls.update();

    this.catGroup = new THREE.Group();
    this.obstacleGroup = new THREE.Group();
    this.scene.add(this.obstacleGroup, this.catGroup);
    this.catMeshes = new Map();
    this.obstacleMeshes = new Map();
    this.preyMesh = null;
    this.nestMesh = null;

    // 配色与 MuJoCo 模型一致：橘猫、灰鼠、稻草色巢穴。
    this.headMaterial = new THREE.MeshStandardMaterial({
      color: 0xffb35c,
      roughness: 0.58,
      metalness: 0.04,
    });
    this.bodyMaterial = new THREE.MeshStandardMaterial({
      color: 0xf08a1d,
      roughness: 0.7,
    });
    this.preyMaterial = new THREE.MeshStandardMaterial({
      color: 0xffc857,
      emissive: 0x5b3600,
      emissiveIntensity: 0.45,
      roughness: 0.42,
    });
    this.mouseMaterial = new THREE.MeshStandardMaterial({
      color: 0xaeb7bd,
      roughness: 0.82,
    });
    this.nestMaterial = new THREE.MeshStandardMaterial({
      color: 0xe2c58f,
      transparent: true,
      opacity: 0.22,
      depthWrite: false,
      side: THREE.DoubleSide,
      roughness: 0.9,
    });
    this.wallMaterial = new THREE.MeshStandardMaterial({
      color: 0x53635e,
      roughness: 0.9,
    });
    this.obstacleMaterial = new THREE.MeshStandardMaterial({
      color: 0x8c795d,
      roughness: 0.88,
    });
    // 巢穴围墙：只挡猫、不挡鼠，用浅色和普通障碍区分。
    this.nestWallMaterial = new THREE.MeshStandardMaterial({
      color: 0xd8b878,
      roughness: 0.85,
    });
    // 猫的扇形视野（半透明）：看得见老鼠时变亮，直观展示「视角受限」。
    this.fovGroup = new THREE.Group();
    this.fovMaterial = new THREE.MeshBasicMaterial({
      color: 0xa9bccb,
      transparent: true,
      opacity: 0.06,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.fovMesh = new THREE.Mesh(new THREE.BufferGeometry(), this.fovMaterial);
    this.fovEdge = new THREE.LineLoop(
      new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({ color: 0xa9bccb, transparent: true, opacity: 0.5 }),
    );
    this.fovGroup.add(this.fovMesh, this.fovEdge);
    this.fovGroup.position.z = 0.012;
    this.fovGroup.userData.signature = '';
    this.fovGroup.visible = false;
    this.scene.add(this.fovGroup);

    // 鼠的视野扇形（270°，正后方留一个缺口 = 盲区）：看得见猫时描边变琥珀色，
    // 观众能直接看到「猫绕到了背后，鼠没发觉」。没有扇形覆盖的那一角就是盲区。
    this.mouseViewGroup = new THREE.Group();
    this.mouseViewMaterial = new THREE.MeshBasicMaterial({
      color: 0x9fb3c4,
      transparent: true,
      opacity: 0.05,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.mouseViewMesh = new THREE.Mesh(new THREE.BufferGeometry(), this.mouseViewMaterial);
    this.mouseViewEdge = new THREE.LineLoop(
      new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({ color: 0x9fb3c4, transparent: true, opacity: 0.45 }),
    );
    this.mouseViewGroup.add(this.mouseViewMesh, this.mouseViewEdge);
    this.mouseViewGroup.position.z = 0.011;
    this.mouseViewGroup.userData.signature = '';
    this.mouseViewGroup.visible = false;
    this.scene.add(this.mouseViewGroup);
    this.ground = new THREE.Mesh(
      new THREE.PlaneGeometry(40, 40),
      new THREE.MeshStandardMaterial({ color: 0x20332d, roughness: 1 }),
    );
    this.ground.position.z = -0.035;
    this.ground.receiveShadow = true;
    this.scene.add(this.ground);
    this.grid = null;

    const hemisphere = new THREE.HemisphereLight(0xd7eee7, 0x17211c, 1.7);
    hemisphere.position.set(0, 0, 1);
    this.scene.add(hemisphere);

    const sunlight = new THREE.DirectionalLight(0xfff2d4, 2.4);
    sunlight.position.set(10, -14, 22);
    sunlight.castShadow = true;
    sunlight.shadow.mapSize.set(2048, 2048);
    sunlight.shadow.camera.left = -30;
    sunlight.shadow.camera.right = 30;
    sunlight.shadow.camera.top = 30;
    sunlight.shadow.camera.bottom = -30;
    sunlight.shadow.camera.near = 1;
    sunlight.shadow.camera.far = 70;
    this.scene.add(sunlight);

    const fill = new THREE.DirectionalLight(0x8cb8ce, 0.55);
    fill.position.set(-12, 8, 10);
    this.scene.add(fill);

    this._resizeHandler = () => this.resize();
    window.addEventListener('resize', this._resizeHandler);
    this.resize();

    this._animate = () => {
      if (this._disposed) return;
      this._animationId = requestAnimationFrame(this._animate);
      if (this._cameraMode === 'free') this.controls.update();
      const camera = this._cameraMode === 'free' ? this.freeCamera : this.headCamera;
      this.renderer.render(this.scene, camera);
    };
    this._animate();
  }

  get cameraMode() {
    return this._cameraMode;
  }

  update(state) {
    this.state = state;
    const config = state.config;
    this._updateArena(config.arena_half_size);
    this._syncCat(state.cat, config);
    this._syncPrey(state.prey);
    this._syncObstacles(state.obstacles);
    this._syncFov(state);
    this._syncMouseView(state);
    this._updateHeadCamera();
  }

  toggleCamera() {
    this.setCameraMode(this._cameraMode === 'free' ? 'head' : 'free');
    return this._cameraMode;
  }

  setCameraMode(mode) {
    if (mode !== 'free' && mode !== 'head') {
      throw new RangeError(`未知相机模式: ${mode}`);
    }
    this._cameraMode = mode;
    this.controls.enabled = mode === 'free';
    if (mode === 'head') this._updateHeadCamera();
  }

  updateCamera(dtSeconds, pressedKeys) {
    if (this._cameraMode === 'head') {
      this._updateHeadCamera();
      return;
    }

    const hasKey = (...keys) => keys.some((key) => pressedKeys.has(key));
    const forwardAmount = Number(hasKey('KeyW', 'w', 'W')) - Number(hasKey('KeyS', 's', 'S'));
    const rightAmount = Number(hasKey('KeyD', 'd', 'D')) - Number(hasKey('KeyA', 'a', 'A'));
    const upAmount = Number(hasKey('KeyE', 'e', 'E')) - Number(hasKey('KeyQ', 'q', 'Q'));
    if (!forwardAmount && !rightAmount && !upAmount) return;

    const forward = this.controls.target.clone().sub(this.freeCamera.position);
    forward.z = 0;
    if (forward.lengthSq() < 1e-8) forward.set(0, 1, 0);
    forward.normalize();
    const right = new THREE.Vector3().crossVectors(forward, this.freeCamera.up).normalize();
    const movement = new THREE.Vector3()
      .addScaledVector(forward, forwardAmount)
      .addScaledVector(right, rightAmount)
      .addScaledVector(this.freeCamera.up, upAmount);

    if (movement.lengthSq() > 0) {
      movement.normalize().multiplyScalar(8 * Math.max(0, dtSeconds));
      this.freeCamera.position.add(movement);
      this.controls.target.add(movement);
      this.controls.update();
    }
  }

  resize() {
    const width = Math.max(1, this.container.clientWidth);
    const height = Math.max(1, this.container.clientHeight);
    this.freeCamera.aspect = width / height;
    this.headCamera.aspect = width / height;
    this.freeCamera.updateProjectionMatrix();
    this.headCamera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    cancelAnimationFrame(this._animationId);
    window.removeEventListener('resize', this._resizeHandler);
    this.controls.dispose();

    const geometries = new Set();
    const materials = new Set();
    this.scene.traverse((object) => {
      if (object.geometry) geometries.add(object.geometry);
      if (object.material) {
        const objectMaterials = Array.isArray(object.material) ? object.material : [object.material];
        objectMaterials.forEach((material) => materials.add(material));
      }
    });
    geometries.forEach((geometry) => geometry.dispose());
    materials.forEach((material) => material.dispose());
    this.catMeshes.clear();
    this.obstacleMeshes.clear();
    this.renderer.dispose();
    this.renderer.domElement.remove();
    this.state = null;
  }

  _updateArena(halfSize) {
    if (this._arenaSize === halfSize) return;
    this._arenaSize = halfSize;
    const size = halfSize * 2;
    this.ground.geometry.dispose();
    this.ground.geometry = new THREE.PlaneGeometry(size, size);

    if (this.grid) {
      this.scene.remove(this.grid);
      this.grid.geometry.dispose();
      this.grid.material.dispose();
    }
    this.grid = new THREE.GridHelper(size, 24, 0x658276, 0x354a40);
    this.grid.rotation.x = Math.PI / 2;
    this.grid.position.z = -0.02;
    this.grid.material.transparent = true;
    this.grid.material.opacity = 0.42;
    this.scene.add(this.grid);
  }

  _syncCat(segments, config) {
    const bodyModel = config.body_model || 'chain';
    const seen = new Set();
    const signature = `${bodyModel}:${config.segment_length}:${config.segment_radius}`;
    const displayedSegments = bodyModel === 'cat' ? segments.slice(0, 1) : segments;
    displayedSegments.forEach((segment, index) => {
      let object = this.catMeshes.get(segment.name);
      if (object && (
        object.userData.signature !== signature || object.userData.bodyModel !== bodyModel
      )) {
        this.catGroup.remove(object);
        disposeGeometries(object);
        this.catMeshes.delete(segment.name);
        object = null;
      }
      if (!object) {
        object = bodyModel === 'cat'
          ? this._compactCat(config)
          : new THREE.Mesh(
            segmentGeometry(config),
            index === 0 ? this.headMaterial : this.bodyMaterial,
          );
        object.userData.signature = signature;
        object.userData.bodyModel = bodyModel;
        this.catMeshes.set(segment.name, object);
        this.catGroup.add(object);
      }
      if (bodyModel === 'chain') {
        object.material = index === 0 ? this.headMaterial : this.bodyMaterial;
        object.castShadow = true;
        object.receiveShadow = true;
      }
      applyTransform(object, segment.position, segment.quaternion);
      seen.add(segment.name);
    });
    removeStaleMeshes(this.catGroup, this.catMeshes, seen);
  }

  _compactCat(config) {
    const radius = Math.max(0.001, config.segment_radius);
    const length = Math.max(2 * radius, config.segment_length);
    const middleLength = Math.max(0.001, length - 2 * radius);
    const group = new THREE.Group();
    const addPart = (geometry, material, position = [0, 0, 0]) => {
      const mesh = new THREE.Mesh(geometry, material);
      mesh.position.fromArray(position);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      group.add(mesh);
      return mesh;
    };

    const bodyGeometry = new THREE.CapsuleGeometry(radius, middleLength, 5, 12);
    bodyGeometry.rotateZ(-Math.PI / 2);
    addPart(bodyGeometry, this.bodyMaterial);

    const headX = length * 0.42;
    addPart(
      new THREE.SphereGeometry(radius * 0.92, 20, 14),
      this.headMaterial,
      [headX, 0, radius * 0.28],
    );

    const earGeometry = new THREE.ConeGeometry(radius * 0.38, radius * 0.85, 4);
    earGeometry.rotateX(Math.PI / 2);
    for (const side of [-1, 1]) {
      addPart(
        earGeometry,
        this.headMaterial,
        [headX - radius * 0.10, side * radius * 0.50, radius * 0.95],
      );
    }

    const legGeometry = new THREE.CapsuleGeometry(radius * 0.24, radius * 0.72, 4, 8);
    legGeometry.rotateX(Math.PI / 2);
    for (const legX of [-length * 0.24, length * 0.24]) {
      for (const side of [-1, 1]) {
        addPart(
          legGeometry,
          this.bodyMaterial,
          [legX, side * radius * 0.72, -radius * 0.75],
        );
      }
    }

    const tailCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-length * 0.43, 0, 0),
      new THREE.Vector3(-length * 0.60, radius * 0.15, radius * 0.25),
      new THREE.Vector3(-length * 0.72, radius * 0.35, radius * 0.90),
      new THREE.Vector3(-length * 0.65, radius * 0.55, radius * 1.35),
    ]);
    addPart(new THREE.TubeGeometry(tailCurve, 16, radius * 0.22, 8, false), this.bodyMaterial);
    return group;
  }

  _syncPrey(prey) {
    const kind = prey.kind || 'apple';
    if (!this.preyMesh) {
      this.preyMesh = new THREE.Mesh(new THREE.SphereGeometry(prey.radius, 24, 16), this.preyMaterial);
      this.preyMesh.castShadow = true;
      this.preyMesh.userData.radius = prey.radius;
      this.scene.add(this.preyMesh);
    } else if (this.preyMesh.userData.radius !== prey.radius) {
      this.preyMesh.geometry.dispose();
      this.preyMesh.geometry = new THREE.SphereGeometry(prey.radius, 24, 16);
      this.preyMesh.userData.radius = prey.radius;
    }
    this.preyMesh.material = kind === 'mouse' ? this.mouseMaterial : this.preyMaterial;
    this.preyMesh.scale.set(
      kind === 'mouse' ? 1.2 : 1,
      kind === 'mouse' ? 0.9 : 1,
      kind === 'mouse' ? 0.65 : 1,
    );
    this.preyMesh.userData.kind = kind;
    this.preyMesh.userData.state = prey.state ?? null;
    this.preyMesh.position.fromArray(prey.position);

    if (!prey.nest) {
      if (this.nestMesh) {
        this.scene.remove(this.nestMesh);
        this.nestMesh.geometry.dispose();
        this.nestMesh = null;
      }
      return;
    }
    const shape = prey.nest.shape === 'box' ? 'box' : 'circle';
    const halfSize = prey.nest.half_size ?? [1.2, 0.8];
    const nestSignature = `${shape}:${prey.nest.radius}:${halfSize[0]}:${halfSize[1]}`;
    if (!this.nestMesh) {
      this.nestMesh = new THREE.Mesh(this._nestGeometry(shape, prey.nest, halfSize), this.nestMaterial);
      this.nestMesh.userData.signature = nestSignature;
      this.nestMesh.renderOrder = 1;
      this.scene.add(this.nestMesh);
    } else if (this.nestMesh.userData.signature !== nestSignature) {
      this.nestMesh.geometry.dispose();
      this.nestMesh.geometry = this._nestGeometry(shape, prey.nest, halfSize);
      this.nestMesh.userData.signature = nestSignature;
    }
    this.nestMesh.position.fromArray(prey.nest.position);
  }

  // 巢穴底面：圆形或方形（配置可切换），围墙本身在 obstacles 里按盒子画。
  _nestGeometry(shape, nest, halfSize) {
    if (shape === 'box') {
      return new THREE.PlaneGeometry(2 * halfSize[0], 2 * halfSize[1]);
    }
    return new THREE.CircleGeometry(nest.radius, 48);
  }

  // 猫的扇形视野：圆心在猫头，朝猫头方向张开 fovDeg，半径 viewRange。
  // 猫头位置由服务端给出（state.head，与捕获/视野判定同源）；旧快照没有这个字段时
  // 退回到第一节身体的中心。
  _syncFov(state) {
    const config = state.config ?? {};
    const head = Array.isArray(state.head) ? state.head : state.cat?.[0]?.position;
    const show = state.prey?.kind === 'mouse'
      && Array.isArray(head)
      && typeof state.head_yaw === 'number'
      && Number.isFinite(state.head_yaw);
    this.fovGroup.visible = Boolean(show);
    if (!show) return;

    const range = Math.max(0.1, Number(config.view_range) || 8);
    const fov = THREE.MathUtils.degToRad(
      Math.min(360, Math.max(1, Number(config.fov_deg) || 120)),
    );
    const signature = `${fov.toFixed(4)}:${range.toFixed(3)}`;
    if (this.fovGroup.userData.signature !== signature) {
      this.fovMesh.geometry.dispose();
      this.fovMesh.geometry = new THREE.CircleGeometry(range, 48, -fov / 2, fov);
      const points = [new THREE.Vector3(0, 0, 0)];
      for (let index = 0; index <= 48; index += 1) {
        const angle = -fov / 2 + (fov * index) / 48;
        points.push(new THREE.Vector3(Math.cos(angle) * range, Math.sin(angle) * range, 0));
      }
      this.fovEdge.geometry.dispose();
      this.fovEdge.geometry = new THREE.BufferGeometry().setFromPoints(points);
      this.fovGroup.userData.signature = signature;
    }
    this.fovGroup.position.set(head[0], head[1], 0.012);
    this.fovGroup.rotation.set(0, 0, state.head_yaw);

    // 老鼠在扇形里且没被墙挡住 → 亮青色；否则暗灰。
    const seesPrey = state.info?.prey_visible === true;
    const colour = seesPrey ? 0x5fe3b4 : 0xa9bccb;
    this.fovMaterial.color.setHex(colour);
    this.fovMaterial.opacity = seesPrey ? 0.17 : 0.06;
    this.fovEdge.material.color.setHex(colour);
    this.fovEdge.material.opacity = seesPrey ? 0.85 : 0.5;
  }

  // 鼠的视野：圆心在老鼠，朝鼠的朝向张开 mouseFovDeg（270°），半径 mouseViewRange。
  // 朝向与「看得见猫」都由服务端算好（和判定规则用的是同一个值），前端只负责画。
  _syncMouseView(state) {
    const config = state.config ?? {};
    const prey = state.prey ?? {};
    const position = prey.position;
    const show = prey.kind === 'mouse'
      && Array.isArray(position)
      && typeof prey.heading === 'number'
      && Number.isFinite(prey.heading);
    this.mouseViewGroup.visible = Boolean(show);
    if (!show) return;

    const range = Math.max(0.1, Number(config.mouse_view_range) || 6);
    const fov = THREE.MathUtils.degToRad(
      Math.min(360, Math.max(1, Number(config.mouse_fov_deg) || 270)),
    );
    const signature = `${fov.toFixed(4)}:${range.toFixed(3)}`;
    if (this.mouseViewGroup.userData.signature !== signature) {
      const segments = 64;
      this.mouseViewMesh.geometry.dispose();
      this.mouseViewMesh.geometry = new THREE.CircleGeometry(range, segments, -fov / 2, fov);
      const points = [new THREE.Vector3(0, 0, 0)];
      for (let index = 0; index <= segments; index += 1) {
        const angle = -fov / 2 + (fov * index) / segments;
        points.push(new THREE.Vector3(Math.cos(angle) * range, Math.sin(angle) * range, 0));
      }
      this.mouseViewEdge.geometry.dispose();
      this.mouseViewEdge.geometry = new THREE.BufferGeometry().setFromPoints(points);
      this.mouseViewGroup.userData.signature = signature;
    }
    this.mouseViewGroup.position.set(position[0], position[1], 0.011);
    this.mouseViewGroup.rotation.set(0, 0, prey.heading);

    const seesCat = prey.sees_cat === true;
    const colour = seesCat ? 0xf2a23a : 0x9fb3c4;
    this.mouseViewMaterial.color.setHex(colour);
    this.mouseViewMaterial.opacity = seesCat ? 0.15 : 0.05;
    this.mouseViewEdge.material.color.setHex(colour);
    this.mouseViewEdge.material.opacity = seesCat ? 0.9 : 0.45;
  }

  _syncObstacles(obstacles) {
    const seen = new Set();
    obstacles.forEach((obstacle) => {
      if (obstacle.type !== 'box' && obstacle.type !== 'cylinder') return;
      const signature = `${obstacle.type}:${obstacle.size.join(':')}`;
      let mesh = this.obstacleMeshes.get(obstacle.name);
      if (mesh && mesh.userData.signature !== signature) {
        this.obstacleGroup.remove(mesh);
        mesh.geometry.dispose();
        this.obstacleMeshes.delete(obstacle.name);
        mesh = null;
      }
      if (!mesh) {
        let geometry;
        if (obstacle.type === 'box') {
          geometry = new THREE.BoxGeometry(
            obstacle.size[0] * 2,
            obstacle.size[1] * 2,
            obstacle.size[2] * 2,
          );
        } else {
          geometry = new THREE.CylinderGeometry(
            obstacle.size[0],
            obstacle.size[0],
            obstacle.size[1] * 2,
            28,
          );
          geometry.rotateX(Math.PI / 2);
        }
        const material = obstacle.name.startsWith('nest_wall_')
          ? this.nestWallMaterial
          : (obstacle.name.startsWith('wall_') ? this.wallMaterial : this.obstacleMaterial);
        mesh = new THREE.Mesh(geometry, material);
        mesh.userData.signature = signature;
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        this.obstacleMeshes.set(obstacle.name, mesh);
        this.obstacleGroup.add(mesh);
      }
      applyTransform(mesh, obstacle.position, obstacle.quaternion);
      seen.add(obstacle.name);
    });
    removeStaleMeshes(this.obstacleGroup, this.obstacleMeshes, seen);
  }

  _updateHeadCamera() {
    const head = this.state?.cat?.[0];
    if (!head) return;
    const origin = Array.isArray(this.state.head) ? this.state.head : head.position;
    this.headCamera.position.fromArray(origin);
    this.headCamera.position.z += Math.max(0.08, this.state.config.segment_radius * 0.65);
    const orientation = new THREE.Quaternion(
      head.quaternion[1],
      head.quaternion[2],
      head.quaternion[3],
      head.quaternion[0],
    );
    this.headCamera.quaternion.copy(orientation).multiply(this.headAlignment);
  }
}