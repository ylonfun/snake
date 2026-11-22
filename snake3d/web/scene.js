import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

function applyTransform(object, position, quaternion) {
  object.position.fromArray(position);
  if (quaternion) {
    object.quaternion.set(quaternion[1], quaternion[2], quaternion[3], quaternion[0]);
  }
}

function removeStaleMeshes(group, meshes, seen) {
  for (const [key, mesh] of meshes) {
    if (!seen.has(key)) {
      group.remove(mesh);
      mesh.geometry.dispose();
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

export class SnakeScene {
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
    this.renderer.domElement.setAttribute('aria-label', '可交互的 Snake3D 三维画布');
    this.container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.freeCamera, this.renderer.domElement);
    this.controls.target.set(0, 0, 0);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 2;
    this.controls.maxDistance = 90;
    this.controls.update();

    this.snakeGroup = new THREE.Group();
    this.obstacleGroup = new THREE.Group();
    this.scene.add(this.obstacleGroup, this.snakeGroup);
    this.snakeMeshes = new Map();
    this.obstacleMeshes = new Map();
    this.preyMesh = null;
    this.nestMesh = null;

    this.headMaterial = new THREE.MeshStandardMaterial({
      color: 0xb8ef68,
      roughness: 0.58,
      metalness: 0.04,
    });
    this.bodyMaterial = new THREE.MeshStandardMaterial({
      color: 0x4d9f62,
      roughness: 0.7,
    });
    this.preyMaterial = new THREE.MeshStandardMaterial({
      color: 0xffc857,
      emissive: 0x5b3600,
      emissiveIntensity: 0.45,
      roughness: 0.42,
    });
    this.mouseMaterial = new THREE.MeshStandardMaterial({
      color: 0x8b5a2b,
      roughness: 0.78,
    });
    this.nestMaterial = new THREE.MeshStandardMaterial({
      color: 0x6f4e37,
      transparent: true,
      opacity: 0.32,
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
    this._syncSnake(state.snake, config);
    this._syncPrey(state.prey);
    this._syncObstacles(state.obstacles);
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
    this.snakeMeshes.clear();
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

  _syncSnake(segments, config) {
    const seen = new Set();
    const signature = `${config.segment_length}:${config.segment_radius}`;
    segments.forEach((segment, index) => {
      let mesh = this.snakeMeshes.get(segment.name);
      if (!mesh) {
        mesh = new THREE.Mesh(
          segmentGeometry(config),
          index === 0 ? this.headMaterial : this.bodyMaterial,
        );
        mesh.userData.signature = signature;
        this.snakeMeshes.set(segment.name, mesh);
        this.snakeGroup.add(mesh);
      } else if (mesh.userData.signature !== signature) {
        mesh.geometry.dispose();
        mesh.geometry = segmentGeometry(config);
        mesh.userData.signature = signature;
      }
      mesh.material = index === 0 ? this.headMaterial : this.bodyMaterial;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      applyTransform(mesh, segment.position, segment.quaternion);
      seen.add(segment.name);
    });
    removeStaleMeshes(this.snakeGroup, this.snakeMeshes, seen);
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
    if (!this.nestMesh) {
      this.nestMesh = new THREE.Mesh(
        new THREE.CircleGeometry(prey.nest.radius, 48),
        this.nestMaterial,
      );
      this.nestMesh.userData.radius = prey.nest.radius;
      this.nestMesh.renderOrder = 1;
      this.scene.add(this.nestMesh);
    } else if (this.nestMesh.userData.radius !== prey.nest.radius) {
      this.nestMesh.geometry.dispose();
      this.nestMesh.geometry = new THREE.CircleGeometry(prey.nest.radius, 48);
      this.nestMesh.userData.radius = prey.nest.radius;
    }
    this.nestMesh.position.fromArray(prey.nest.position);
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
        const material = obstacle.name.startsWith('wall_') ? this.wallMaterial : this.obstacleMaterial;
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
    const head = this.state?.snake?.[0];
    if (!head) return;
    this.headCamera.position.fromArray(head.position);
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