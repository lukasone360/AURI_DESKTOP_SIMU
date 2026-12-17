import React, { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type { Matrix3DResponse } from '../types';

interface Props {
  data: Matrix3DResponse | null;
}

export const MatrixViewport3D: React.FC<Props> = ({ data }) => {
  const mountRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const width = container.clientWidth || 720;
    const height = container.clientHeight || 460;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x050608);

    const camera = new THREE.PerspectiveCamera(40, width / height, 0.2, 600);
    camera.position.set(34, 22, 38);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.target.set(0, -18, 0);

    scene.add(new THREE.AmbientLight(0xb0b8c4, 0.85));
    const dl = new THREE.DirectionalLight(0xffffff, 1.1);
    dl.position.set(30, 50, 40);
    scene.add(dl);

    const grid = new THREE.GridHelper(50, 20, 0x22262e, 0x13161b);
    grid.position.y = -48;
    scene.add(grid);

    if (data) {
      const { elements_x_mm, elements_y_mm, width_mm, height_mm } = data.topology;

      const subMesh = new THREE.Mesh(
        new THREE.BoxGeometry(
          Math.max(data.topology.aperture_x_mm + 2, 6),
          1.2,
          Math.max(data.topology.aperture_y_mm + 2, 6)
        ),
        new THREE.MeshStandardMaterial({ color: 0x1e232b, metalness: 0.5, roughness: 0.4 })
      );
      subMesh.position.set(0, 0.9, 0);
      scene.add(subMesh);

      const elGeo = new THREE.BoxGeometry(
        Math.max(width_mm * 0.92, 0.22),
        0.55,
        Math.max(height_mm * 0.92, 0.22)
      );
      const elMat = new THREE.MeshStandardMaterial({
        color: 0xd1d5db,
        metalness: 0.45,
        roughness: 0.25,
      });
      const inst = new THREE.InstancedMesh(elGeo, elMat, elements_x_mm.length);
      const mat4 = new THREE.Matrix4();
      for (let i = 0; i < elements_x_mm.length; i++) {
        mat4.makeTranslation(elements_x_mm[i], 0, elements_y_mm[i]);
        inst.setMatrixAt(i, mat4);
      }
      inst.instanceMatrix.needsUpdate = true;
      scene.add(inst);

      const sc = data.scatterers_mm;
      const pos = new Float32Array(sc.x.length * 3);
      for (let i = 0; i < sc.x.length; i++) {
        pos[i * 3] = sc.x[i];
        pos[i * 3 + 1] = -sc.z[i];
        pos[i * 3 + 2] = sc.y[i];
      }
      const pGeo = new THREE.BufferGeometry();
      pGeo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      scene.add(
        new THREE.Points(
          pGeo,
          new THREE.PointsMaterial({ color: 0xec661c, size: 1.4, transparent: true, opacity: 0.9 })
        )
      );

      const { z_mm, oblique_pitch_deg, oblique_roll_deg } = data.slice_positions;
      const obPlane = new THREE.Mesh(
        new THREE.PlaneGeometry(28, 32),
        new THREE.MeshBasicMaterial({
          color: 0x2fb5a6,
          transparent: true,
          opacity: 0.14,
          side: THREE.DoubleSide,
          depthWrite: false,
        })
      );
      obPlane.position.set(0, -z_mm, 0);
      obPlane.rotation.x = THREE.MathUtils.degToRad(oblique_pitch_deg);
      obPlane.rotation.z = THREE.MathUtils.degToRad(oblique_roll_deg);
      scene.add(obPlane);

      const obBorder = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.PlaneGeometry(28, 32)),
        new THREE.LineBasicMaterial({ color: 0x2fb5a6 })
      );
      obBorder.position.copy(obPlane.position);
      obBorder.rotation.copy(obPlane.rotation);
      scene.add(obBorder);

      const cScan = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.PlaneGeometry(28, 28)),
        new THREE.LineBasicMaterial({ color: 0xcfa14a, transparent: true, opacity: 0.55 })
      );
      cScan.rotation.x = Math.PI / 2;
      cScan.position.set(0, -z_mm, 0);
      scene.add(cScan);
    }

    let frameId = 0;
    const animate = () => {
      frameId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    const handleResize = () => {
      if (!container) return;
      const w = container.clientWidth || 720;
      const h = container.clientHeight || 460;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener('resize', handleResize);

    return () => {
      cancelAnimationFrame(frameId);
      window.removeEventListener('resize', handleResize);
      controls.dispose();
      renderer.dispose();
    };
  }, [data]);

  return (
    <div className="three-full">
      <div ref={mountRef} style={{ width: '100%', height: '100%' }} />
      <div className="three-caption">
        PIEZO ELEMENTS (TOP) · TEAL: OBLIQUE DISSECTION PLANE · AMBER: C-SCAN DEPTH · ORANGE: 3D TARGETS
      </div>
    </div>
  );
};
