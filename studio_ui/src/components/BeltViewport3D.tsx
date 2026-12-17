import React, { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type { BeltCompareResponse } from '../types';

interface Props {
  data: BeltCompareResponse | null;
  highlightPodId?: number | null;
}

export const BeltViewport3D: React.FC<Props> = ({ data, highlightPodId }) => {
  const mountRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const width = container.clientWidth || 720;
    const height = container.clientHeight || 460;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x050608);

    const camera = new THREE.PerspectiveCamera(40, width / height, 0.5, 1000);
    camera.position.set(0, 118, 155);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.target.set(0, 0, 0);

    scene.add(new THREE.AmbientLight(0xb0b8c4, 0.8));
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.1);
    keyLight.position.set(70, 130, 100);
    scene.add(keyLight);

    const gridHelper = new THREE.GridHelper(220, 22, 0x22262e, 0x13161b);
    gridHelper.position.y = -52;
    scene.add(gridHelper);

    if (data) {
      const zCenter = data.phantom.target.cz_mm;
      const to3D = (xMm: number, zMm: number, yElev = 0) =>
        new THREE.Vector3(xMm, zCenter - zMm, yElev);

      // Curved belt strap along skin contour
      const R = data.phantom.body_radius_mm;
      const arcPts: THREE.Vector3[] = [];
      for (let i = -36; i <= 36; i++) {
        const ang = (i / 36) * 0.92;
        arcPts.push(to3D(R * Math.sin(ang), R * (1 - Math.cos(ang)), 0));
      }
      const beltCurve = new THREE.CatmullRomCurve3(arcPts);
      scene.add(
        new THREE.Mesh(
          new THREE.TubeGeometry(beltCurve, 64, 2.0, 12, false),
          new THREE.MeshStandardMaterial({ color: 0x2c333d, roughness: 0.6, metalness: 0.35 })
        )
      );

      // Matte translucent torso shell
      const torsoGeo = new THREE.CylinderGeometry(R, R, 60, 48, 1, true, -0.82, 1.64);
      torsoGeo.rotateX(Math.PI / 2);
      const torsoMesh = new THREE.Mesh(
        torsoGeo,
        new THREE.MeshStandardMaterial({
          color: 0x181c22,
          transparent: true,
          opacity: 0.25,
          side: THREE.DoubleSide,
        })
      );
      torsoMesh.position.set(0, zCenter - R, 0);
      scene.add(torsoMesh);

      // Target organ silhouette
      const tgt = data.phantom.target;
      const outerGeo = new THREE.CylinderGeometry(tgt.outer_rx_mm, tgt.outer_rx_mm, 38, 40, 1, true);
      outerGeo.rotateX(Math.PI / 2);
      const outerMesh = new THREE.Mesh(
        outerGeo,
        new THREE.MeshStandardMaterial({
          color: 0xcc5a62,
          transparent: true,
          opacity: 0.28,
          side: THREE.DoubleSide,
        })
      );
      outerMesh.position.copy(to3D(tgt.cx_mm, tgt.cz_mm, 0));
      scene.add(outerMesh);

      // Imaging slice frame
      const { x_min, x_max, z_min, z_max } = data.grid_bounds_mm;
      scene.add(
        new THREE.LineLoop(
          new THREE.BufferGeometry().setFromPoints([
            to3D(x_min, z_min, 0),
            to3D(x_max, z_min, 0),
            to3D(x_max, z_max, 0),
            to3D(x_min, z_max, 0),
          ]),
          new THREE.LineBasicMaterial({ color: 0x2fb5a6, transparent: true, opacity: 0.65 })
        )
      );

      // Ribs / Gas occluders
      for (const occ of data.phantom.occluders) {
        const ribGeo = new THREE.CylinderGeometry(1, 1, 48, 24);
        ribGeo.scale(occ.rx_mm, 1, occ.rz_mm);
        ribGeo.rotateX(Math.PI / 2);
        const ribMesh = new THREE.Mesh(
          ribGeo,
          new THREE.MeshStandardMaterial({
            color: occ.kind === 'gas' ? 0xcfa14a : 0xcbd5e1,
            roughness: 0.45,
          })
        );
        ribMesh.position.copy(to3D(occ.cx_mm, occ.cz_mm, 0));
        scene.add(ribMesh);
      }

      // Scatterer point cloud preview
      const sc = data.phantom.preview_scatterers;
      const scPositions = new Float32Array(sc.x_mm.length * 3);
      for (let i = 0; i < sc.x_mm.length; i++) {
        const p = to3D(sc.x_mm[i], sc.z_mm[i], 0);
        scPositions[i * 3] = p.x;
        scPositions[i * 3 + 1] = p.y;
        scPositions[i * 3 + 2] = p.z;
      }
      const scGeo = new THREE.BufferGeometry();
      scGeo.setAttribute('position', new THREE.BufferAttribute(scPositions, 3));
      scene.add(
        new THREE.Points(
          scGeo,
          new THREE.PointsMaterial({ color: 0x6b7280, size: 1.2, transparent: true, opacity: 0.55 })
        )
      );

      // Belt Transducer Pods + Micro-Motor Actuators
      for (const pod of data.belt.pods) {
        const isHi = highlightPodId === pod.pod_spec.pod_id;
        const pos = to3D(pod.pose.cx_mm, pod.pose.cz_mm, 0);

        const podGroup = new THREE.Group();
        podGroup.position.copy(pos);
        podGroup.rotation.z = Math.atan2(-pod.pose.ux[1], pod.pose.ux[0]);

        podGroup.add(
          new THREE.Mesh(
            new THREE.BoxGeometry(Math.max(pod.pose.aperture_mm, 14), 5.0, 15),
            new THREE.MeshStandardMaterial({
              color: isHi ? 0x2fb5a6 : 0x94a3b8,
              metalness: 0.5,
              roughness: 0.35,
            })
          )
        );

        // Micro-motor actuator housing (Siemens orange indicator cap)
        const motorCap = new THREE.Mesh(
          new THREE.CylinderGeometry(2.8, 2.8, 4.0, 16),
          new THREE.MeshStandardMaterial({ color: 0xec661c, metalness: 0.4, roughness: 0.35 })
        );
        motorCap.position.y = 4.2;
        podGroup.add(motorCap);

        // Restrained acoustic sector cone
        const coneLen = 76;
        const coneGeo = new THREE.ConeGeometry(30, coneLen, 20, 1, true);
        coneGeo.translate(0, -coneLen / 2, 0);
        podGroup.add(
          new THREE.Mesh(
            coneGeo,
            new THREE.MeshBasicMaterial({
              color: isHi ? 0x2fb5a6 : 0x64748b,
              transparent: true,
              opacity: isHi ? 0.18 : 0.06,
              side: THREE.DoubleSide,
              depthWrite: false,
            })
          )
        );

        scene.add(podGroup);
      }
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
  }, [data, highlightPodId]);

  return (
    <div className="three-full">
      <div ref={mountRef} style={{ width: '100%', height: '100%' }} />
      <div className="three-caption">
        ORBIT: DRAG · ZOOM: SCROLL · ORANGE CAPS: MICRO-MOTOR ACTUATORS · TEAL FRAME: IMAGING PLANE
      </div>
    </div>
  );
};
