import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import type { RoomDimensions } from '../utils/constructionEstimator';

interface Room3DPreviewProps {
  room: RoomDimensions;
}

export const Room3DPreview: React.FC<Room3DPreviewProps> = ({ room }) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [webglUnavailable, setWebglUnavailable] = useState(false);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const width = container.clientWidth || 380;
    const height = 224;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    } catch {
      setWebglUnavailable(true);
      return;
    }

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x08080c);

    const maxDim = Math.max(room.lengthM, room.widthM, room.heightM, 1);
    const scale = 3.2 / maxDim;
    const L = room.lengthM * scale;
    const H = room.heightM * scale;
    const W = room.widthM * scale;

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 100);
    camera.position.set(4.2, 3.2, 4.6);
    camera.lookAt(0, H * 0.35, 0);

    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    const grid = new THREE.GridHelper(8, 16, 0x2514ed, 0x1e1f2d);
    scene.add(grid);

    const boxGeom = new THREE.BoxGeometry(L, H, W);
    const boxMat = new THREE.MeshBasicMaterial({
      color: 0x2514ed,
      transparent: true,
      opacity: 0.12,
      side: THREE.DoubleSide,
    });
    const roomMesh = new THREE.Mesh(boxGeom, boxMat);
    roomMesh.position.y = H / 2;

    const edgesGeom = new THREE.EdgesGeometry(boxGeom);
    const edgesMat = new THREE.LineBasicMaterial({ color: 0xe7e8ef });
    const wire = new THREE.LineSegments(edgesGeom, edgesMat);
    roomMesh.add(wire);

    scene.add(roomMesh);

    let animId = 0;
    const animate = () => {
      animId = requestAnimationFrame(animate);
      roomMesh.rotation.y += 0.004;
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(animId);
      boxGeom.dispose();
      boxMat.dispose();
      edgesGeom.dispose();
      edgesMat.dispose();
      renderer.dispose();
      if (container.contains(renderer.domElement)) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [room.lengthM, room.widthM, room.heightM]);

  return (
    <div className="bg-obsidian border border-graphite-border rounded-sm p-3 font-mono text-xs">
      <div className="flex items-center justify-between text-[11px] text-violet-muted mb-2">
        <span className="uppercase tracking-wider text-chrome font-semibold">
          3D Room Volume Preview
        </span>
        <span>
          {room.lengthM.toFixed(2)}m × {room.widthM.toFixed(2)}m × {room.heightM.toFixed(2)}m
        </span>
      </div>
      {webglUnavailable ? (
        <div className="h-56 flex items-center justify-center text-violet-muted border border-graphite-border/60">
          WebGL preview unavailable (2D floor plan active)
        </div>
      ) : (
        <div
          ref={mountRef}
          className="h-56 w-full border border-graphite-border/60 rounded-sm overflow-hidden"
        />
      )}
    </div>
  );
};
