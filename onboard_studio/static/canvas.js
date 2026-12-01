/* Touch + Mouse interactive 2D map canvas (Live Nav + Mission Replay, 100% offline) */

function buildCostmapOffscreen(cm) {
  if (!cm || !cm.rle || !cm.width || !cm.height) return null;
  const w = cm.width, h = cm.height;
  const off = document.createElement("canvas");
  off.width = w;
  off.height = h;
  const octx = off.getContext("2d");
  const img = octx.createImageData(w, h);
  const data = img.data;
  const rle = cm.rle;
  let idx = 0;
  for (let i = 0; i < rle.length; i += 2) {
    const val = rle[i];
    const count = rle[i + 1];
    let r = 0, g = 0, b = 0, a = 0;
    if (val === 0) {
      r = 16; g = 185; b = 129; a = 78;
    } else if (val >= 50) {
      r = 225; g = 29; b = 72; a = 215;
    }
    for (let c = 0; c < count; c++) {
      const gx = idx % w;
      const gy = Math.floor(idx / w);
      const py = (h - 1 - gy) * w + gx;
      const p4 = py * 4;
      data[p4] = r; data[p4 + 1] = g; data[p4 + 2] = b; data[p4 + 3] = a;
      idx++;
    }
  }
  octx.putImageData(img, 0, 0);
  return { canvas: off, ...cm };
}

function drawGridAndCostmap(ctx, W, H, view, offObj, showCostmap) {
  const spanY = view.spanY;
  const spanX = spanY * (W / Math.max(1, H));
  const xMin = view.cx - spanX / 2;
  const xMax = view.cx + spanX / 2;
  const yMin = view.cy - spanY / 2;
  const yMax = view.cy + spanY / 2;
  const w2c = (wx, wy) => [
    ((wx - xMin) / (xMax - xMin)) * W,
    H - ((wy - yMin) / (yMax - yMin)) * H,
  ];
  const c2w = (cx, cy) => [
    xMin + (cx / Math.max(1, W)) * (xMax - xMin),
    yMin + ((H - cy) / Math.max(1, H)) * (yMax - yMin),
  ];

  ctx.fillStyle = "#060a12";
  ctx.fillRect(0, 0, W, H);

  ctx.strokeStyle = "rgba(148, 163, 184, 0.11)";
  ctx.lineWidth = 1;
  const step = spanY > 22 ? 2.0 : 1.0;
  for (let x = Math.ceil(xMin / step) * step; x <= xMax; x += step) {
    const [cx] = w2c(x, yMin);
    ctx.beginPath(); ctx.moveTo(cx, 0); ctx.lineTo(cx, H); ctx.stroke();
  }
  for (let y = Math.ceil(yMin / step) * step; y <= yMax; y += step) {
    const [, cy] = w2c(xMin, y);
    ctx.beginPath(); ctx.moveTo(0, cy); ctx.lineTo(W, cy); ctx.stroke();
  }

  if (showCostmap && offObj && offObj.canvas) {
    const mw = offObj.width * offObj.resolution;
    const mh = offObj.height * offObj.resolution;
    const [dx0, dyTop] = w2c(offObj.origin_x, offObj.origin_y + mh);
    const [dx1, dyBot] = w2c(offObj.origin_x + mw, offObj.origin_y);
    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(offObj.canvas, dx0, dyTop, dx1 - dx0, dyBot - dyTop);
    ctx.restore();
  }

  return { w2c, c2w, xMin, xMax, yMin, yMax };
}

function drawPolyline(ctx, w2c, pts, color, width, dashed = false) {
  if (!pts || pts.length < 2) return;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  if (dashed) ctx.setLineDash([6, 4]);
  ctx.beginPath();
  for (let i = 0; i < pts.length; i++) {
    const [cx, cy] = w2c(pts[i][0], pts[i][1]);
    if (i === 0) ctx.moveTo(cx, cy);
    else ctx.lineTo(cx, cy);
  }
  ctx.stroke();
  ctx.restore();
}

function _roundRectPath(ctx, x, y, w, h, r) {
  const rad = Math.min(r, w * 0.5, h * 0.5);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.lineTo(x + w - rad, y);
  ctx.arcTo(x + w, y, x + w, y + rad, rad);
  ctx.lineTo(x + w, y + h - rad);
  ctx.arcTo(x + w, y + h, x + w - rad, y + h, rad);
  ctx.lineTo(x + rad, y + h);
  ctx.arcTo(x, y + h, x, y + h - rad, rad);
  ctx.lineTo(x, y + rad);
  ctx.arcTo(x, y, x + rad, y, rad);
  ctx.closePath();
}

function drawRobotIcon(ctx, w2c, pose, v, clr) {
  if (!pose) return;
  const [rx, ry] = w2c(pose[0], pose[1]);
  const [rx1, ry1] = w2c(pose[0] + 1.0, pose[1]);
  const pxPerM = Math.max(8, Math.hypot(rx1 - rx, ry1 - ry));
  const yaw = pose[3] || 0;

  // Real Unitree Go2 standing footprint: 0.70m (L) x 0.31m (W) from go2_description
  const halfL = 0.35 * pxPerM;
  const halfW = 0.155 * pxPerM;
  const cornerR = Math.max(2, 0.06 * pxPerM);
  const footX = 0.1934 * pxPerM;
  const footY = 0.142 * pxPerM;
  const footR = Math.max(1.5, 0.032 * pxPerM);

  const edgeColor =
    clr < 0.24 ? "#f43f5e" : clr < 0.35 ? "#f59e0b" : "#10b981";
  const fillColor =
    clr < 0.24 ? "rgba(244,63,94,0.28)" : "rgba(56,189,248,0.24)";

  ctx.save();
  ctx.translate(rx, ry);
  ctx.rotate(-yaw);

  // True 1:1 physical chassis rectangle (0.70m x 0.31m)
  _roundRectPath(ctx, -halfL, -halfW, halfL * 2, halfW * 2, cornerR);
  ctx.fillStyle = fillColor;
  ctx.fill();
  ctx.strokeStyle = edgeColor;
  ctx.lineWidth = 2;
  ctx.stroke();

  // Four actual hip/foot positions (+-0.1934m, +-0.142m)
  ctx.fillStyle = "rgba(226,232,240,0.85)";
  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      ctx.beginPath();
      ctx.arc(sx * footX, sy * footY, footR, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Front sensor bar (~+0.33m chin LiDAR / RealSense)
  const headX = Math.min(halfL - 1, 0.325 * pxPerM);
  ctx.strokeStyle = "#facc15";
  ctx.lineWidth = Math.max(1.5, 0.025 * pxPerM);
  ctx.beginPath();
  ctx.moveTo(headX, -halfW * 0.55);
  ctx.lineTo(headX, halfW * 0.55);
  ctx.stroke();

  // Forward heading pointer scaled proportionally inside/along the real body
  const tipX = Math.max(8, halfL * 0.85);
  const tailX = -Math.max(4, halfL * 0.45);
  const wingY = Math.max(3.5, halfW * 0.62);
  ctx.fillStyle = "#38bdf8";
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(tipX, 0);
  ctx.lineTo(tailX, -wingY);
  ctx.lineTo(tailX * 0.35, 0);
  ctx.lineTo(tailX, wingY);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  ctx.restore();

  const labelOffset = Math.max(14, halfW + 8);
  ctx.fillStyle = "#e2e8f0";
  ctx.font = "bold 11px ui-monospace, monospace";
  ctx.fillText(`Go2 ${(v || 0).toFixed(2)}m/s`, rx + labelOffset, ry - 10);
}

function drawGoalMarker(ctx, w2c, gx, gy, yaw, opts = {}) {
  const [cx, cy] = w2c(gx, gy);
  const color = opts.color || "#f43f5e";
  const label = opts.label || "目标";
  const isPreview = !!opts.preview;

  ctx.save();
  if (yaw !== null && yaw !== undefined && Number.isFinite(yaw)) {
    const len = isPreview ? 46 : 34;
    const head = isPreview ? 11 : 9;
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(-yaw);
    if (isPreview) {
      ctx.beginPath();
      ctx.arc(0, 0, 22, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(250, 204, 21, 0.55)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = isPreview ? 3.5 : 3;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(len, 0);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(len + 3, 0);
    ctx.lineTo(len - head, -head * 0.62);
    ctx.lineTo(len - head, head * 0.62);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(cx, cy, isPreview ? 8 : 7, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 2;
  ctx.stroke();

  const degTxt =
    yaw !== null && yaw !== undefined && Number.isFinite(yaw)
      ? ` ${Math.round((yaw * 180) / Math.PI)}°`
      : "";
  ctx.fillStyle = "#ffffff";
  ctx.font = "bold 12px sans-serif";
  ctx.fillText(`${label}${degTxt}`, cx + 11, cy - 8);
  ctx.restore();
}

function attachInteractiveCanvas(canvas, view, callbacks) {
  const pointers = new Map();
  let dragStart = null;
  let aimActive = false;
  let aimYaw = null;
  let movedDist = 0;
  let pinchStartDist = 0;
  let pinchStartSpan = 12;
  let pinchStartMid = null;
  let pinchStartView = null;

  function resize() {
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(10, Math.floor(rect.width * dpr));
    const h = Math.max(10, Math.floor(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
      callbacks.onRedraw();
    }
  }
  window.addEventListener("resize", resize);
  setTimeout(resize, 60);

  function toCanvasXY(clientX, clientY) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / Math.max(1, rect.width);
    const scaleY = canvas.height / Math.max(1, rect.height);
    return [(clientX - rect.left) * scaleX, (clientY - rect.top) * scaleY];
  }

  function screenToWorld(cx, cy) {
    const W = canvas.width, H = canvas.height;
    const spanY = view.spanY;
    const spanX = spanY * (W / Math.max(1, H));
    const xMin = view.cx - spanX / 2;
    const yMin = view.cy - spanY / 2;
    return [xMin + (cx / Math.max(1, W)) * spanX, yMin + ((H - cy) / Math.max(1, H)) * spanY];
  }

  function clearAim() {
    if (aimActive || aimYaw !== null) {
      aimActive = false;
      aimYaw = null;
      if (callbacks.onAimChange) callbacks.onAimChange(null);
    }
  }

  canvas.addEventListener("contextmenu", (e) => e.preventDefault());

  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const factor = e.deltaY > 0 ? 1.15 : 0.87;
    view.spanY = Math.max(3.0, Math.min(45.0, view.spanY * factor));
    callbacks.onRedraw();
  }, { passive: false });

  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    const pt = toCanvasXY(e.clientX, e.clientY);
    pointers.set(e.pointerId, { x: pt[0], y: pt[1], button: e.button });
    if (pointers.size === 1) {
      const [wx0, wy0] = screenToWorld(pt[0], pt[1]);
      dragStart = { x: pt[0], y: pt[1], cx: view.cx, cy: view.cy, button: e.button, wx0, wy0 };
      movedDist = 0;
      clearAim();
    } else if (pointers.size === 2) {
      clearAim();
      const arr = Array.from(pointers.values());
      pinchStartDist = Math.hypot(arr[1].x - arr[0].x, arr[1].y - arr[0].y);
      pinchStartSpan = view.spanY;
      pinchStartMid = [(arr[0].x + arr[1].x) * 0.5, (arr[0].y + arr[1].y) * 0.5];
      pinchStartView = { cx: view.cx, cy: view.cy };
      dragStart = null;
      callbacks.onRedraw();
    }
  });

  canvas.addEventListener("pointermove", (e) => {
    const pt = toCanvasXY(e.clientX, e.clientY);
    if (callbacks.onHover) {
      const [wx, wy] = screenToWorld(pt[0], pt[1]);
      callbacks.onHover(wx, wy);
    }
    if (!pointers.has(e.pointerId)) return;
    pointers.set(e.pointerId, { x: pt[0], y: pt[1], button: pointers.get(e.pointerId).button });

    if (pointers.size === 2) {
      const arr = Array.from(pointers.values());
      const dist = Math.hypot(arr[1].x - arr[0].x, arr[1].y - arr[0].y);
      if (pinchStartDist > 10 && dist > 10) {
        view.follow = false;
        view.spanY = Math.max(3.0, Math.min(45.0, pinchStartSpan * (pinchStartDist / dist)));
        if (pinchStartMid && pinchStartView) {
          const midX = (arr[0].x + arr[1].x) * 0.5;
          const midY = (arr[0].y + arr[1].y) * 0.5;
          const W = canvas.width, H = canvas.height;
          const spanX = view.spanY * (W / Math.max(1, H));
          view.cx = pinchStartView.cx - ((midX - pinchStartMid[0]) / Math.max(1, W)) * spanX;
          view.cy = pinchStartView.cy + ((midY - pinchStartMid[1]) / Math.max(1, H)) * view.spanY;
        }
        callbacks.onRedraw();
      }
      return;
    }

    if (dragStart) {
      const dx = pt[0] - dragStart.x;
      const dy = pt[1] - dragStart.y;
      movedDist = Math.max(movedDist, Math.hypot(dx, dy));
      const mode = callbacks.getTouchMode();
      const canAim = mode === "goal" && dragStart.button !== 2 && !!callbacks.onTapGoal;

      if (canAim) {
        if (movedDist >= 18) {
          const [wx1, wy1] = screenToWorld(pt[0], pt[1]);
          aimYaw = Math.atan2(wy1 - dragStart.wy0, wx1 - dragStart.wx0);
          aimActive = true;
          if (callbacks.onAimChange) {
            callbacks.onAimChange({ x: dragStart.wx0, y: dragStart.wy0, yaw: aimYaw });
          }
          callbacks.onRedraw();
        }
        return;
      }

      const panAllowed = dragStart.button === 2 || mode === "pan";
      if (panAllowed && movedDist > 6) {
        view.follow = false;
        const W = canvas.width, H = canvas.height;
        const spanY = view.spanY;
        const spanX = spanY * (W / Math.max(1, H));
        view.cx = dragStart.cx - (dx / Math.max(1, W)) * spanX;
        view.cy = dragStart.cy + (dy / Math.max(1, H)) * spanY;
        callbacks.onRedraw();
      }
    }
  });

  function finishPointer(e) {
    const wasSingle = pointers.size === 1 && dragStart !== null;
    const pt = toCanvasXY(e.clientX, e.clientY);
    const btn = dragStart ? dragStart.button : 0;
    const startSnap = dragStart;
    const finalAimActive = aimActive;
    const finalAimYaw = aimYaw;
    pointers.delete(e.pointerId);
    clearAim();
    if (wasSingle && btn !== 2 && callbacks.getTouchMode() === "goal" && callbacks.onTapGoal) {
      if (finalAimActive && finalAimYaw !== null) {
        callbacks.onTapGoal(startSnap.wx0, startSnap.wy0, finalAimYaw);
      } else if (movedDist < 18) {
        const [wx, wy] = screenToWorld(pt[0], pt[1]);
        callbacks.onTapGoal(wx, wy, null);
      }
    }
    if (pointers.size === 0) {
      dragStart = null;
      pinchStartMid = null;
      pinchStartView = null;
      callbacks.onRedraw();
    }
  }

  canvas.addEventListener("pointerup", finishPointer);
  canvas.addEventListener("pointercancel", () => {
    pointers.clear();
    dragStart = null;
    clearAim();
    callbacks.onRedraw();
  });

  return { resize };
}
