/* Go2 Onboard Studio Frontend Controller (100% offline, mobile-first) */

let activeTab = "nav";
let touchMode = "goal"; // "goal" | "pan"

// Live navigation state
const liveView = { cx: 0, cy: 0, spanY: 11.0, follow: true };
let liveState = null;
let lastHardware = {};
let liveMapSeq = -1;
let liveCostmapOff = null;
let navCanvasHandle = null;
let liveAimPreview = null;
let navStackRunning = false;
let _goalSending = false;
let _lastGoalSendMs = 0;

function escHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

// Recorder state
let discoveredTopics = [];
let recorderPresets = [];
let terrainTags = [];
let selectedTopics = new Set();
let activeTopicCat = "all";
let selectedTerrainTag = "";
let currentModalBag = "";

// Services state
let currentLogService = "nav_stack";

// Replay & Train state
const replayView = { cx: 0, cy: 0, spanY: 12.0, follow: false };
let replayData = null;
let replayCostmapOff = null;
let replayIdx = 0;
let replayPlaying = false;
let replayTimer = null;
let replayCanvasHandle = null;

function showToast(msg, ms = 2400) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.remove("show"), ms);
}

async function apiJson(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || data.detail || `HTTP ${res.status}`);
  return data;
}

// ==================== Tab Switching ====================
function switchTab(tab) {
  activeTab = tab;
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
  const panel = document.getElementById(`tab-${tab}`);
  if (panel) panel.classList.add("active");

  document.querySelectorAll("[data-tab]").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-tab") === tab);
  });

  if (tab === "nav" && navCanvasHandle) setTimeout(() => navCanvasHandle.resize(), 40);
  if (tab === "recorder") {
    if (!discoveredTopics.length) loadRecorderTopics();
    pollRecorderStatus();
  }
  if (tab === "services") {
    loadServices();
    refreshCurrentServiceLog();
  }
  if (tab === "bags") loadBagsList();
  if (tab === "train") {
    loadMissions();
    if (replayCanvasHandle) setTimeout(() => replayCanvasHandle.resize(), 40);
  }
}

document.querySelectorAll("[data-tab]").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.getAttribute("data-tab")));
});

// Layer chip toggle visual sync
["lyr-costmap", "lyr-cloud", "lyr-trail", "lyr-paths"].forEach((id) => {
  const inp = document.getElementById(id);
  if (!inp) return;
  inp.addEventListener("change", () => inp.parentElement.classList.toggle("active", inp.checked));
});

// ==================== Global Status Polling ====================
async function pollGlobalStatus() {
  try {
    const st = await apiJson("/api/status");
    const sub = document.getElementById("top-host-sub");
    sub.textContent = `${st.robot_ip}:8088 · ${st.hostname}`;

    const hw = st.hardware || {};
    lastHardware = hw;
    const batEl = document.getElementById("pill-bat");
    if (hw.battery_soc !== null && hw.battery_soc !== undefined) {
      batEl.textContent = `电量 ${hw.battery_soc}%`;
      batEl.className = "pill " + (hw.battery_soc < 20 ? "danger" : hw.battery_soc < 40 ? "warn" : "ok");
    }

    const gaitEl = document.getElementById("pill-gait");
    const svcGait = document.getElementById("svc-gait-pill");
    const gText = hw.sport_state_name || "未知";
    gaitEl.textContent = gText;
    gaitEl.className = "pill " + (hw.sport_state_code === 2010 ? "ok" : "warn");
    if (svcGait) svcGait.textContent = `当前：${gText} (${hw.sport_state_code ?? "--"})`;
    const btnGait = document.getElementById("btn-gait-toggle");
    if (btnGait) btnGait.textContent = hw.sport_state_code === 2010 ? "已经典步态" : "切经典步态";

    const r = st.resources || {};
    document.getElementById("pill-disk").textContent = `余 ${r.disk_free_gb ?? "--"}G`;
    const recDisk = document.getElementById("rec-disk-hint");
    if (recDisk) recDisk.textContent = `剩余 ${r.disk_free_gb ?? "--"} GB · 内存可用 ${r.mem_avail_gb ?? "--"} GB`;

    const navSvc = (st.services || []).find((s) => s.id === "nav_stack");
    if (navSvc) {
      syncNavStackUi(!!navSvc.running);
    }

    updateRecordingBanner(st.recording);
  } catch (e) {
    document.getElementById("top-host-sub").textContent = "连接断开，重试中...";
  }
}

function syncNavStackUi(running) {
  navStackRunning = !!running;
  const navPill = document.getElementById("nav-stack-pill");
  if (navPill) {
    navPill.textContent = navStackRunning ? "导航栈 运行中" : "导航栈 未启动";
    navPill.className = "pill " + (navStackRunning ? "ok" : "warn");
  }
  const btnStart = document.getElementById("btn-nav-start");
  const btnStop = document.getElementById("btn-nav-stop");
  if (btnStart) btnStart.disabled = navStackRunning;
  if (btnStop) btnStop.disabled = !navStackRunning;
}

function stopNavStack() {
  if (liveState && liveState.active_episode) {
    if (!confirm("当前正在导航中，关闭导航栈会中止全部规划节点。\n（如只需停下机器狗或取消当前目标，请点左侧「取消导航」）\n\n确认要关闭机载导航栈吗？")) {
      return;
    }
  }
  serviceAction("nav_stack", "stop");
}

// ==================== TAB 1: Live Navigation ====================
function setTouchMode(mode) {
  touchMode = mode;
  document.getElementById("mode-goal").classList.toggle("active", mode === "goal");
  document.getElementById("mode-pan").classList.toggle("active", mode === "pan");
  document.getElementById("hud-hint").textContent =
    mode === "goal" ? "轻触只选点 · 按住拖拽定朝向 · 双指缩放" : "单指拖拽平移 · 双指缩放";
}

function centerLiveView() {
  liveView.follow = true;
  if (liveState && liveState.odom) {
    liveView.cx = liveState.odom.x;
    liveView.cy = liveState.odom.y;
  }
  redrawLive();
}

function computeClearance(xy, pts) {
  if (!pts || !pts.length) return 1.5;
  let best = 1.5;
  for (const p of pts) {
    const d = Math.hypot(p[0] - xy[0], p[1] - xy[1]);
    if (d >= 0.18 && d < best) best = d;
  }
  return best;
}

function redrawLive() {
  const canvas = document.getElementById("nav-canvas");
  if (!canvas || !canvas.width) return;
  const ctx = canvas.getContext("2d");
  const showCm = document.getElementById("lyr-costmap").checked;
  const { w2c, xMin, xMax, yMin, yMax } = drawGridAndCostmap(ctx, canvas.width, canvas.height, liveView, liveCostmapOff, showCm);
  const st = liveState || {};

  if (document.getElementById("lyr-cloud").checked && st.cloud_xy) {
    ctx.fillStyle = "rgba(34, 211, 238, 0.78)";
    for (const pt of st.cloud_xy) {
      if (pt[0] < xMin || pt[0] > xMax || pt[1] < yMin || pt[1] > yMax) continue;
      const [cx, cy] = w2c(pt[0], pt[1]);
      ctx.fillRect(cx - 2, cy - 2, 4, 4);
    }
  }
  if (document.getElementById("lyr-trail").checked && st.trail) {
    drawPolyline(ctx, w2c, st.trail, "#38bdf8", 2.2, true);
  }
  if (document.getElementById("lyr-paths").checked) {
    drawPolyline(ctx, w2c, st.pct_path, "#f59e0b", 3.0, false);
    drawPolyline(ctx, w2c, st.optimal_list, "#10b981", 4.0, false);
  }
  if (st.active_episode && st.active_episode.goal_xy) {
    drawGoalMarker(
      ctx,
      w2c,
      st.active_episode.goal_xy[0],
      st.active_episode.goal_xy[1],
      st.active_episode.goal_yaw,
      { color: "#f43f5e", label: "目标" }
    );
  }
  if (liveAimPreview) {
    drawGoalMarker(ctx, w2c, liveAimPreview.x, liveAimPreview.y, liveAimPreview.yaw, {
      color: "#facc15",
      label: "定朝向",
      preview: true,
    });
  }
  if (st.odom) {
    const clr = computeClearance([st.odom.x, st.odom.y], st.cloud_xy || []);
    drawRobotIcon(ctx, w2c, [st.odom.x, st.odom.y, st.odom.z, st.odom.yaw], st.odom.v, clr);
  }
}

async function pollLiveNav() {
  if (activeTab !== "nav") return;
  try {
    const data = await apiJson(`/api/live/state?since_map_seq=${liveMapSeq}`);
    liveState = data;
    if (typeof data.nav_running === "boolean") {
      syncNavStackUi(data.nav_running);
    }
    if (data.costmap) {
      liveMapSeq = data.costmap_seq;
      liveCostmapOff = buildCostmapOffscreen(data.costmap);
    } else if (data.costmap_seq !== liveMapSeq) {
      liveMapSeq = data.costmap_seq;
      liveCostmapOff = null;
    }
    if (liveView.follow && data.odom) {
      liveView.cx = data.odom.x;
      liveView.cy = data.odom.y;
    }

    const dot = document.getElementById("nav-dot");
    const txt = document.getElementById("nav-status-text");
    if (!data.ros_ready) {
      dot.className = "dot danger";
      txt.textContent = `ROS 2 未就绪: ${data.ros_error || ""}`;
    } else if (data.nav_running === false) {
      dot.className = "dot warn";
      const last = data.last_episode ? ` · 上次: ${data.last_episode.outcome}` : "";
      txt.textContent = `导航栈未启动 · 请先点击右侧「启动机载导航栈」${last}`;
    } else if (data.active_episode) {
      const ep = data.active_episode;
      dot.className = "dot danger";
      const yawHint = ep.goal_yaw != null ? ` ∠${Math.round((ep.goal_yaw * 180) / Math.PI)}°` : "";
      txt.textContent = `${ep.recording ? "录包导航中" : "导航中"} ${ep.elapsed_sec}s -> (${ep.goal_xy[0].toFixed(1)}, ${ep.goal_xy[1].toFixed(1)})${yawHint}`;
    } else if (data.odom_online) {
      dot.className = "dot ok";
      const last = data.last_episode ? ` · 上次: ${data.last_episode.outcome}` : "";
      txt.textContent = `实机在线 (${data.odom_source === "nav" ? "导航就绪" : "仅里程计"})${last}`;
    } else {
      dot.className = "dot";
      txt.textContent = "等待机器狗里程计数据流...";
    }

    document.getElementById("chk-auto-rec").checked = !!data.auto_record;
    if (data.odom) {
      const clr = computeClearance([data.odom.x, data.odom.y], data.cloud_xy || []);
      document.getElementById("st-pose").textContent = `${data.odom.x.toFixed(2)}, ${data.odom.y.toFixed(2)}`;
      document.getElementById("st-vel").textContent = `${data.odom.v.toFixed(2)} m/s · ${data.odom.wz.toFixed(2)}`;
      document.getElementById("st-clr").textContent = `${clr.toFixed(2)} m`;
    }
    const hw = data.hardware || {};
    document.getElementById("st-temp").textContent = hw.max_motor_temp != null ? `${hw.max_motor_temp} °C` : "--";
    if (data.cmd_vel) {
      document.getElementById("hud-cmd").textContent = `cmd: ${data.cmd_vel.map((v) => v.toFixed(2)).join(", ")}`;
    }
    const epLbl = document.getElementById("ep-active-label");
    epLbl.textContent = data.active_episode ? data.active_episode.id : "等待选点";
    const logBox = document.getElementById("live-log-box");
    logBox.textContent = data.logs && data.logs.length ? data.logs.join("\n") : "实时日志正常（无警告/报错）";
    logBox.scrollTop = logBox.scrollHeight;

    redrawLive();
  } catch (e) {
    // ignore transient poll errors
  }
}

async function sendGoalAt(wx, wy, yaw = null) {
  if (!navStackRunning) {
    showToast("导航栈未启动，请先点击右侧「启动机载导航栈」", 3500);
    return;
  }
  const nowMs = Date.now();
  if (_goalSending || nowMs - _lastGoalSendMs < 350) return;
  _goalSending = true;
  _lastGoalSendMs = nowMs;
  try {
    const rec = document.getElementById("chk-auto-rec").checked;
    await apiJson("/api/live/goal", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ x: wx, y: wy, yaw: yaw, record: rec }),
    });
    if (yaw !== null && yaw !== undefined && Number.isFinite(yaw)) {
      const deg = Math.round((yaw * 180) / Math.PI);
      showToast(`已下发目标 (${wx.toFixed(2)}, ${wy.toFixed(2)}) · 朝向 ${deg}°`);
    } else {
      showToast(`已下发目标点 (${wx.toFixed(2)}, ${wy.toFixed(2)})`);
    }
    pollLiveNav();
  } catch (e) {
    showToast(`下发目标失败: ${e.message}`, 3500);
  } finally {
    _goalSending = false;
  }
}

async function cancelLiveNav() {
  try {
    await apiJson("/api/live/cancel", { method: "POST" });
    if (liveState) {
      liveState.active_episode = null;
      liveState.pct_path = [];
      liveState.optimal_list = [];
    }
    redrawLive();
    showToast("已急停并取消导航");
  } catch (e) {
    showToast(`取消失败: ${e.message}`);
  }
}

async function clearLiveMap() {
  try {
    await apiJson("/api/live/clear_map", { method: "POST" });
    liveMapSeq = -1;
    liveCostmapOff = null;
    if (liveState) {
      liveState.costmap = null;
      liveState.trail = [];
      liveState.pct_path = [];
      liveState.optimal_list = [];
    }
    redrawLive();
    showToast("已清空全局与局部障碍地图");
  } catch (e) {
    showToast(`清空失败: ${e.message}`);
  }
}

async function toggleAutoRecord(enabled) {
  try {
    await apiJson("/api/live/record_toggle", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled }),
    });
  } catch (e) {
    showToast(e.message);
  }
}

async function setGait(gait) {
  try {
    await apiJson("/api/live/gait", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ gait }),
    });
    showToast(gait === "classic" ? "已请求切入经典步态 (2010)" : "已请求切入灵动步态 (100)");
    setTimeout(pollGlobalStatus, 600);
  } catch (e) {
    showToast(`步态切换失败: ${e.message}`);
  }
}

function toggleGait() {
  const cur =
    (liveState && liveState.hardware && liveState.hardware.sport_state_code != null
      ? liveState.hardware.sport_state_code
      : lastHardware.sport_state_code) ?? null;
  setGait(cur === 2010 ? "agile" : "classic");
}

// ==================== TAB 2: Free Topic Recorder ====================
async function loadRecorderTopics() {
  const listEl = document.getElementById("topic-list");
  listEl.innerHTML = `<div class="muted" style="padding:16px;text-align:center">正在实时扫描 ros2 topic list ...</div>`;
  try {
    const data = await apiJson("/api/recorder/topics");
    discoveredTopics = data.topics || [];
    recorderPresets = data.presets || [];
    terrainTags = data.terrain_tags || [];
    renderPresetChips();
    renderTerrainChips();
    // First visit: auto-apply Point-LIO preset by default!
    if (selectedTopics.size === 0 && recorderPresets.length > 0) {
      applyPreset(recorderPresets[0].id, false);
    } else {
      renderTopicList();
    }
    if (data.error) showToast(`话题扫描提示: ${data.error}`, 3500);
  } catch (e) {
    listEl.innerHTML = `<div class="muted" style="padding:16px;text-align:center">获取话题失败: ${e.message}</div>`;
  }
}

function renderPresetChips() {
  const wrap = document.getElementById("preset-chips");
  wrap.innerHTML = recorderPresets
    .map((p) => {
      const del = p.builtin ? "" : `<span class="x-del" onclick="event.stopPropagation();deletePreset('${p.id}')" title="删除预设">×</span>`;
      return `<button class="chip" title="${p.description || ""}" onclick="applyPreset('${p.id}', true)">${p.name} (${p.topics.length})${del}</button>`;
    })
    .join("");
}

function renderTerrainChips() {
  const wrap = document.getElementById("terrain-tag-chips");
  wrap.innerHTML = terrainTags
    .map((t) => `<button class="chip ${selectedTerrainTag === t ? "active" : ""}" onclick="selectTerrainTag('${t}')">${t}</button>`)
    .join("");
}

function selectTerrainTag(tag) {
  selectedTerrainTag = selectedTerrainTag === tag ? "" : tag;
  renderTerrainChips();
}

function applyPreset(presetId, notify = true) {
  const preset = recorderPresets.find((p) => p.id === presetId);
  if (!preset) return;
  selectedTopics = new Set(preset.topics);
  // Ensure preset topics appear in list even if currently not published yet (e.g. camera before start)
  const existing = new Set(discoveredTopics.map((t) => t.name));
  for (const name of preset.topics) {
    if (!existing.has(name)) {
      discoveredTopics.push({ name, type: "(待启动或未发布)", category: name.startsWith("/camera/") ? "camera" : "other", best_effort_hint: true, live: false });
    }
  }
  const prefixEl = document.getElementById("rec-prefix");
  if (presetId === "point_lio") prefixEl.value = "POINTLIO";
  else if (presetId === "point_lio_cam") prefixEl.value = "LIO_RTAB";
  else if (presetId === "nav_diag") prefixEl.value = "NAV_DIAG";
  renderTopicList();
  if (notify) showToast(`已套用预设：${preset.name}（${preset.topics.length} 话题）`);
}

function setTopicCat(cat) {
  activeTopicCat = cat;
  document.querySelectorAll("#cat-chips .chip").forEach((el) => {
    el.classList.toggle("active", el.getAttribute("data-cat") === cat);
  });
  renderTopicList();
}

function getFilteredTopics() {
  const q = (document.getElementById("topic-search").value || "").trim().toLowerCase();
  return discoveredTopics.filter((t) => {
    if (activeTopicCat !== "all" && t.category !== activeTopicCat) return false;
    if (q && !t.name.toLowerCase().includes(q) && !(t.type || "").toLowerCase().includes(q)) return false;
    return true;
  });
}

function renderTopicList() {
  document.getElementById("sel-topic-count").textContent = String(selectedTopics.size);
  const items = getFilteredTopics();
  const wrap = document.getElementById("topic-list");
  if (!items.length) {
    wrap.innerHTML = `<div class="muted" style="padding:16px;text-align:center">当前筛选下无匹配话题</div>`;
    return;
  }
  wrap.innerHTML = items
    .map((t) => {
      const checked = selectedTopics.has(t.name) ? "checked" : "";
      const dot = t.live ? `<span class="dot ok" title="实时活跃"></span>` : `<span class="dot" title="暂未发布"></span>`;
      const qos = t.best_effort_hint ? `<span class="badge-qos">BestEffort</span>` : "";
      return `
        <label class="topic-item">
          <input type="checkbox" ${checked} onchange="toggleTopicSelection('${t.name}', this.checked)" />
          ${dot}
          <div class="topic-info">
            <div class="topic-name">${t.name}</div>
            <div class="topic-type">${t.type || ""}</div>
          </div>
          ${qos}
        </label>`;
    })
    .join("");
}

function toggleTopicSelection(name, checked) {
  if (checked) selectedTopics.add(name);
  else selectedTopics.delete(name);
  document.getElementById("sel-topic-count").textContent = String(selectedTopics.size);
}

function selectAllVisibleTopics(select) {
  for (const t of getFilteredTopics()) {
    if (select) selectedTopics.add(t.name);
    else selectedTopics.delete(t.name);
  }
  renderTopicList();
}

function clearSelectedTopics() {
  selectedTopics.clear();
  renderTopicList();
}

async function saveCurrentPreset() {
  const name = document.getElementById("custom-preset-name").value.trim();
  if (!name) return showToast("请先输入预设名称");
  if (selectedTopics.size === 0) return showToast("请先勾选至少 1 个话题");
  try {
    const res = await apiJson("/api/recorder/presets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, topics: Array.from(selectedTopics) }),
    });
    recorderPresets = res.presets || recorderPresets;
    document.getElementById("custom-preset-name").value = "";
    renderPresetChips();
    showToast(`预设「${name}」已保存`);
  } catch (e) {
    showToast(`保存失败: ${e.message}`);
  }
}

async function deletePreset(id) {
  try {
    const res = await apiJson(`/api/recorder/presets/${id}`, { method: "DELETE" });
    recorderPresets = res.presets || recorderPresets;
    renderPresetChips();
    showToast("已删除自定义预设");
  } catch (e) {
    showToast(e.message);
  }
}

function updateRecordingBanner(rec) {
  const banner = document.getElementById("rec-active-banner");
  const btn = document.getElementById("btn-start-rec");
  if (!rec || !rec.recording) {
    banner.classList.add("hidden");
    if (btn) btn.disabled = false;
    return;
  }
  banner.classList.remove("hidden");
  if (btn) btn.disabled = true;
  document.getElementById("rec-active-name").textContent = rec.bag_name || "--";
  const lim = rec.duration_sec > 0 ? ` / ${rec.duration_sec}s` : "";
  document.getElementById("rec-active-meta").textContent =
    `${rec.elapsed_sec}s${lim} · ${rec.size_mb} MB · ${rec.topic_count} 个话题`;
}

async function pollRecorderStatus() {
  try {
    const rec = await apiJson("/api/recorder/status");
    updateRecordingBanner(rec);
  } catch (e) {}
}

async function startRecording() {
  if (selectedTopics.size === 0) return showToast("请先勾选至少 1 个要录制的话题");
  try {
    const res = await apiJson("/api/recorder/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        topics: Array.from(selectedTopics),
        name_prefix: document.getElementById("rec-prefix").value.trim() || "GO2_BAG",
        duration_sec: parseInt(document.getElementById("rec-duration").value, 10) || 0,
        auto_qos: document.getElementById("rec-auto-qos").checked,
        auto_start_camera: document.getElementById("rec-auto-cam").checked,
        scenario_tag: selectedTerrainTag,
        scenario_notes: document.getElementById("rec-notes").value.trim(),
      }),
    });
    updateRecordingBanner(res);
    showToast(`开始录制：${res.bag_name}（${res.topic_count} 话题）`);
  } catch (e) {
    showToast(`启动录制失败: ${e.message}`, 3500);
  }
}

async function stopRecording() {
  try {
    const res = await apiJson("/api/recorder/stop", { method: "POST" });
    updateRecordingBanner({ recording: false });
    if (res.bag_name) {
      showToast(res.saved ? `录包已存盘: ${res.bag_name} (${res.size_mb} MB)` : `已停止录制: ${res.bag_name}`);
      loadBagsList();
    } else {
      showToast(res.message || "当前没有正在录制的任务");
    }
  } catch (e) {
    showToast(`停止失败: ${e.message}`);
  }
}

// ==================== TAB 3: Onboard Services ====================
async function loadServices() {
  try {
    const data = await apiJson("/api/services");
    const grid = document.getElementById("services-grid");
    grid.innerHTML = (data.services || [])
      .map((s) => {
        const pillCls = s.running ? "ok" : s.available ? "" : "danger";
        const pillTxt = s.running ? `运行中 (PID ${s.pid || "?"})` : s.available ? "已停止" : "未安装";
        const up = s.uptime_sec != null ? ` · 已运行 ${s.uptime_sec}s` : "";
        return `
          <div class="card">
            <div class="card-hdr">
              <div class="card-title">${s.name}</div>
              <span class="pill ${pillCls}">${pillTxt}</span>
            </div>
            <div class="muted" style="margin-bottom:12px">${s.description}${up}</div>
            <div class="btn-row">
              <button class="btn btn-ok btn-sm" ${s.available && !s.running ? "" : "disabled"} onclick="serviceAction('${s.id}','start')">启动</button>
              <button class="btn btn-danger btn-sm" ${s.running ? "" : "disabled"} onclick="serviceAction('${s.id}','stop')">停止</button>
              <button class="btn btn-sm" ${s.available ? "" : "disabled"} onclick="serviceAction('${s.id}','restart')">重启</button>
              <button class="btn btn-ghost btn-sm" onclick="viewServiceLog('${s.id}')">日志</button>
            </div>
          </div>`;
      })
      .join("");
  } catch (e) {
    showToast(`刷新服务失败: ${e.message}`);
  }
}

async function serviceAction(id, action) {
  try {
    showToast(`正在执行 ${id}: ${action}...`);
    await apiJson(`/api/services/${id}/${action}`, { method: "POST" });
    showToast(`服务 ${id} ${action} 完成`);
    loadServices();
    pollGlobalStatus();
    if (activeTab === "nav") pollLiveNav();
    setTimeout(() => viewServiceLog(id), 800);
  } catch (e) {
    showToast(`操作失败: ${e.message}`, 3500);
  }
}

async function viewServiceLog(id) {
  currentLogService = id;
  document.getElementById("svc-log-title").textContent = id;
  await refreshCurrentServiceLog();
}

async function refreshCurrentServiceLog() {
  try {
    const data = await apiJson(`/api/services/${currentLogService}/logs?tail=100`);
    const box = document.getElementById("svc-log-box");
    box.textContent = data.logs || "(暂无日志)";
    box.scrollTop = box.scrollHeight;
  } catch (e) {}
}

// ==================== TAB 4: Bag Library ====================
async function loadBagsList() {
  const wrap = document.getElementById("bags-list-wrap");
  try {
    const data = await apiJson("/api/bags");
    document.getElementById("bags-root-label").textContent = data.bags_root || "";
    const bags = data.bags || [];
    if (!bags.length) {
      wrap.innerHTML = `<div class="muted" style="padding:18px;text-align:center">目录下还没有录制的数据包</div>`;
      return;
    }
    wrap.innerHTML = bags
      .map((b) => {
        const tag = b.scenario_tag ? `<span class="tag-pill">${escHtml(b.scenario_tag)}</span>` : "";
        const valid = b.valid ? "" : `<span class="pill danger" style="padding:1px 6px;font-size:10px">缺 metadata</span>`;
        const notes = b.scenario_notes ? `<div class="muted" style="margin-top:4px">${escHtml(b.scenario_notes)}</div>` : "";
        const dur = b.duration_sec != null ? ` · ${b.duration_sec}s` : "";
        return `
          <div class="list-item">
            <div class="list-item-top">
              <div>
                <div style="font-weight:700;display:flex;align-items:center;gap:6px;flex-wrap:wrap">
                  <span class="mono">${escHtml(b.name)}</span> ${tag} ${valid}
                </div>
                <div class="muted" style="margin-top:2px">${b.mtime} · ${b.size_mb} MB${dur} · ${b.topic_count || "?"} 话题</div>
                ${notes}
              </div>
              <div class="btn-row">
                <button class="btn btn-sm btn-primary" onclick="openBagModal('${b.name}')">详情/备注</button>
                <a class="btn btn-sm" href="/api/bags/${encodeURIComponent(b.name)}/download" download>下载</a>
                <button class="btn btn-sm btn-danger" onclick="deleteBag('${b.name}')">删除</button>
              </div>
            </div>
          </div>`;
      })
      .join("");
  } catch (e) {
    wrap.innerHTML = `<div class="muted" style="padding:16px">加载失败: ${e.message}</div>`;
  }
}

async function openBagModal(name) {
  currentModalBag = name;
  document.getElementById("modal-bag-name").textContent = name;
  document.getElementById("modal-bag-summary").textContent = "正在读取 ros2 bag info ...";
  document.getElementById("modal-topics-tbody").innerHTML = "";
  document.getElementById("modal-dl-link").href = `/api/bags/${encodeURIComponent(name)}/download`;
  document.getElementById("bag-modal").classList.add("open");
  try {
    const info = await apiJson(`/api/bags/${encodeURIComponent(name)}/info`);
    document.getElementById("modal-bag-summary").textContent =
      `体积 ${info.size_mb} MB · 时长 ${info.duration_sec}s · 总消息 ${info.total_messages} 条`;
    document.getElementById("modal-tag").value = info.scenario_tag || "";
    document.getElementById("modal-notes").value = info.scenario_notes || "";
    const rows = (info.topics || [])
      .map((t) => `<tr><td class="mono">${t.name}<div class="muted">${t.type}</div></td><td class="mono">${t.count}</td><td class="mono">${t.hz} Hz</td></tr>`)
      .join("");
    document.getElementById("modal-topics-tbody").innerHTML =
      rows || `<tr><td colspan="3" class="muted">${info.raw_info || "无话题详情"}</td></tr>`;
  } catch (e) {
    document.getElementById("modal-bag-summary").textContent = `读取失败: ${e.message}`;
  }
}

function closeBagModal() {
  document.getElementById("bag-modal").classList.remove("open");
}

async function saveBagModalMeta() {
  if (!currentModalBag) return;
  try {
    await apiJson(`/api/bags/${encodeURIComponent(currentModalBag)}/meta`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        scenario_tag: document.getElementById("modal-tag").value.trim(),
        scenario_notes: document.getElementById("modal-notes").value.trim(),
      }),
    });
    showToast("场景标签与备注已保存");
    loadBagsList();
  } catch (e) {
    showToast(`保存失败: ${e.message}`);
  }
}

async function deleteBag(name) {
  if (!confirm(`确定永久删除数据包 ${name} ？`)) return;
  try {
    await apiJson(`/api/bags/${encodeURIComponent(name)}`, { method: "DELETE" });
    showToast(`已删除 ${name}`);
    loadBagsList();
  } catch (e) {
    showToast(`删除失败: ${e.message}`);
  }
}

// ==================== TAB 5: Mission Replay & Training ====================
async function loadMissions() {
  try {
    const data = await apiJson("/api/missions");
    const list = data.missions || [];
    document.getElementById("missions-count").textContent = String(list.length);
    if (data.learned && data.learned.best_config) {
      renderTrainSummary(data.learned);
    }
    const wrap = document.getElementById("missions-list");
    if (!list.length) {
      wrap.innerHTML = `<div class="muted" style="padding:14px;text-align:center">暂无选点导航任务包</div>`;
      return;
    }
    wrap.innerHTML = list
      .map((m) => {
        const cls = m.outcome === "SUCCESS" ? "ok" : m.outcome === "CANCELED" ? "" : "danger";
        return `
          <div class="list-item">
            <div class="list-item-top">
              <div>
                <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
                  <span class="pill ${cls}" style="padding:2px 7px;font-size:11px">${m.outcome}</span>
                  <span class="mono" style="font-weight:700;font-size:12.5px">${m.id}</span>
                </div>
                <div class="muted" style="margin-top:3px">
                  目标(${(m.goal_xy || [0,0]).map((v) => Number(v).toFixed(2)).join(",")}) · ${m.duration_sec}s · 走${m.traj_len_m}m
                </div>
              </div>
              <div class="btn-row">
                <button class="btn btn-sm btn-primary" onclick="loadMissionReplay('${m.id}')">回放</button>
                <button class="btn btn-sm btn-danger" onclick="deleteMission('${m.id}')">删</button>
              </div>
            </div>
          </div>`;
      })
      .join("");
  } catch (e) {}
}

function renderTrainSummary(res) {
  if (!res || !res.best_config) return;
  document.getElementById("train-pass-pill").textContent = `复现通过 ${res.best_pass_rate_pct}%`;
  const c = res.best_config;
  const lines = [
    `最优方案: ${c.name} (通过率 ${res.best_pass_rate_pct}% · 平均最小净空 ${res.best_avg_clearance_m}m)`,
    `robot_radius=${c.robot_radius}, preferred_clearance=${c.preferred_clearance}, clearance_weight=${c.clearance_weight}, unknown_cost_weight=${c.unknown_cost_weight}`,
    `更新时间: ${res.updated_at}`,
  ];
  document.getElementById("train-summary-box").textContent = lines.join("\n");
}

async function runMissionTrain() {
  const btn = document.getElementById("btn-run-train");
  btn.disabled = true;
  btn.textContent = "寻优评测中...";
  try {
    const res = await apiJson("/api/missions/train", { method: "POST" });
    if (res.status === "empty") {
      showToast(res.message, 3500);
    } else {
      renderTrainSummary(res);
      showToast(`寻优完成：最优方案「${res.best_config.name}」`);
    }
  } catch (e) {
    showToast(`寻优失败: ${e.message}`, 3500);
  } finally {
    btn.disabled = false;
    btn.textContent = "基于历史包寻优训练";
  }
}

async function applyLearnedParams() {
  try {
    const res = await apiJson("/api/missions/apply", { method: "POST" });
    if (res.status === "error") showToast(res.message, 3500);
    else showToast(res.applied && res.applied.length ? `已热更新实机参数 (${res.applied.length} 项)` : "已保存到机载 YAML，下次启动生效");
  } catch (e) {
    showToast(`应用失败: ${e.message}`);
  }
}

async function loadMissionReplay(id) {
  stopReplayPlay();
  try {
    const data = await apiJson(`/api/missions/${encodeURIComponent(id)}/replay`);
    replayData = data;
    replayCostmapOff = data.costmap ? buildCostmapOffscreen(data.costmap) : null;
    replayIdx = 0;
    const frames = data.frames || [];
    const slider = document.getElementById("replay-slider");
    slider.max = Math.max(0, frames.length - 1);
    slider.value = 0;
    document.getElementById("replay-title").textContent = `回放：${id} (${data.meta ? data.meta.outcome : ""})`;
    if (frames.length) {
      replayView.cx = frames[0].pose[0];
      replayView.cy = frames[0].pose[1];
    }
    redrawReplay();
    showToast(`已加载回放 (${frames.length} 帧)`);
  } catch (e) {
    showToast(`加载回放失败: ${e.message}`);
  }
}

async function deleteMission(id) {
  if (!confirm(`删除任务包 ${id} ？`)) return;
  try {
    await apiJson(`/api/missions/${encodeURIComponent(id)}`, { method: "DELETE" });
    loadMissions();
  } catch (e) {
    showToast(e.message);
  }
}

function redrawReplay() {
  const canvas = document.getElementById("replay-canvas");
  if (!canvas || !canvas.width) return;
  const ctx = canvas.getContext("2d");
  const { w2c } = drawGridAndCostmap(ctx, canvas.width, canvas.height, replayView, replayCostmapOff, true);
  if (!replayData || !replayData.frames || !replayData.frames.length) return;

  const frames = replayData.frames;
  const f = frames[Math.min(replayIdx, frames.length - 1)];
  if (replayData.pct_path) drawPolyline(ctx, w2c, replayData.pct_path, "#f59e0b", 2.8, false);
  const trail = frames.slice(0, replayIdx + 1).map((x) => [x.pose[0], x.pose[1]]);
  drawPolyline(ctx, w2c, trail, "#38bdf8", 2.5, true);

  if (f.cloud) {
    ctx.fillStyle = "rgba(34, 211, 238, 0.72)";
    for (const pt of f.cloud) {
      const [cx, cy] = w2c(pt[0], pt[1]);
      ctx.fillRect(cx - 2, cy - 2, 4, 4);
    }
  }
  if (replayData.meta && replayData.meta.goal_xy) {
    drawGoalMarker(
      ctx,
      w2c,
      replayData.meta.goal_xy[0],
      replayData.meta.goal_xy[1],
      replayData.meta.goal_yaw,
      { color: "#f43f5e", label: "目标" }
    );
  }
  drawRobotIcon(ctx, w2c, f.pose, f.v, f.clearance);
  document.getElementById("replay-time-lbl").textContent = `${f.t.toFixed(1)}s`;
  document.getElementById("replay-frame-info").textContent =
    `t=${f.t.toFixed(1)}s · v=${f.v.toFixed(2)}m/s · 净空=${f.clearance.toFixed(2)}m`;
}

function seekReplay(v) {
  replayIdx = parseInt(v, 10) || 0;
  redrawReplay();
}

function stopReplayPlay() {
  replayPlaying = false;
  clearInterval(replayTimer);
  document.getElementById("btn-replay-play").textContent = "播放";
}

function toggleReplayPlay() {
  if (!replayData || !replayData.frames || !replayData.frames.length) return;
  if (replayPlaying) return stopReplayPlay();
  replayPlaying = true;
  document.getElementById("btn-replay-play").textContent = "暂停";
  replayTimer = setInterval(() => {
    if (replayIdx >= replayData.frames.length - 1) return stopReplayPlay();
    replayIdx++;
    document.getElementById("replay-slider").value = replayIdx;
    redrawReplay();
  }, 180);
}

function resetReplay() {
  stopReplayPlay();
  replayIdx = 0;
  document.getElementById("replay-slider").value = 0;
  redrawReplay();
}

// ==================== Boot ====================
window.addEventListener("DOMContentLoaded", () => {
  navCanvasHandle = attachInteractiveCanvas(document.getElementById("nav-canvas"), liveView, {
    getTouchMode: () => touchMode,
    onRedraw: redrawLive,
    onHover: (wx, wy) => {
      document.getElementById("hud-coord").textContent = `X: ${wx.toFixed(2)} Y: ${wy.toFixed(2)}`;
    },
    onAimChange: (preview) => {
      liveAimPreview = preview;
    },
    onTapGoal: sendGoalAt,
  });

  replayCanvasHandle = attachInteractiveCanvas(document.getElementById("replay-canvas"), replayView, {
    getTouchMode: () => "pan",
    onRedraw: redrawReplay,
  });

  pollGlobalStatus();
  pollLiveNav();
  setInterval(pollGlobalStatus, 2500);
  setInterval(pollLiveNav, 280);
  setInterval(() => {
    if (activeTab === "recorder") pollRecorderStatus();
  }, 1200);
});
