"use strict";
const $ = id => document.getElementById(id);
const video=$("video"), preview=$("preview"), previewCtx=preview.getContext("2d"), placeholder=$("placeholder");
const startBtn=$("startBtn"), stopBtn=$("stopBtn"), imageInput=$("imageInput"), bandMode=$("bandMode"), scanStatus=$("scanStatus");
let config, configHash="", worker, ready=false, cameraStream=null, scanning=false, opening=false, pending=null, generation=0, nextId=0;
let frameHandle=null, frameType="", lastMedia=-1, lastLaunch=-Infinity, overlayTimer=null, lastUiKey="", streakKey="", streak=0, streakBox=null;
let frameSample=null, previewFps=null, recentCompletions=[], trial=null, completedTrial=null, trialTimer=null;
const SCANNER_RELEASE = "body-v4";
const MIN_SCAN_INTERVAL_MS=80, TRIAL_MS=30000;
function setStatus(message) {
    scanStatus.textContent = message;
}

function clearResult() {

    document.getElementById("resistance").textContent = "--";
    document.getElementById("tolerance").textContent =
        "Tolerance: --";

    document.getElementById("bands").textContent =
        "No bands detected";

    document.getElementById("bandCount").textContent = "--";
    document.getElementById("direction").textContent = "--";
    document.getElementById("confidence").textContent = "--";
    document.getElementById("latency").textContent = "--";
}

function drawGuide(width,height){
  if(preview.width!==width)preview.width=width;
  if(preview.height!==height)preview.height=height;
  const w=width*config.roi.width_fraction,h=height*config.roi.height_fraction;
  previewCtx.save();previewCtx.strokeStyle="#2dd4bf";previewCtx.lineWidth=Math.max(2,width/400);previewCtx.setLineDash([12,8]);previewCtx.strokeRect((width-w)/2,(height-h)/2,w,h);previewCtx.restore();
}
function drawDetections(width, height, detections, source = null) {

    if (preview.width !== width) preview.width = width;
    if (preview.height !== height) preview.height = height;
    if (source) previewCtx.drawImage(source, 0, 0, width, height);
    else {previewCtx.clearRect(0, 0, width, height);drawGuide(width,height);}

    const lineWidth = Math.max(
        2, Math.round(width / 320)
    );

    const fontSize = Math.max(
        12, Math.round(width / 60)
    );

    previewCtx.lineWidth = lineWidth;

    previewCtx.font = `${fontSize}px Arial`;

    for (const detection of detections) {

        const [x1, y1, x2, y2] = detection.box;

        const color = detection.class === "resistor"
            ? "#2dd4bf"
            : BAND_COLORS[detection.class] || "#ffffff";

        previewCtx.strokeStyle = color;

        previewCtx.strokeRect(
            x1,
            y1,
            x2 - x1,
            y2 - y1
        );

        const label = detection.source === "profile"
            ? detection.class
            : `${detection.class} ${Math.round(detection.confidence * 100)}%`;

        const labelWidth =
            previewCtx.measureText(label).width + 8;

        const labelY = Math.max(0, y1 - fontSize - 5);

        previewCtx.fillStyle = "rgba(0,0,0,0.8)";

        previewCtx.fillRect(
            x1,
            labelY,
            labelWidth,
            fontSize + 5
        );

        previewCtx.fillStyle = "#ffffff";

        previewCtx.fillText(
            label,
            x1 + 4,
            labelY + fontSize
        );
    }
}

function displayResult(result, latency) {

    clearResult();

    document.getElementById("latency").textContent =
        `${latency.toFixed(1)} ms`;

    document.getElementById("bandCount").textContent =
        result.band_count || "--";

    if (result.status !== "success") {

        const messages = {

            crop_edge: "Keep the whole resistor body in the frame.",
            no_resistor:
                "No resistor found. Center its body in the guide and move closer.",
            uncertain_bands:
                "Some bands are unclear. Hold steady and reduce glare.",

            multiple_resistors:
                "Please scan only one resistor.",

            unsupported_band_count:
                "Some bands are missing. Bring the camera closer until all stripes are sharp.",

            ambiguous_direction:
                "Reading direction unclear. Try another angle.",

            invalid_color_sequence:
                "Invalid color sequence. Rescan required.",

            unclear_band_alignment:
                "Adjust the resistor position.",

            overlapping_band_centers:
                "Overlapping band detections.",

            invalid_orientation:
                "Unable to determine orientation."
        };

        setStatus(
            messages[result.status] || "Rescan required."
        );

        document.getElementById("resistance").textContent =
            "--";

        return;
    }

    document.getElementById("resistance").textContent =
        result.formatted;

    document.getElementById("tolerance").textContent =
        `Tolerance: ±${result.tolerance_percent}%`;

    document.getElementById("bandCount").textContent =
        `${result.band_count} bands`;

    document.getElementById("direction").textContent =
        result.direction;

    document.getElementById("confidence").textContent =
        result.evidence === "color_profile" ? "CNN + visible stripes" : `${(result.mean_band_confidence * 100).toFixed(1)}%`;

    const container = document.getElementById("bands");

    container.replaceChildren();

    for (const color of result.colors) {

        const band = document.createElement("div");
        band.className = "band";

        const swatch = document.createElement("div");
        swatch.className = "band-swatch";
        swatch.style.background = BAND_COLORS[color];

        const label = document.createElement("span");
        label.textContent = color;

        band.append(swatch, label);

        container.appendChild(band);
    }

    setStatus(result.evidence === "color_profile" ? "Resistance identified from a close-up color profile." : "Resistance identified.");
}


function buttons(){
  startBtn.disabled=!ready||scanning||opening||!!pending;
  stopBtn.disabled=!scanning&&!opening;
  imageInput.disabled=!ready||scanning||opening||!!pending||!!trial;
  bandMode.disabled=!ready||scanning||opening||!!pending;
  $("beginTrial").disabled=!scanning||!!trial||!ready;
  $("exportBenchmarkBtn").disabled=!completedTrial||!!trial;
}
function resetVisual(){
  $("diagnostics").textContent="No inference yet.";
  clearTimeout(overlayTimer); previewCtx.clearRect(0,0,preview.width,preview.height);
  lastUiKey=""; streakKey=""; streak=0; streakBox=null; clearResult();
}
function resetTelemetry(){
  frameSample=null; previewFps=null; recentCompletions=[]; lastMedia=-1; lastLaunch=-Infinity;
  $("cameraFps").textContent="Preview: -- FPS"; $("inferenceFps").textContent="AI: -- scans/s";
}
function cancelFrame(){
  if(frameHandle!==null){ if(frameType==="video") video.cancelVideoFrameCallback(frameHandle); else cancelAnimationFrame(frameHandle); frameHandle=null; }
}
function stopScanner(){
  generation++; scanning=false; opening=false; cancelFrame();
  if(cameraStream) cameraStream.getTracks().forEach(t=>t.stop());
  cameraStream=null; video.srcObject=null;
  if(trial) abortTrial("Trial cancelled: scanner stopped or page hidden.");
  placeholder.style.display="flex"; resetVisual(); resetTelemetry(); buttons(); setStatus("Scanner stopped.");
}
function fatal(message){
  ready=false; pending=null; stopScanner(); worker?.terminate();
  $("modelStatus").textContent="AI error: "+message; $("modelStatus").className="status error"; buttons();
}
async function initialize(){
  try {
    if(!window.Worker||!window.OffscreenCanvas||!window.createImageBitmap) throw Error("Use a recent Chrome for Android browser with worker/canvas support.");
    const response=await fetch("model_config.json",{cache:"no-cache"}); if(!response.ok) throw Error("Model configuration unavailable");
    const bytes=await response.arrayBuffer(); config=JSON.parse(new TextDecoder().decode(bytes));
    configHash=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",bytes)),x=>x.toString(16).padStart(2,"0")).join("");
    if(config.scanner_release!==SCANNER_RELEASE || !Array.isArray(config.experimental_automatic_recognition_bands)) throw Error("Run updated notebook 07B and redeploy all files.");
    worker=new Worker("./inference-worker.js"); worker.onmessage=onWorker; worker.onerror=e=>fatal(e.message||"Worker failed to start"); worker.onmessageerror=()=>fatal("Worker message error");
    worker.postMessage({type:"init",config});
    $("modelStatus").textContent="Loading and warming up AI worker...";
  } catch(e){fatal(e.message);}
}
function scheduleFrame(version){
  if(!scanning||version!==generation)return;
  if(typeof video.requestVideoFrameCallback==="function"){
    frameType="video"; frameHandle=video.requestVideoFrameCallback((now,meta)=>onFrame(version,now,meta));
  }else{frameType="raf"; frameHandle=requestAnimationFrame(now=>onFrame(version,now,null));}
}
function onFrame(version,now,meta){
  frameHandle=null; if(!scanning||version!==generation)return;
  if(meta && Number.isFinite(meta.presentedFrames)){
    const sample={time:now,frames:meta.presentedFrames};
    if(!frameSample) frameSample=sample;
    else if(now-frameSample.time>=1000){
      previewFps=(sample.frames-frameSample.frames)*1000/(sample.time-frameSample.time);
      $("cameraFps").textContent=`Preview: ${previewFps.toFixed(1)} FPS`;
      frameSample=sample;
    }
    if(trial && now<=trial.deadline){ if(!trial.firstFrame)trial.firstFrame=sample; trial.lastFrame=sample; }
  }
  if(video.readyState>=2 && video.currentTime!==lastMedia){
    lastMedia=video.currentTime;
    if(!pending && now-lastLaunch>=MIN_SCAN_INTERVAL_MS){lastLaunch=now; launch(video,version,"live");}
  }
  scheduleFrame(version);
}
async function launch(source,version,kind){
  const task={id:++nextId,version,kind,start:performance.now(),mode:bandMode.value,trialId:trial?.id??null};
  pending=task; buttons(); let bitmap;
  try{
    bitmap=await createImageBitmap(source);
    if(version!==generation){bitmap.close(); if(pending===task)pending=null; buttons(); return;}
    worker.postMessage({type:"scan",id:task.id,bitmap,mode:task.mode,live:task.kind==="live"},[bitmap]);
  }catch(e){bitmap?.close(); if(pending===task)pending=null; if(version===generation){if(trial)abortTrial("Trial cancelled: frame capture failed.");setStatus("Frame capture failed: "+e.message);} buttons();}
}
function sameLocation(a, b) {
    if (!a || !b) return false;
    const width = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
    const height = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
    const area = box => (box[2] - box[0]) * (box[3] - box[1]);
    return width * height >= Math.min(area(a), area(b)) * 0.55;
}

function updateStable(result, latency, task, body) {
    const key = result.status === "success"
        ? [result.colors.join(","), result.direction, result.evidence ?? "cnn"].join("|")
        : `${result.status}|${result.band_count}`;
    if (key === streakKey && sameLocation(streakBox, body?.box)) {
        streak++;
    } else {
        streakKey = key;
        streak = 1;
    }
    streakBox = body?.box ?? null;

    const needed = task.kind === "upload" ? 1 : (result.band_count === 3 || result.evidence === "color_profile" ? 3 : 2);
    if (result.status === "success" && streak < needed) {
        if (lastUiKey !== "confirming") {
            clearResult();
            setStatus("Confirming reading...");
            lastUiKey = "confirming";
        }
        $("latency").textContent = `${latency.toFixed(1)} ms`;
        return false;
    }
    if (key !== lastUiKey) {
        displayResult(result, latency);
        lastUiKey = key;
    } else {
        $("latency").textContent = `${latency.toFixed(1)} ms`;
    }
    return result.status === "success";
}
function onWorker({data:m}){
  if(m.type==="ready"){ready=true;$("modelStatus").textContent="AI ready • Resistor scanner v4";$("modelStatus").className="status ready";buttons();setStatus("Start scanner or upload an image.");return;}
  if(m.type==="fatal"){fatal(m.message);return;}
  if(!pending||m.id!==pending.id)return;
  const task=pending;pending=null;buttons();
  if(task.version!==generation){if(task.kind==="upload"&&uploadBitmap){uploadBitmap.close();uploadBitmap=null;}return;}
  if(m.type==="error"){if(task.kind==="upload"&&uploadBitmap){uploadBitmap.close();uploadBitmap=null;}if(trial)abortTrial("Trial cancelled: inference failed.");resetVisual();if(scanning)drawGuide(video.videoWidth,video.videoHeight);setStatus("Inference error: "+m.message);return;}
  if(m.type!=="result")return;
  const now=performance.now(), latency=now-task.start;
  const displayed=updateStable(m.decoded,latency,task,m.detections.find(d => d.class === "resistor"));
  $("diagnostics").textContent=`Selected: ${m.pass} | ${m.pass_count} CNN pass(es) | ${m.decoded.status}\n`+m.pass_details.map(p=>`${p.pass}: ${p.status} • ${p.detections.map(d=>`${d.class} ${Math.round(d.confidence*100)}%`).join("; ")||"none"}`).join("\n");
  if(task.kind==="live"){
    // Transparent boxes only, never a frozen copy of the video. Hide stale overlays.
    clearTimeout(overlayTimer);
    drawDetections(m.width,m.height,m.detections);
    overlayTimer = setTimeout(() => {
        previewCtx.clearRect(0, 0, preview.width, preview.height);
        drawGuide(video.videoWidth, video.videoHeight);
    }, 850);
    recentCompletions.push(now);recentCompletions=recentCompletions.filter(t=>now-t<=3000);
    if(recentCompletions.length>=2){const span=now-recentCompletions[0];if(span>0)$("inferenceFps").textContent=`AI: ${((recentCompletions.length-1)*1000/span).toFixed(1)} scans/s`;}
    if(trial && task.trialId===trial.id && now<=trial.deadline){trial.rows.push({timestamp:Date.now(),latency_ms:latency,worker_ms:m.worker_ms,status:m.decoded.status,resistance_ohms:m.decoded.resistance_ohms,band_count:m.decoded.band_count,displayed_success:displayed,selected_pass:m.pass,cnn_passes:m.pass_count});}
  } else {
    // Uploaded image is already drawn on preview; add boxes without erasing it.
    if(uploadBitmap){drawDetections(m.width,m.height,m.detections,uploadBitmap);uploadBitmap.close();uploadBitmap=null;}
  }
}
async function startScanner(){
  if(!ready||scanning||opening||pending)return;
  if(!navigator.mediaDevices?.getUserMedia){setStatus("Camera requires HTTPS or localhost.");return;}
  opening=true;const version=++generation;buttons();
  try{
    setStatus("Starting the rear camera...");
    const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
            facingMode: {ideal: "environment"},
            width: {ideal: 1920},
            height: {ideal: 1080},
            frameRate: {ideal: config.camera_target_fps}
        }
    });
    if(version!==generation){stream.getTracks().forEach(t=>t.stop());return;}
    cameraStream=stream;video.srcObject=stream;await video.play();if(version!==generation)return;
    const track=stream.getVideoTracks()[0];
    if (track.getCapabilities?.().focusMode?.includes("continuous")) {
        track.applyConstraints({advanced: [{focusMode: "continuous"}]}).catch(() => {});
    }
    if(version!==generation)return;
    const settings=track.getSettings();
    $("cameraInfo").textContent=`Camera: ${settings.width??video.videoWidth} × ${settings.height??video.videoHeight} • reported ${settings.frameRate??"unknown"} FPS`;
    stream.getVideoTracks()[0].addEventListener("ended",()=>{if(version===generation)stopScanner();});
    opening=false;scanning=true;placeholder.style.display="none";resetVisual();resetTelemetry();drawGuide(video.videoWidth,video.videoHeight);buttons();setStatus("Center the resistor inside the guide.");scheduleFrame(version);
  }catch(e){if(version===generation){stopScanner();setStatus("Camera error: "+e.message);}}
}
let uploadBitmap=null;
async function uploadImage(e){
  const file=e.target.files?.[0];e.target.value="";
  if(!file||!ready||pending||trial)return;
  stopScanner();const version=++generation;opening=true;buttons();
  try{
    uploadBitmap=await createImageBitmap(file);if(version!==generation){uploadBitmap.close();uploadBitmap=null;return;}
    placeholder.style.display="none";drawDetections(uploadBitmap.width,uploadBitmap.height,[],uploadBitmap);setStatus("Analyzing image...");
    await launch(uploadBitmap,version,"upload");
    if(!pending&&uploadBitmap){uploadBitmap.close();uploadBitmap=null;}
  }catch(err){if(uploadBitmap){uploadBitmap.close();uploadBitmap=null;}setStatus("Image error: "+err.message);}
  finally{opening=false;buttons();}
}
function abortTrial(message){clearTimeout(trialTimer);trial=null;$("benchmarkStatus").textContent=message;buttons();}
function beginTrial(){
  if(!scanning||trial)return;
  completedTrial=null; const start=performance.now();const s=cameraStream.getVideoTracks()[0].getSettings();
  trial={id:Date.now(),start,deadline:start+TRIAL_MS,rows:[],firstFrame:null,lastFrame:null,mode:bandMode.value,settings:s};
  $("benchmarkStatus").textContent="Recording 30 seconds — keep scanning and keep the app visible.";buttons();
  trialTimer=setTimeout(finishTrial,TRIAL_MS);
}
function finishTrial(){
  if(!trial)return;const t=trial;trial=null;
  if(!scanning||document.hidden||performance.now()-t.deadline>1000||t.rows.length<2){abortTrial("Trial invalid or too few scans; repeat.");return;}
  const a=t.firstFrame,b=t.lastFrame;
  const previewDuration=a&&b?(b.time-a.time)/1000:null;
  const presented=a&&b?b.frames-a.frames:null;
  const previewRate=previewDuration>0&&presented>=0?presented/previewDuration:null;
  completedTrial={...t,previewDuration,presented,previewRate};
  $("benchmarkStatus").textContent=`Complete: ${t.rows.length} scans in 30 s • preview ${previewRate===null?"N/A":previewRate.toFixed(1)+" FPS"}. Export CSV now.`;buttons();
}
function exportTrial(){
  if(!completedTrial||trial)return;const t=completedTrial;
  const rows=t.rows.map(r=>({...r,trial_id:t.id,trial_duration_s:30,preview_fps:t.previewRate,preview_duration_s:t.previewDuration,presented_frames:t.presented,camera_reported_fps:t.settings.frameRate??null,camera_width:t.settings.width??null,camera_height:t.settings.height??null,mode:t.mode,release:SCANNER_RELEASE,config_sha256:configHash,backend:"wasm-worker-1thread"}));
  const header=Object.keys(rows[0]);const csv=[header.join(","),...rows.map(r=>header.map(k=>r[k]??"").join(","))].join("\n");
  const url=URL.createObjectURL(new Blob([csv],{type:"text/csv"}));const a=document.createElement("a");a.href=url;a.download=`trial_${t.id}.csv`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
startBtn.addEventListener("click",startScanner);stopBtn.addEventListener("click",stopScanner);imageInput.addEventListener("change",uploadImage);
$("beginTrial").addEventListener("click",beginTrial);$("exportBenchmarkBtn").addEventListener("click",exportTrial);
window.addEventListener("pagehide",stopScanner);document.addEventListener("visibilitychange",()=>{if(document.hidden)stopScanner();});
if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("./sw.js", {updateViaCache: "none"}).catch(e => console.warn(e));
}
initialize();
