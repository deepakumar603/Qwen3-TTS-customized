const state = {
  cloneFile: null,
  recorders: {},
  output: null,
};

function $(id) {
  return document.getElementById(id);
}

function showError(id, message) {
  const el = $(id);
  el.hidden = !message;
  el.textContent = message || "";
}

function setBusy(button, busy, idleLabel) {
  button.disabled = busy;
  button.textContent = busy ? "Working…" : idleLabel;
}

async function parseError(response) {
  try {
    const data = await response.json();
    return data.detail || JSON.stringify(data);
  } catch {
    return await response.text();
  }
}

function fillLanguages(select, languages) {
  const values = ["Auto", ...(languages || []).filter((lang) => String(lang).toLowerCase() !== "auto")];
  select.innerHTML = values
    .map((lang) => {
      const label = lang === "Auto" ? "Auto" : lang.charAt(0).toUpperCase() + lang.slice(1);
      return `<option value="${lang}">${label}</option>`;
    })
    .join("");
}

function encodeWav(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeString = (offset, text) => {
    for (let i = 0; i < text.length; i += 1) view.setUint8(offset + i, text.charCodeAt(i));
  };
  writeString(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeString(8, "WAVE");
  writeString(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, "data");
  view.setUint32(40, samples.length * 2, true);
  let offset = 44;
  for (let i = 0; i < samples.length; i += 1) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}

async function startRecorder(kind) {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const context = new AudioContext();
  const source = context.createMediaStreamSource(stream);
  const processor = context.createScriptProcessor(4096, 1, 1);
  const chunks = [];
  processor.onaudioprocess = (event) => {
    chunks.push(new Float32Array(event.inputBuffer.getChannelData(0)));
  };
  source.connect(processor);
  processor.connect(context.destination);
  state.recorders[kind] = { stream, context, source, processor, chunks };
  $(`${kind}-record`).disabled = true;
  $(`${kind}-stop`).disabled = false;
  $(`${kind}-record-status`).textContent = "Recording…";
}

async function stopRecorder(kind) {
  const rec = state.recorders[kind];
  if (!rec) return null;
  rec.processor.disconnect();
  rec.source.disconnect();
  rec.stream.getTracks().forEach((track) => track.stop());
  const length = rec.chunks.reduce((sum, chunk) => sum + chunk.length, 0);
  const samples = new Float32Array(length);
  let offset = 0;
  rec.chunks.forEach((chunk) => {
    samples.set(chunk, offset);
    offset += chunk.length;
  });
  const blob = encodeWav(samples, rec.context.sampleRate);
  await rec.context.close();
  const file = new File([blob], `${kind}-recording.wav`, { type: "audio/wav" });
  state.recorders[kind] = null;
  $(`${kind}-record`).disabled = false;
  $(`${kind}-stop`).disabled = true;
  $(`${kind}-record-status`).textContent = "Recording ready";
  return file;
}

function bindPreview(kind, file) {
  const preview = $(`${kind}-preview`);
  if (!file) {
    preview.hidden = true;
    preview.removeAttribute("src");
    return;
  }
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

async function playWav(audioEl, response, downloadBtn) {
  const blob = await response.blob();
  state.output = blob;
  audioEl.src = URL.createObjectURL(blob);
  audioEl.hidden = false;
  downloadBtn.hidden = false;
  await audioEl.play().catch(() => {});
}

function setStatus(ok, message) {
  const el = $("status");
  el.classList.toggle("ready", ok);
  el.classList.toggle("error", !ok);
  el.classList.remove("loading");
  el.title = message;
  el.dataset.tooltip = message;
  el.setAttribute("aria-label", message);
}

function bindStatusTooltip() {
  const el = $("status");
  const show = () => el.classList.add("show-tooltip");
  const hide = () => el.classList.remove("show-tooltip");
  el.addEventListener("mouseenter", show);
  el.addEventListener("mouseleave", hide);
  el.addEventListener("focus", show);
  el.addEventListener("blur", hide);
}

async function loadHealth() {
  const response = await fetch("/api/health");
  const data = await response.json();
  const message = data.ok
    ? `Ready · ${data.checkpoint} · ${data.device} · ${data.dtype}`
    : "Model is not ready";
  setStatus(Boolean(data.ok), message);
  fillLanguages($("clone-language"), data.languages);
}

$("clone-audio").addEventListener("change", (event) => {
  state.cloneFile = event.target.files[0] || null;
  bindPreview("clone", state.cloneFile);
});

$("clone-record").addEventListener("click", () => startRecorder("clone").catch((err) => showError("clone-error", err.message)));

$("clone-stop").addEventListener("click", async () => {
  state.cloneFile = await stopRecorder("clone");
  bindPreview("clone", state.cloneFile);
});

$("clone-xvec").addEventListener("change", () => {
  $("clone-ref-text").required = !$("clone-xvec").checked;
});

$("clone-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  showError("clone-error", "");
  const file = state.cloneFile;
  if (!file) {
    showError("clone-error", "Upload or record a reference clip first.");
    return;
  }
  const form = new FormData();
  form.append("text", $("clone-text").value);
  form.append("language", $("clone-language").value);
  form.append("ref_text", $("clone-ref-text").value);
  form.append("x_vector_only", $("clone-xvec").checked ? "true" : "false");
  form.append("ref_audio", file);
  setBusy($("clone-submit"), true, "Generate");
  try {
    const response = await fetch("/api/clone", { method: "POST", body: form });
    if (!response.ok) throw new Error(await parseError(response));
    await playWav($("clone-output"), response, $("clone-download"));
  } catch (err) {
    showError("clone-error", err.message);
  } finally {
    setBusy($("clone-submit"), false, "Generate");
  }
});

$("clone-download").addEventListener("click", () => {
  if (!state.output) return;
  downloadBlob(state.output, "cloned-output.wav");
});

bindStatusTooltip();
loadHealth().catch((err) => {
  setStatus(false, err.message);
});
