// Browser side of the development web-call page: one ACS VoIP call from this browser to the
// agent's ACS identity. The call reaches the service exactly like a phone call (IncomingCall).
import { CallClient } from "@azure/communication-calling";
import { AzureCommunicationTokenCredential } from "@azure/communication-common";

let callAgent = null;
let call = null;

// Voice-level meters for the page (who is speaking). Optional: if the browser refuses any part of
// it, the call itself is unaffected and levels() just returns nulls.
let audioCtx = null;
let micStream = null;
let sinkEl = null; // Chrome only feeds a remote WebRTC stream to WebAudio while it is attached somewhere
const meters = {};

async function attachMeter(name, stream) {
  audioCtx = audioCtx || new AudioContext();
  if (audioCtx.state === "suspended") await audioCtx.resume();
  const analyser = audioCtx.createAnalyser();
  analyser.fftSize = 512;
  audioCtx.createMediaStreamSource(stream).connect(analyser);
  meters[name] = { analyser, data: new Uint8Array(analyser.fftSize) };
}

function level(name) {
  const m = meters[name];
  if (!m) return null;
  m.analyser.getByteTimeDomainData(m.data);
  let sum = 0;
  for (const v of m.data) sum += ((v - 128) / 128) ** 2;
  return Math.min(1, Math.sqrt(sum / m.data.length) * 4); // ~0 silence .. 1 loud speech
}

async function watchAgentAudio() {
  try {
    const remote = call && call.remoteAudioStreams[0];
    if (!remote || meters.agent) return;
    const stream = await remote.getMediaStream();
    sinkEl = new Audio();
    sinkEl.muted = true; // the SDK plays the call audio itself; this element only keeps the stream flowing
    sinkEl.srcObject = stream;
    sinkEl.play().catch(() => {});
    await attachMeter("agent", stream);
  } catch (err) {
    console.warn("agent level meter unavailable", err);
  }
}

async function start(session, onState) {
  const client = new CallClient();
  const credential = new AzureCommunicationTokenCredential(session.token);
  callAgent = await client.createCallAgent(credential, { displayName: "Web test caller" });
  const devices = await client.getDeviceManager();
  const access = await devices.askDevicePermission({ audio: true, video: false });
  if (!access.audio) {
    throw new Error("microphone permission denied");
  }
  call = callAgent.startCall([{ communicationUserId: session.agent_id }], {});
  call.on("stateChanged", () => {
    if (call.state === "Connected") watchAgentAudio();
    onState(call.state, call.callEndReason);
  });
  call.on("remoteAudioStreamsUpdated", watchAgentAudio);
  onState(call.state);
  try {
    micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    await attachMeter("caller", micStream);
  } catch (err) {
    console.warn("caller level meter unavailable", err);
  }
}

async function hangUp() {
  try {
    if (call && call.state !== "Disconnected") await call.hangUp();
  } finally {
    if (callAgent) await callAgent.dispose();
    call = null;
    callAgent = null;
    if (micStream) micStream.getTracks().forEach((t) => t.stop());
    micStream = null;
    if (sinkEl) sinkEl.srcObject = null;
    sinkEl = null;
    delete meters.agent;
    delete meters.caller;
    if (audioCtx) await audioCtx.close().catch(() => {});
    audioCtx = null;
  }
}

async function toggleMute() {
  if (!call) return false;
  if (call.isMuted) await call.unmute();
  else await call.mute();
  return call.isMuted;
}

function levels() {
  return { agent: level("agent"), caller: level("caller") };
}

window.OrbitaWebCall = { start, hangUp, toggleMute, levels };
