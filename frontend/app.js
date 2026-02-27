// ============================================================
// Date Wingman — Frontend Client
// Plays 6 pre-recorded videos of Kishan on a date.
// DEMO_MODE: hardcoded emotions + suggestions after each video.
// LIVE MODE: Modulate analyzes video audio for real emotion
//   detection, Groq generates real suggestions via backend.
// Both modes: video plays -> suggestion + emotion -> user speaks
//   -> VAD detects silence -> auto-advance to next video.
// ============================================================

const WS_URL = `ws://${window.location.host}/ws/audio`;

// ---- DOM refs ----
const screenSelect = document.getElementById("screen-select");
const screenCall = document.getElementById("screen-call");
const personaVideo = document.getElementById("persona-video");
const scenarioBadge = document.getElementById("scenario-badge");
const scenarioEmoji = document.getElementById("scenario-emoji");
const scenarioNameEl = document.getElementById("scenario-name");
const nudgeContainer = document.getElementById("nudge-container");
const nudgeContent = document.getElementById("nudge-content");
const transcriptBar = document.getElementById("transcript-bar");
const transcriptText = document.getElementById("transcript-text");
const statusText = document.getElementById("status-text");
const micActiveDot = document.getElementById("mic-active-dot");
const emotionBadge = document.getElementById("emotion-badge");
const emotionLabel = document.getElementById("emotion-label");
const btnEnd = document.getElementById("btn-end");
const btnMicToggle = document.getElementById("btn-mic-toggle");
const micToggleIcon = document.getElementById("mic-toggle-icon");
const demoPrompt = document.getElementById("demo-prompt");
const demoPromptText = document.getElementById("demo-prompt-text");

// ---- State ----
let ws = null;
let nudgeTimer = null;
let currentScenario = null;
let isDemoMode = false;
let demoStep = 0;

// ---- VAD (Voice Activity Detection) state ----
let vadStream = null;
let vadAudioCtx = null;
let vadAnalyser = null;
let vadSource = null;
let vadInterval = null;
let vadSpeechStarted = false;
let vadSpeechStartTime = 0;
let vadSilenceStartTime = 0;
let vadPaused = false;

// ---- Live mode state ----
let lastLiveTranscript = "";
let lastLiveEmotion = "";
let lastLiveEmotionScore = 0;
let lastLiveEmotionCategory = "neutral";
let lastLiveNudgeReceived = false;
let lastLiveStepComplete = false;

// VAD tuning constants
const VAD_RMS_THRESHOLD = 0.015;     // RMS level to count as "speech"
const VAD_SILENCE_DURATION = 1800;   // ms of silence after speech to trigger advance
const VAD_MIN_SPEECH_DURATION = 800; // ms minimum speech to prevent noise triggers
const VAD_POLL_INTERVAL = 60;        // ms between RMS checks

const CATEGORY_META = {
    warning: { icon: "\u26A0\uFE0F", label: "WARNING" },
    tip:     { icon: "\uD83D\uDCA1", label: "TIP" },
    boost:   { icon: "\uD83D\uDE80", label: "BOOST" },
    insight: { icon: "\uD83D\uDD2E", label: "INSIGHT" },
};

// Map Modulate emotion labels to display color classes
const EMOTION_DISPLAY = {
    // Positive emotions -> green
    Excited: "positive", Happy: "positive", Proud: "positive",
    Affectionate: "positive", Amused: "positive", Confident: "positive",
    Interested: "positive", Hopeful: "positive", Relieved: "positive", Calm: "positive",
    // Neutral -> gray
    Neutral: "neutral", Surprised: "neutral",
    // Negative emotions -> red
    Confused: "negative", Tired: "negative", Bored: "negative", Concerned: "negative",
    Disappointed: "negative", Anxious: "negative", Stressed: "negative",
    Frustrated: "negative", Afraid: "negative", Ashamed: "negative",
    Sad: "negative", Disgusted: "negative", Angry: "negative", Contemptuous: "negative",
};

const MAX_NUDGES = 2;

// ============================================================
// DEMO SCRIPT — pre-recorded video steps with suggestions
// ============================================================

const DEMO_SCRIPT = [
    {
        video: "/videos/1.MOV",
        transcript: "This place is really nice and quiet, and not too crowded.",
        emotion: "Calm",
        emotionScore: 0.3,
        emotionCategory: "positive",
        suggestion: "He\u2019s feeling calm, reply back with agreement. And maybe ask about how he got here.",
        category: "tip",
    },
    {
        video: "/videos/2.MOV",
        transcript: "So much! I\u2019m still annoyed about the parking. You know, I circled the block like five times.",
        emotion: "Frustrated",
        emotionScore: -0.6,
        emotionCategory: "negative",
        suggestion: "He seems annoyed, try to relate with him and make him feel heard.",
        category: "warning",
    },
    {
        video: "/videos/3.MOV",
        transcript: "Right! And when I finally walked in here I tried acting all casual but walked right into a planter.",
        emotion: "Amused",
        emotionScore: 0.7,
        emotionCategory: "positive",
        suggestion: "They\u2019re coming from a POV of humour and not complaining. Try to joke about it.",
        category: "boost",
    },
    {
        video: "/videos/4.MOV",
        transcript: "Umm, why would I apologize to a plant?",
        emotion: "Confused",
        emotionScore: -0.3,
        emotionCategory: "negative",
        suggestion: "They seem confused about your previous statement. Clear it up with them.",
        category: "insight",
    },
    {
        video: "/videos/5.MOV",
        transcript: "Food and Music. I love going out and trying new places, and raving on the weekends.",
        emotion: "Excited",
        emotionScore: 0.9,
        emotionCategory: "positive",
        suggestion: "Looks like they really like talking about hobbies. Go ahead and tell them about yours.",
        category: "boost",
    },
    {
        video: "/videos/6.MOV",
        transcript: "That\u2019s awesome. Also, thank you for being patient, I thought me coming late would ruin the vibe.",
        emotion: "Relieved",
        emotionScore: 0.4,
        emotionCategory: "positive",
        suggestion: "They sound relieved. Provide them with some assurance.",
        category: "tip",
    },
];

// ============================================================
// INIT — check config on page load
// ============================================================

(async function init() {
    try {
        const resp = await fetch("/api/config");
        const config = await resp.json();
        isDemoMode = config.demo_mode === true;
    } catch (e) {
        console.warn("Could not fetch config, defaulting to non-demo mode");
    }
})();

// ============================================================
// SCREEN NAVIGATION
// ============================================================

function showScreen(id) {
    document.querySelectorAll(".screen").forEach((s) => s.classList.remove("active"));
    document.getElementById(id).classList.add("active");
}

// ============================================================
// SCENARIO START — called from HTML onclick
// ============================================================

window.startScenario = async function (scenario) {
    currentScenario = scenario;

    // Request mic FIRST — must happen inside user gesture (this click) for Chrome to allow it
    if (!vadStream) {
        try {
            vadStream = await navigator.mediaDevices.getUserMedia({
                audio: { echoCancellation: true, noiseSuppression: true },
            });
            console.log("Mic permission granted for VAD");
        } catch (err) {
            console.warn("Mic permission denied:", err);
        }
    }

    if (isDemoMode && scenario === "demo") {
        startDemoMode();
        return;
    }

    // Live mode — same 6 videos but with real Modulate analysis + Groq suggestions
    if (!isDemoMode && scenario === "demo") {
        startLiveMode();
        return;
    }
};

// ============================================================
// DEMO MODE — video playback with scripted suggestions
// ============================================================

function startDemoMode() {
    showScreen("screen-call");
    scenarioEmoji.textContent = "\uD83C\uDFAD";
    scenarioNameEl.textContent = "Barney";

    demoStep = 0;
    demoPrompt.classList.add("hidden");
    nudgeContent.innerHTML = "";
    nudgeContainer.classList.remove("active");

    // Show mic toggle button
    vadPaused = false;
    micToggleIcon.textContent = "\u23F8";
    btnMicToggle.classList.remove("hidden", "mic-paused");

    updateStatus("live");
    transcriptBar.classList.add("active");
    transcriptText.textContent = "Starting demo\u2026";

    // Small delay so the screen transition feels smooth
    setTimeout(() => playDemoStep(0), 600);
}

function playDemoStep(index) {
    if (index >= DEMO_SCRIPT.length) {
        showDemoComplete();
        return;
    }

    demoStep = index;
    const step = DEMO_SCRIPT[index];

    // Clear previous suggestion and prompt
    nudgeContent.innerHTML = "";
    nudgeContainer.classList.remove("active");
    demoPrompt.classList.add("hidden");

    // Reset emotion to neutral while video loads
    updateEmotion("Neutral", 0.0, "neutral");
    transcriptText.textContent = "Kishan is speaking\u2026";

    // Set video source and play
    personaVideo.src = step.video;
    personaVideo.load();

    personaVideo.oncanplay = () => {
        personaVideo.play().catch((err) => {
            console.error("Video play failed:", err);
            transcriptText.textContent = "Click anywhere to continue";
            const playOnClick = () => {
                personaVideo.play();
                document.removeEventListener("click", playOnClick);
            };
            document.addEventListener("click", playOnClick, { once: true });
        });
    };

    // When video finishes, show transcript + emotion + suggestion
    personaVideo.onended = () => {
        onDemoVideoEnded(step);
    };
}

function onDemoVideoEnded(step) {
    // Update emotion badge to reflect Kishan's detected emotion
    updateEmotion(step.emotion, step.emotionScore, step.emotionCategory);

    // Show the suggestion as a nudge card
    handleNudge({
        category: step.category,
        message: step.suggestion,
        confidence: 0.9,
    });

    // Show Kishan's spoken line as a transcript prompt (only in demo-prompt, not transcript-bar)
    demoPromptText.textContent = step.transcript;
    demoPrompt.classList.remove("hidden");
    transcriptText.textContent = ""; // clear to avoid duplicate

    // Start mic VAD to detect when user finishes speaking, then auto-advance
    startVADListening();
}

function showDemoComplete() {
    nudgeContent.innerHTML = "";
    demoPrompt.classList.add("hidden");

    // Show completion card
    handleNudge({
        category: "boost",
        message: "Demo complete! All 6 conversation exchanges finished. Great job showcasing the emotional range.",
        confidence: 1.0,
    });

    transcriptText.textContent = "Demo finished";
    updateEmotion("Happy", 0.8, "positive");
}

window.advanceDemo = function () {
    stopVADListening();
    const nextIndex = demoStep + 1;

    if (isDemoMode) {
        playDemoStep(nextIndex);
    } else {
        // Live mode
        playLiveStep(nextIndex);
    }
};

// Keyboard shortcut: Space or Enter to advance (fallback if VAD fails)
document.addEventListener("keydown", (e) => {
    if (currentScenario !== "demo") return;
    if (e.code === "Space" || e.code === "Enter") {
        // Only advance if a video has ended (prompt is visible)
        if (!demoPrompt.classList.contains("hidden")) {
            e.preventDefault();
            window.advanceDemo();
        }
    }
});

// ============================================================
// LIVE MODE — same 6 videos with real Modulate + Groq analysis
// ============================================================

function startLiveMode() {
    showScreen("screen-call");
    scenarioEmoji.textContent = "\uD83C\uDFAD";
    scenarioNameEl.textContent = "Barney";

    demoStep = 0;
    demoPrompt.classList.add("hidden");
    nudgeContent.innerHTML = "";
    nudgeContainer.classList.remove("active");

    // Show mic toggle button
    vadPaused = false;
    micToggleIcon.textContent = "\u23F8";
    btnMicToggle.classList.remove("hidden", "mic-paused");

    // Reset live transcript tracking
    lastLiveTranscript = "";
    lastLiveEmotion = "";
    lastLiveEmotionScore = 0;
    lastLiveEmotionCategory = "neutral";

    updateStatus("connecting");
    transcriptBar.classList.add("active");
    transcriptText.textContent = "Connecting to Modulate\u2026";

    // Open WebSocket to backend
    ws = new WebSocket(WS_URL);
    ws.binaryType = "arraybuffer";

    ws.onopen = () => {
        console.log("Live mode: WebSocket connected");
        updateStatus("live");
        transcriptText.textContent = "Starting\u2026";
        // Start first video after connection is ready
        setTimeout(() => playLiveStep(0), 600);
    };
    ws.onmessage = (e) => handleServerMessage(JSON.parse(e.data));
    ws.onerror = (err) => {
        console.error("WebSocket error:", err);
        updateStatus("error", "Connection error");
        transcriptText.textContent = "Connection error \u2014 check console";
    };
    ws.onclose = (e) => {
        console.log("WebSocket closed:", e.code, e.reason);
    };
}

function playLiveStep(index) {
    if (index >= DEMO_SCRIPT.length) {
        showLiveComplete();
        return;
    }

    demoStep = index;
    const step = DEMO_SCRIPT[index];

    // Clear previous suggestion and prompt
    nudgeContent.innerHTML = "";
    nudgeContainer.classList.remove("active");
    demoPrompt.classList.add("hidden");

    // Reset live transcript/nudge tracking for this step
    lastLiveTranscript = "";
    lastLiveEmotion = "";
    lastLiveEmotionScore = 0;
    lastLiveEmotionCategory = "neutral";
    lastLiveNudgeReceived = false;
    lastLiveStepComplete = false;

    // Tell backend to analyze this video step (backend has the video files locally)
    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "start_step", index: index }));
        console.log(`Live mode: sent start_step for index ${index}`);
    }

    // Reset emotion to neutral while video loads
    updateEmotion("Neutral", 0.0, "neutral");
    transcriptText.textContent = "Kishan is speaking\u2026";

    // Set video source and play
    personaVideo.src = step.video;
    personaVideo.load();

    personaVideo.oncanplay = () => {
        personaVideo.play().catch((err) => {
            console.error("Video play failed:", err);
            transcriptText.textContent = "Click anywhere to continue";
            const playOnClick = () => {
                personaVideo.play();
                document.removeEventListener("click", playOnClick);
            };
            document.addEventListener("click", playOnClick, { once: true });
        });
    };

    // When video finishes, stop audio capture and show results
    personaVideo.onended = () => {
        onLiveVideoEnded(step);
    };
}

function onLiveVideoEnded(step) {
    // Backend is analyzing the video audio independently (batch API).
    // Results (transcript + nudge) may have already arrived, or may still be in flight.
    // Wait for step_complete signal from backend, or timeout after 10s.

    if (lastLiveStepComplete) {
        // Backend already finished — show results immediately
        showLiveStepResults(step);
        return;
    }

    // Show "analyzing" state while we wait
    transcriptText.textContent = "Analyzing\u2026";

    const POLL_INTERVAL = 200;
    const MAX_WAIT = 10000;
    let waited = 0;

    const pollTimer = setInterval(() => {
        waited += POLL_INTERVAL;

        if (lastLiveStepComplete || waited >= MAX_WAIT) {
            clearInterval(pollTimer);
            if (!lastLiveStepComplete) {
                console.warn(`Live step ${demoStep}: timed out waiting for backend (${MAX_WAIT}ms)`);
            }
            showLiveStepResults(step);
        }
    }, POLL_INTERVAL);
}

function showLiveStepResults(step) {
    // Use live-detected emotion if available, otherwise fallback to hardcoded
    const emotion = lastLiveEmotion || step.emotion;
    const emotionScore = lastLiveEmotion ? lastLiveEmotionScore : step.emotionScore;
    const emotionCategory = lastLiveEmotion ? lastLiveEmotionCategory : step.emotionCategory;

    // Update emotion badge
    updateEmotion(emotion, emotionScore, emotionCategory);

    // If no nudge arrived from the backend, show hardcoded fallback
    if (!lastLiveNudgeReceived) {
        console.log(`Live step ${demoStep}: no nudge received, using hardcoded fallback`);
        handleNudge({
            category: step.category,
            message: step.suggestion,
            confidence: 0.9,
        });
    }

    // Show Kishan's spoken line — use Modulate transcript if available, else hardcoded
    const transcript = lastLiveTranscript || step.transcript;
    demoPromptText.textContent = transcript;
    demoPrompt.classList.remove("hidden");
    transcriptText.textContent = ""; // clear to avoid duplicate

    // Start mic VAD to detect when user finishes speaking, then auto-advance
    startVADListening();
}

function showLiveComplete() {
    nudgeContent.innerHTML = "";
    demoPrompt.classList.add("hidden");

    handleNudge({
        category: "boost",
        message: "Session complete! All 6 conversation exchanges finished with live emotion analysis.",
        confidence: 1.0,
    });

    transcriptText.textContent = "Session finished";
    updateEmotion("Happy", 0.8, "positive");
}

// ============================================================
// VOICE ACTIVITY DETECTION (VAD)
// Listens to mic, detects speech then silence -> auto-advance
// ============================================================

async function startVADListening() {
    stopVADListening(); // clean up any previous session

    // Don't start if paused
    if (vadPaused) {
        updateMicStatus("paused");
        return;
    }

    // If no mic stream available, we can't do VAD
    if (!vadStream) {
        console.warn("No mic stream for VAD — use Space/Enter to advance");
        statusText.textContent = "No mic — press Space";
        return;
    }

    try {
        vadAudioCtx = new AudioContext();
        if (vadAudioCtx.state === "suspended") {
            await vadAudioCtx.resume();
        }

        vadSource = vadAudioCtx.createMediaStreamSource(vadStream);
        vadAnalyser = vadAudioCtx.createAnalyser();
        vadAnalyser.fftSize = 2048;
        vadAnalyser.smoothingTimeConstant = 0.3;
        vadSource.connect(vadAnalyser);

        // Reset VAD state
        vadSpeechStarted = false;
        vadSpeechStartTime = 0;
        vadSilenceStartTime = 0;

        const dataArray = new Float32Array(vadAnalyser.fftSize);

        // Update status to show we're listening
        updateMicStatus("waiting");

        vadInterval = setInterval(() => {
            vadAnalyser.getFloatTimeDomainData(dataArray);

            // Compute RMS
            let sumSq = 0;
            for (let i = 0; i < dataArray.length; i++) {
                sumSq += dataArray[i] * dataArray[i];
            }
            const rms = Math.sqrt(sumSq / dataArray.length);
            const now = Date.now();

            if (rms >= VAD_RMS_THRESHOLD) {
                // Sound detected
                vadSilenceStartTime = 0;
                if (!vadSpeechStarted) {
                    vadSpeechStarted = true;
                    vadSpeechStartTime = now;
                    updateMicStatus("listening");
                }
            } else {
                // Silence
                if (vadSpeechStarted) {
                    if (vadSilenceStartTime === 0) {
                        vadSilenceStartTime = now;
                    }

                    const speechDuration = vadSilenceStartTime - vadSpeechStartTime;
                    const silenceDuration = now - vadSilenceStartTime;

                    if (speechDuration >= VAD_MIN_SPEECH_DURATION && silenceDuration >= VAD_SILENCE_DURATION) {
                        // User finished speaking — advance
                        console.log(`VAD: speech ${speechDuration}ms, silence ${silenceDuration}ms -> advance`);
                        updateMicStatus("live");
                        window.advanceDemo();
                        return; // advanceDemo calls stopVADListening
                    }
                }
            }
        }, VAD_POLL_INTERVAL);

    } catch (err) {
        console.warn("VAD setup failed:", err);
        statusText.textContent = "Mic error — press Space";
    }
}

function stopVADListening() {
    if (vadInterval) {
        clearInterval(vadInterval);
        vadInterval = null;
    }
    if (vadSource) {
        try { vadSource.disconnect(); } catch (e) { /* ignore */ }
        vadSource = null;
    }
    if (vadAnalyser) {
        vadAnalyser = null;
    }
    if (vadAudioCtx) {
        try { vadAudioCtx.close(); } catch (e) { /* ignore */ }
        vadAudioCtx = null;
    }
    vadSpeechStarted = false;
    vadSpeechStartTime = 0;
    vadSilenceStartTime = 0;
    // Note: we intentionally keep vadStream alive so we don't re-prompt mic permission each step
}

// ---- Mic status helpers ----
function updateMicStatus(state) {
    if (state === "waiting") {
        statusText.textContent = "Your turn \u2014 speak";
        micActiveDot.className = "w-2.5 h-2.5 bg-yellow-500 rounded-full animate-pulse";
    } else if (state === "listening") {
        statusText.textContent = "Listening\u2026";
        micActiveDot.className = "w-2.5 h-2.5 bg-green-500 rounded-full animate-pulse";
    } else if (state === "paused") {
        statusText.textContent = "Mic paused";
        micActiveDot.className = "w-2.5 h-2.5 bg-gray-500 rounded-full";
    } else {
        statusText.textContent = "Live";
        micActiveDot.className = "w-2.5 h-2.5 bg-green-500 rounded-full";
    }
}

// ---- Mic toggle (pause/resume VAD) ----
window.toggleMic = function () {
    if (vadPaused) {
        // Resume
        vadPaused = false;
        micToggleIcon.textContent = "\u23F8"; // pause icon
        btnMicToggle.classList.remove("mic-paused");
        // If we were in the middle of a step (prompt visible), restart VAD
        if (!demoPrompt.classList.contains("hidden")) {
            startVADListening();
        } else {
            updateMicStatus("live");
        }
    } else {
        // Pause
        vadPaused = true;
        micToggleIcon.textContent = "\u25B6"; // play/resume icon
        btnMicToggle.classList.add("mic-paused");
        stopVADListening();
        updateMicStatus("paused");
    }
};

// ============================================================
// END SESSION
// ============================================================

window.endSession = async function () {
    await teardown();
    showScreen("screen-select");
};

// ============================================================
// TEARDOWN
// ============================================================

async function teardown() {
    // Stop demo video if playing
    if (personaVideo.src) {
        personaVideo.pause();
        personaVideo.removeAttribute("src");
        personaVideo.load();
    }

    if (ws) { ws.close(); ws = null; }

    // Reset UI
    transcriptText.textContent = "";
    transcriptBar.classList.remove("active");
    nudgeContainer.classList.remove("active");
    nudgeContent.innerHTML = "";
    demoPrompt.classList.add("hidden");
    btnMicToggle.classList.add("hidden");
    stopVADListening();
    // Release VAD mic stream on full teardown
    if (vadStream) { vadStream.getTracks().forEach((t) => t.stop()); vadStream = null; }
    if (nudgeTimer) { clearTimeout(nudgeTimer); nudgeTimer = null; }
}

// ============================================================
// STATUS UPDATES
// ============================================================

function updateStatus(state, detail) {
    if (state === "connecting") {
        statusText.textContent = "Connecting\u2026";
        micActiveDot.className = "w-2.5 h-2.5 bg-yellow-500 rounded-full animate-pulse";
    } else if (state === "live") {
        statusText.textContent = "Live";
        micActiveDot.className = "w-2.5 h-2.5 bg-green-500 rounded-full";
    } else if (state === "error") {
        statusText.textContent = detail || "Error";
        micActiveDot.className = "w-2.5 h-2.5 bg-red-500 rounded-full";
    } else {
        statusText.textContent = "Ready";
        micActiveDot.className = "w-2.5 h-2.5 bg-gray-500 rounded-full";
    }
}

// ============================================================
// HANDLE SERVER MESSAGES (transcript + nudge)
// ============================================================

function handleServerMessage(msg) {
    if (msg.type === "transcript") {
        handleTranscript(msg);
    } else if (msg.type === "nudge") {
        if (!isDemoMode) {
            lastLiveNudgeReceived = true;
            // If the nudge includes a Groq-inferred emotion (better than Modulate's "Neutral"),
            // update our tracked emotion so showLiveStepResults uses it
            if (msg.detected_emotion && msg.detected_emotion !== "Neutral") {
                lastLiveEmotion = msg.detected_emotion;
                lastLiveEmotionScore = msg.detected_emotion_score || 0;
                lastLiveEmotionCategory = msg.detected_emotion_category || "neutral";
                updateEmotion(lastLiveEmotion, lastLiveEmotionScore, lastLiveEmotionCategory);
            }
        }
        handleNudge(msg);
    } else if (msg.type === "step_complete") {
        lastLiveStepComplete = true;
    } else if (msg.type === "error") {
        console.error("Server error:", msg.message);
        updateStatus("error", msg.message);
    }
}

function handleTranscript(msg) {
    // In live mode, track the latest transcript/emotion from Modulate for this step
    if (!isDemoMode) {
        lastLiveTranscript = msg.text;
        lastLiveEmotion = msg.emotion;
        lastLiveEmotionScore = msg.emotion_score;
        lastLiveEmotionCategory = msg.emotion_category;
    }
    // Show the transcript text while video is playing
    transcriptText.textContent = msg.text;
    updateEmotion(msg.emotion, msg.emotion_score, msg.emotion_category);
}

function updateEmotion(emotion, score, category) {
    // Map to color class: positive (green), negative (red), neutral (gray)
    const colorClass = EMOTION_DISPLAY[emotion] || category || "neutral";
    emotionBadge.className = "ar-emotion " + colorClass;

    const scoreStr = score !== undefined ? ` ${score > 0 ? "+" : ""}${score.toFixed(2)}` : "";
    emotionLabel.textContent = emotion.toUpperCase() + scoreStr;
}

function handleNudge(msg) {
    const meta = CATEGORY_META[msg.category] || CATEGORY_META.tip;
    const confidencePct = Math.round((msg.confidence || 0) * 100);

    const card = document.createElement("div");
    card.className = `nudge-card ${msg.category}`;
    card.innerHTML = `
        <div class="nudge-header">
            <span class="nudge-icon">${meta.icon}</span>
            <span class="nudge-category">${meta.label}</span>
        </div>
        <div class="nudge-message">${msg.message}</div>
        <div class="nudge-confidence">
            <div class="confidence-bar-bg">
                <div class="confidence-bar-fill" style="width: ${confidencePct}%"></div>
            </div>
            <span class="confidence-label">${confidencePct}%</span>
        </div>
    `;

    // Add new bubble at bottom (newer messages at bottom)
    nudgeContent.appendChild(card);
    nudgeContainer.classList.add("active");

    // Animate out oldest bubbles (from top) when we exceed max
    const cards = nudgeContent.querySelectorAll(".nudge-card:not(.exiting)");
    if (cards.length > MAX_NUDGES) {
        const toRemove = cards.length - MAX_NUDGES;
        for (let i = 0; i < toRemove; i++) {
            cards[i].classList.add("exiting");
            cards[i].addEventListener("animationend", () => cards[i].remove());
        }
    }

    // In demo/live scenario mode, don't auto-hide nudges (they stay until advance)
    if (currentScenario === "demo") return;

    // Keep panel visible while nudges arrive; auto-hide after 20s of silence
    if (nudgeTimer) clearTimeout(nudgeTimer);
    nudgeTimer = setTimeout(() => {
        nudgeContainer.classList.remove("active");
        setTimeout(() => { nudgeContent.innerHTML = ""; }, 600);
    }, 20000);
}

// Dismiss nudge panel on click (non-scenario mode only)
nudgeContainer.addEventListener("click", () => {
    if (currentScenario === "demo") return;
    if (nudgeTimer) clearTimeout(nudgeTimer);
    nudgeContainer.classList.remove("active");
    setTimeout(() => { nudgeContent.innerHTML = ""; }, 600);
});
