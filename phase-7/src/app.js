// VARIABLES      
const micBtn = document.getElementById('mic-btn');
micBtn.addEventListener("click", startRecording);

const statusText = document.getElementById('status-text');
const recText = document.getElementById('rec-text');
const jsonResult = document.getElementById('json-result');
const resultArea = document.getElementById('result-area');
const coldPathResults = document.getElementById('coldPathResults');
const audioPlayer = document.getElementById("audio-player")
const liveSpecBody = document.getElementById("live-spec-body")
const latencyBadge = document.getElementById("latency-badge")
const smoothingSlider = document.getElementById("smoothing-slider")
const smoothingReadout = document.getElementById("smoothing-readout")

// Web Audio API
// Get the current hostname (to solve switching between local and cloud deployment)
const host = window.location.host;

let sessionId = crypto.randomUUID();

// Find out the protocol
// …if on HTTPS/CloudFront, WSS is required
// …or else (on HTTP/local), WS is required
const protocol = window.location.protocol === 'https:' ? 'wss://' : 'ws://';

// Construct the URL
const wsUrl = `${protocol}${host}/ws?session_id=${sessionId}`;

console.log("Connecting to WebSocket at:", wsUrl);
const ws = new WebSocket(wsUrl);

let audioContext;
let micStream;


// liveStreamingBuffer will be used to store 32000 samples / 2 seconds of audio and then send it
let liveStreamingBuffer = [];

// offlineAudioBuffer caches the entire recording to make it available for cold path processing
let offlineAudioBuffer = [];

let currentTimelineData = []; // raw estimates as received from the backend, one entry per 200 ms
let timeCounter = 0; // will serve as time indicator and be increased by 0.2 for every chunk

let lockedT60ParamId = null;
let lockedC50ParamId = null;

// RECURSIVE AVERAGING (SMOOTHING)
// y[n] = α·y[n−1] + (1−α)·x[n], α in [0, 1); α = 0 disables smoothing
// smoothedTimelineData runs parallel to currentTimelineData and is always computed over the FULL history,
// so the filter state does not restart at the left edge of the rolling chart window
const ESTIMATE_INTERVAL_S = 0.2;
const MAX_SMOOTHING_ALPHA = 0.99;
const SMOOTHING_STORAGE_KEY = "bape.smoothingAlpha";
const SMOOTHED_KEYS = ["t60_params", "c50_params"];
let smoothingAlpha = loadSmoothingAlpha();
let smoothedTimelineData = [];

// charts show a rolling window while streaming and the full session once cold-path results are in
const CHART_HISTORY_POINTS = 50;
let showFullHistory = false;

// localStorage throws when storage is blocked (e.g. cookies disabled); smoothing then just isn't persisted
function loadSmoothingAlpha() {
    try {
        const stored = parseFloat(localStorage.getItem(SMOOTHING_STORAGE_KEY));
        return Number.isFinite(stored) ? Math.min(Math.max(stored, 0), MAX_SMOOTHING_ALPHA) : 0;
    } catch {
        return 0;
    }
}

function saveSmoothingAlpha(alpha) {
    try {
        localStorage.setItem(SMOOTHING_STORAGE_KEY, String(alpha));
    } catch { /* not persisted */ }
}

// one filter step per array element; nulls (non-finite values sanitized by the backend) hold the previous output
function smoothArray(prevSmoothed, raw, alpha) {
    return raw.map((x, i) => {
        const y = prevSmoothed ? prevSmoothed[i] : null;
        if (x === null || x === undefined) return y ?? null;
        if (y === null || y === undefined) return x; // initialise with the first valid value, not 0
        return alpha * y + (1 - alpha) * x;
    });
}

// returns a smoothed copy of a raw timeline window; the raw window is kept on .raw for the tooltip
function smoothWindow(prevSmoothed, rawWindow, alpha) {
    const smoothed = { ...rawWindow, raw: rawWindow };
    for (const key of SMOOTHED_KEYS) {
        smoothed[key] = smoothArray(prevSmoothed ? prevSmoothed[key] : null, rawWindow[key], alpha);
    }
    return smoothed;
}

function recomputeSmoothing() {
    smoothedTimelineData = [];
    let prev = null;
    for (const rawWindow of currentTimelineData) {
        prev = smoothWindow(prev, rawWindow, smoothingAlpha);
        smoothedTimelineData.push(prev);
    }
}

function updateSmoothingReadout() {
    if (smoothingAlpha === 0) {
        smoothingReadout.innerText = "Temporal smoothing: off";
        return;
    }
    // time constant of the first-order IIR filter at one estimate per 200 ms
    const tau = -ESTIMATE_INTERVAL_S / Math.log(smoothingAlpha);
    smoothingReadout.innerText = `Temporal smoothing: τ ≈ ${tau.toFixed(1)} s`;
}

smoothingSlider.value = smoothingAlpha;
updateSmoothingReadout();
smoothingSlider.addEventListener("input", () => {
    smoothingAlpha = Math.min(Math.max(parseFloat(smoothingSlider.value) || 0, 0), MAX_SMOOTHING_ALPHA);
    saveSmoothingAlpha(smoothingAlpha);
    updateSmoothingReadout();
    // re-apply the new α to the whole history so the plotted curve stays consistent
    recomputeSmoothing();
    redrawCharts();
});

function redrawCharts() {
    if (smoothedTimelineData.length === 0) return;
    const data = showFullHistory ? smoothedTimelineData : smoothedTimelineData.slice(-CHART_HISTORY_POINTS);
    drawChart(data, 't60_params', 't60-chart-container', 'T60 Decay (Seconds)');
    drawChart(data, 'c50_params', 'c50-chart-container', 'C50 Clarity (dB)');
}

// FREQUENCY BANDS
const bandLabels = [
  { freq: "125 Hz", desc: "Bass/Low-end" },
  { freq: "250 Hz", desc: "Lower-mid" },
  { freq: "500 Hz", desc: "Mids" },
  { freq: "1 kHz",  desc: "Reference Band" },
  { freq: "2 kHz",  desc: "Upper-mids" },
  { freq: "4 kHz",  desc: "Presence/Highs" },
  { freq: "8 kHz",  desc: "Brilliance" }
    ];

// COLOR SCHEME
// use D3 sequential color scheme,
// https://d3js.org/d3-scale-chromatic/sequential#interpolateWarm
const colorScale = d3.scaleSequential(d3.interpolateWarm)
    .domain([0, 6]); // 0 is 125Hz (Bass), 6 is 8kHz (Treble)

// Y-AXIS RANGE
// each chart either auto-scales to its data or uses a fixed interval entered by the user (persisted per chart)
const Y_RANGE_CONTROLS = {
    t60_params: { prefix: "t60", defaults: [0, 2] },    // seconds
    c50_params: { prefix: "c50", defaults: [-10, 30] }, // dB
};
const yRangeSettings = {};

// returns [min, max] if the chart is set to a valid fixed range, otherwise null (= auto-scaling)
function getFixedYDomain(paramKey) {
    const s = yRangeSettings[paramKey];
    if (!s || s.mode !== "fixed") return null;
    return Number.isFinite(s.min) && Number.isFinite(s.max) && s.min < s.max ? [s.min, s.max] : null;
}

function setupYRangeControls(paramKey) {
    const { prefix, defaults } = Y_RANGE_CONTROLS[paramKey];
    const modeSelect = document.getElementById(`${prefix}-yrange-mode`);
    const minInput = document.getElementById(`${prefix}-ymin`);
    const maxInput = document.getElementById(`${prefix}-ymax`);
    const storageKey = `bape.yRange.${paramKey}`;

    let stored = null;
    try { stored = JSON.parse(localStorage.getItem(storageKey)); } catch { /* not persisted */ }
    const settings = {
        mode: stored?.mode === "fixed" ? "fixed" : "auto",
        min: Number.isFinite(stored?.min) ? stored.min : defaults[0],
        max: Number.isFinite(stored?.max) ? stored.max : defaults[1],
    };
    yRangeSettings[paramKey] = settings;
    modeSelect.value = settings.mode;
    minInput.value = settings.min;
    maxInput.value = settings.max;

    const apply = () => {
        settings.mode = modeSelect.value;
        settings.min = parseFloat(minInput.value);
        settings.max = parseFloat(maxInput.value);
        const fixed = settings.mode === "fixed";
        minInput.disabled = !fixed;
        maxInput.disabled = !fixed;
        // an invalid interval (empty or min >= max) falls back to auto-scaling and is outlined in red
        const invalid = fixed && getFixedYDomain(paramKey) === null;
        for (const input of [minInput, maxInput]) {
            input.classList.toggle("ring-1", invalid);
            input.classList.toggle("ring-red-500", invalid);
        }
        try { localStorage.setItem(storageKey, JSON.stringify(settings)); } catch { /* not persisted */ }
        redrawCharts();
    };
    modeSelect.addEventListener("change", apply);
    minInput.addEventListener("input", apply);
    maxInput.addEventListener("input", apply);
    apply();
}
setupYRangeControls("t60_params");
setupYRangeControls("c50_params");

// SPECTROGRAM COLORMAP
// perceptually uniform colormaps; the bottom of the display range (−3σ and below, incl. −inf) maps to (near) black in magma
const SPECTROGRAM_COLORMAPS = { magma: d3.interpolateMagma, viridis: d3.interpolateViridis };
const COLORMAP_STORAGE_KEY = "bape.spectrogramColormap";
const colormapSelect = document.getElementById("spectrogram-colormap");
let spectrogramLut = null;            // 256 × RGB lookup table, indexed by the uint8 intensity
const lastSpectrogramPaints = new Map(); // canvasId -> { intensityAt, shape }, to repaint on colormap change

function buildColormapLut(name) {
    const interpolate = SPECTROGRAM_COLORMAPS[name] ?? d3.interpolateMagma;
    const lut = new Uint8ClampedArray(256 * 3);
    for (let i = 0; i < 256; i++) {
        const c = d3.rgb(interpolate(i / 255));
        lut[i * 3] = c.r;
        lut[i * 3 + 1] = c.g;
        lut[i * 3 + 2] = c.b;
    }
    return lut;
}

function setSpectrogramColormap(name) {
    const valid = name in SPECTROGRAM_COLORMAPS ? name : "magma";
    colormapSelect.value = valid;
    spectrogramLut = buildColormapLut(valid);
    try { localStorage.setItem(COLORMAP_STORAGE_KEY, valid); } catch { /* not persisted */ }
    for (const [canvasId, { intensityAt, shape }] of lastSpectrogramPaints) {
        paintSpectrogram(intensityAt, shape, canvasId);
    }
}

let storedColormap = null;
try { storedColormap = localStorage.getItem(COLORMAP_STORAGE_KEY); } catch { /* not persisted */ }
setSpectrogramColormap(storedColormap);
colormapSelect.addEventListener("change", () => setSpectrogramColormap(colormapSelect.value));

// RECORDING LOGIC
async function startRecording(){
    statusText.innerText = `Inference session started. First results in 4 seconds…`;
    let countDown = 3;        
    const countDownTimer = setInterval(() => {
        statusText.innerText = `Inference session started. First results in ${countDown} seconds…`;
        countDown--;
        if (countDown < 0) {
            clearInterval(countDownTimer);
            statusText.innerText = "Inference results streaming…";
        }
    }, 1000);

    // get the mic stream; disable the browser's voice processing (on by default), which alters
    // the reverberant decays the model estimates T60/C50 from
    micStream = await navigator.mediaDevices.getUserMedia({
        audio: {
            echoCancellation: false,
            noiseSuppression: false,
            autoGainControl: false
        }
    });
    // set mic to record at 16kHz sample rate
    audioContext = new AudioContext({sampleRate: 16000});
    // set mic stream as source
    const source = audioContext.createMediaStreamSource(micStream);
    // load external processor.js script into the AudioContext
    await audioContext.audioWorklet.addModule('processor.js');

    // create the node, which serves as a controller/processor to the processor; it's the actual interface
    const workletNode = new AudioWorkletNode(audioContext, 'real-time-audio-processor');

    // Listen for messages from processor.js
    workletNode.port.onmessage = function(event) {
        const rawFloats = event.data; // this is the left channel float32array defined in processor.js
        
        liveStreamingBuffer.push(...rawFloats);
        offlineAudioBuffer.push(...rawFloats);
    
        // If liveStreamingBuffer.length >= 3200 (0.2 seconds at 16kHz):
        if (liveStreamingBuffer.length >= 3200) {
            // cut the first 32000 samples from the chunk, if there is a remainder it stays in the liveStreamingBuffer
            const chunkToSend = liveStreamingBuffer.splice(0, 3200);
            // Convert liveStreamingBuffer into a new Float32Array
            const payload = new Float32Array(chunkToSend);
            // send it over the websocket connect
            ws.send(payload);
        }
    }
    // connect the node
    source.connect(workletNode);

    // change UI
    console.log("Recording started");
    micBtn.removeEventListener("click", startRecording);
    micBtn.addEventListener("click", stopRecording);
    recText.innerText = "Tap microphone again to stop recording.";
};

function stopRecording() {
    // Swap button listeners back to start mode
    micBtn.removeEventListener("click", stopRecording);
    micBtn.addEventListener("click", startRecording);
    recText.innerText = "Processing and uploading raw audio...";

    // Stop the microphone recording
    if (typeof micStream !== 'undefined') {
        micStream.getTracks().forEach(track => track.stop());
    }
    
    // Stop the audio processing environment
    if (typeof audioContext !== 'undefined' && audioContext.state !== 'closed') {
        audioContext.close();
        statusText.innerText = "Recording stream closed.";
        recText.innerText = "Reload page for new inference session.";
        micBtn.classList.add('hidden');
    }
    
    // Close the WebSocket connection to the server
    if (ws.readyState === WebSocket.OPEN) {
        ws.close();
    }

    // trigger cold-path upload
    uploadAndProcessRecording();
};

// UPLOAD AND PROCESS RECORDING ON STOP

async function uploadAndProcessRecording() {
    if (offlineAudioBuffer.length === 0) return;

    try {
        console.log("Encoding raw floats to 16-bit WAV …");
        const wavBlob = encodeWav(offlineAudioBuffer, 16000);

        console.log("Fetching presigned URLs …");
        const response = await fetch(`/api/presigned-urls?session_id=${sessionId}`);
        if (!response.ok) {
            throw new Error(`Failed to fetch presigned URLs: ${response.status} ${response.statusText}`);
        }
        const { session_id, upload_url, upload_object_key, wav_download_url, wav_download_key, spec_download_url, spec_download_key } = await response.json();
        
        console.log("Uploading WAV directly to S3...");
        await fetch(upload_url, {
            method: "PUT",
            headers: { "Content-Type": "audio/wav" },
            body: wavBlob
        });
        console.log(`SUCCESS: WAV uploaded to S3 for Session ID: ${session_id}`);
        

        console.log(`Polling S3 for cold path results…`);
        
        let ready = false;
        let attempt = 0;
        const maxAttempts = 8;
        
        while (attempt < maxAttempts ) {
            const check = await fetch(wav_download_url, { method: 'GET' });
            
            // if HTTP: 200: S3 has the file
            if (check.ok) {
                ready = true;
                break;
            }

            // if check does not return 200, calculate delay, sleep and initialize next attempt
            let delay = 1000 * Math.pow(1.5, attempt) + (Math.random() * 500);
            console.log(`Results not ready yet, retrying in ${Math.round(delay)}ms ….`);
            await new Promise(resolve => setTimeout(resolve, delay));
            attempt++;
        }

        if (ready) {
            console.log("Assets ready in S3, downloading cold path results…")
            
            // Catch results
            const processedWav = await fetch(wav_download_url, { method: 'GET' });
            const wavBlob = await processedWav.blob();
            // create a temporary blob URL that references the WAV audio data stored in memory
            const audioUrl = URL.createObjectURL(wavBlob);

            coldPathResults.classList.remove('hidden');
            liveSpecBody.classList.add('hidden');
            audioPlayer.src = audioUrl;

            const processedSpec = await fetch(spec_download_url, { method: 'GET' });
            const specJson = await processedSpec.json();

            // Pass JSON values directly to your existing canvas rendering functions
            renderSpectrogram(specJson.data, specJson.shape, "cold-path-spectrogram-canvas");

            // Re-render D3 charts with FULL session history (0s to end); also used by resize and slider redraws from now on
            showFullHistory = true;
            redrawCharts();

            // Reset Audio Buffer
            // Reset the buffer for the next session
            offlineAudioBuffer = [];
        }

        
    } catch (e) {
        console.error(`Cold-path upload failed:${e}`);
    }
}

// BUILD LEGEND
function buildLegend(paramKey) {
    // Clear the legend before redrawing to prevent duplicates on resize
    document.getElementById(`${paramKey}-legend`).innerHTML = "";

    // Loop through the data series
    bandLabels.forEach((band, index) => {

         // Create the Frequency Span (Bold)
        const freqLabel = document.createElement("span");
        freqLabel.className = "font-bold text-slate-200 group-hover:text-white";
        // parse bandLabels.frequ
        freqLabel.innerText = bandLabels[index].freq;

        freqLabel.innerText = band.freq;

        // Create the main Button Container
        const btn = document.createElement("button");
        btn.id = `btn-param-${paramKey}-${index}`;
        btn.className = "flex items-center space-x-3 text-xs p-2 rounded hover:bg-white/5 w-full text-left transition-all border border-transparent hover:border-slate-700 group";
            
        // Create the Color Dot
        const dot = document.createElement("div");
        dot.className = "w-3 h-3 rounded-full flex-shrink-0 shadow-lg shadow-black/50";
        dot.style.backgroundColor = colorScale(index);

        // Create a Wrapper DIV for the text (Flex Column)
        const textCol = document.createElement("div");
        textCol.className = "flex flex-col";

        // Create the Description Span (Small/Gray)
        const ctxLabel = document.createElement("span");
        ctxLabel.className = "text-[10px] text-slate-500 uppercase tracking-wider group-hover:text-slate-400";
        // parse bandLabels.desc
        ctxLabel.innerText = bandLabels[index].desc;

        // Attach text spans to the Wrapper Div
        textCol.appendChild(freqLabel);
        textCol.appendChild(ctxLabel);

        // Add Toggle Functionality
        // Helper function to isolate visually
        const isolateVisuals = (targetId) => {
            // FIX B: Restrict D3 selections strictly to the current chart container
            d3.select(`#${paramKey === 't60_params' ? 't60-chart-container' : 'c50-chart-container'}`)
              .selectAll(".parameter-group")
              .transition().duration(200).style("opacity", 0.05);

            // Isolate the focused line
            d3.select(`#${paramKey === 't60_params' ? 't60-chart-container' : 'c50-chart-container'}`)
              .selectAll(`.param-${targetId}`)
              .transition().duration(200).style("opacity", 1);

            // Dim parameter-specific buttons
            for (let i = 0; i < 7; i++) {
                const b = document.getElementById(`btn-param-${paramKey}-${i}`);
                if (b) {
                    if (i === targetId) {
                        b.classList.remove("opacity-40", "grayscale");
                        b.classList.add("border-slate-500");
                    } else {
                        b.classList.add("opacity-40", "grayscale");
                        b.classList.remove("border-slate-500");
                    }
                }
            }
        };

        // Helper function to reset visuals
        const resetVisuals = () => {
            // FIX C: Restrict reset selection to the current chart container
            d3.select(`#${paramKey === 't60_params' ? 't60-chart-container' : 'c50-chart-container'}`)
              .selectAll(".parameter-group")
              .transition().duration(200).style("opacity", 1);
            
            for (let i = 0; i < 7; i++) {
                const b = document.getElementById(`btn-param-${paramKey}-${i}`);
                if (b) {
                    b.classList.remove("opacity-40", "grayscale", "border-slate-500");
                }
            }
        };

        // Determine current lock state dynamically based on the parameter
        const getLockState = () => paramKey === 't60_params' ? lockedT60ParamId : lockedC50ParamId;
        const setLockState = (val) => {
            if (paramKey === 't60_params') lockedT60ParamId = val;
            else lockedC50ParamId = val;
        };

        btn.onmouseenter = () => { if (getLockState() === null) isolateVisuals(index); };
        btn.onmouseleave = () => { if (getLockState() === null) resetVisuals(); else isolateVisuals(getLockState()); };
        
        btn.onclick = () => {
            if (getLockState() === index) {
                setLockState(null);
                resetVisuals();
            } else {
                setLockState(index);
                isolateVisuals(index);
            }
        };

        btn.appendChild(dot);
        btn.appendChild(textCol);
        document.getElementById(`${paramKey}-legend`).append(btn);
    });
};
window.onload = () => {
    buildLegend('t60_params');
    buildLegend('c50_params');
};

// D3 visualisation
function drawChart(timelineData, paramKey, divContainerId, yAxisLabel) {
    const isT60 = paramKey === "t60_params";
    const tooltipSelector = `#${paramKey}-tooltip`;
    const tooltip = d3.select(tooltipSelector);

    const container = document.getElementById(divContainerId);

    const width = container.clientWidth;
    const height = container.clientHeight;

    // returns the time value from the seriesData.time array;left from an input x
    // https://d3js.org/d3-array/bisect#bisector_left
    const bisectTime = d3.bisector(d => d.time).left;

    const seriesData = [];
    const paramCount = 7;


    // 
    for (let p = 0; p < paramCount; p++) {
        const paramsAndIntervals = timelineData.map(d => {
            // BAPEs array has 21 items
            // param 0 uses indices 0,1,2 – param 1 uses 3,4,5 – …
            const paramArray = d[paramKey]; // smoothed values (identical to raw when α = 0)
            const rawArray = d.raw ? d.raw[paramKey] : paramArray;
            return {
                time: d.timestamp_step,
                low:  paramArray[p * 3], // Lower bound of confidence interval for parameter[p]
                val:  paramArray[p * 3 + 1], // Actual estimate of parameter[p]
                high: paramArray[p * 3 + 2], // Upper bound of confidence interval for parameter[p]
                rawVal: rawArray[p * 3 + 1] // unsmoothed estimate, shown in the tooltip
            };
        });
        // extend the last data point to show the tail end of the last result
        if (paramsAndIntervals.length > 0) {
            const lastPoint = paramsAndIntervals[paramsAndIntervals.length - 1];
            paramsAndIntervals.push({ ...lastPoint, time: lastPoint.time + 4 }); // Add the 4-second window
        }
    // add to seriesData
    seriesData.push({ id: p, values: paramsAndIntervals }); 
    }

    // Calculate global Min/Max across all series
    const allValues = seriesData.flatMap(s => s.values); // Flatten all 7 series into one big list
    // TO DO: calculating the true global min/max for entire (ended) recording should be delegated to a decoupled microservice

    // Clear previous chart and create svg container
    d3.select(`#${divContainerId}`).selectAll("svg").remove();

    const svg = d3.select(`#${divContainerId}`)
        .append("svg")
        .attr("width", width)
        .attr("height", height);

    // Define Scales (Scales translate data values, the INPUT DOMAIN, to screen values, the OUTPUT RANGE)
    // x-axis scale: time
    const xScale = d3.scaleLinear()
        .domain([d3.min(allValues, d => d.time), d3.max(allValues, d => d.time)]) // INPUT from min to max value from d.time
        .range([50, width - 20]); // OUTPUT starting at 50px and ending 20px before max width    
    
    // y-axis scale: estimates
    // fixed interval if the user set one, otherwise auto-scale:
    // pad by 10% of the value RANGE (not by multiplying min/max, which shrinks the domain for negative values such as C50 in dB)
    // d3.min/max ignore nulls; fall back to [0, 1] if every value is null
    let yDomain = getFixedYDomain(paramKey);
    if (!yDomain) {
        const yMin = d3.min(allValues, d => d.low) ?? 0;
        const yMax = d3.max(allValues, d => d.high) ?? 1;
        const yPad = (yMax - yMin) * 0.1 || Math.abs(yMax) * 0.1 || 1;
        yDomain = [yMin - yPad, yMax + yPad];
    }
    const yScale = d3.scaleLinear()
        .domain(yDomain)
        .range([height - 30, 20]); // OUTPUT starting at (max height - 30px), ending at 20px height
    
    // create an area chart with .low and .high; on top, create a line chart with the actual .val
    
    // create area generator
    // .defined() leaves gaps for null (non-finite) values instead of drawing them at 0
    const areaGenerator = d3.area()
        .defined(d => d.low != null && d.high != null)
        .x(d => xScale(d.time)) //get x-value from time step
        .y0(d => yScale(d.low)) //get lower bound confidence
        .y1(d => yScale(d.high)) //get upper bound confidence
        //optional line-smoothing
        .curve(d3.curveStepAfter); 

    //   create line generator
    const lineGenerator = d3.line()
        .defined(d => d.val != null)
        .x(d => xScale(d.time)) // take timestampe_step values and scale to x-axis
        .y(d => yScale(d.val)) // take BAPEs value at index[1]
        //optional line-smoothing
        .curve(d3.curveStepAfter); // was curveMonotoneX 


    // Layer the visualization

    // We visualize each of the 7 octave bands with a line graph for the timeline of actual estimates and an area chart for the timeline of the related confidence intervall
    // we use d.id as the selector for each group
    
    // clip lines/areas to the plot area, so values outside a fixed y-range don't spill over the axes
    const clipId = `${paramKey}-plot-clip`;
    svg.append("defs").append("clipPath")
        .attr("id", clipId)
        .append("rect")
        .attr("x", 50)
        .attr("y", 20)
        .attr("width", Math.max(0, width - 70))
        .attr("height", Math.max(0, height - 50));

    // Create groups for each frequency band
    const groups = svg.selectAll(".parameter-group")
        .data(seriesData)
        .enter()
        .append("g")
        .attr("class", d => `parameter-group param-${d.id}`) // class to toggle
        .attr("clip-path", `url(#${clipId})`);

    // Append area graph to each group
    groups.append("path")
        .attr("class", "confidence-area")
        .attr("d", d => areaGenerator(d.values)) // generator sources values.low and .high to generate area
        .attr("fill", d => colorScale(d.id))
        .attr("opacity", 0.2);

    // Append line graph to each group
    groups.append("path")
        .attr("class", "estimate-line")
        .attr("d", d => lineGenerator(d.values)) // generator sources values.low and .high to generate area
        .attr("stroke", d => colorScale(d.id))
        .attr("stroke-width", 2)
        .attr("fill", "none");

    // Invisible Overlay (Catches all mouse movements)

    // Dark mask for the left side
    const maskLeft = svg.append("rect")
        .attr("y", 20)
        .attr("height", height - 50)
        .attr("x", 50)   // Start at left margin
        .attr("width", 0)// add width when calculated on mousemove
        .attr("fill", "rgba(113,255, 195, 0.3)")
        .style("pointer-events", "none");

    // Dark mask for the right side
    const maskRight = svg.append("rect")
        .attr("y", 20)
        .attr("height", height - 50)
        .attr("x", width - 20)
        .attr("width", 0)
        .attr("fill", "rgba(113,255, 195, 0.3)")
        .style("pointer-events", "none");

    //Actual overlay
    svg.append("rect")
        .attr("width", width)
        .attr("height", height)
        .attr("fill", "none")
        .attr("pointer-events", "all")
        .on("mousemove", function(event) {
            // Read the lock state live (not the drawChart-time snapshot) so the tooltip
            // reflects a legend toggle immediately, even without a chart redraw.
            const liveLockedId = isT60 ? lockedT60ParamId : lockedC50ParamId;
            const activeBandId = liveLockedId !== null ? liveLockedId : 3;
            const [mouseX, _] = d3.pointer(event);
            const hoverTime = xScale.invert(mouseX) - 2;

            // Fetch focused frequency band
            const focusedFrequencyBand = seriesData.find(s => s.id === activeBandId);
            if (!focusedFrequencyBand) 
                return;

            // NEAREST-POINT LOOKUP VIA BISECTION
            // idx is the search result for the target value hoverTime over focusedFrequencyBand.values sorted by time…
            const idx = bisectTime(focusedFrequencyBand.values, hoverTime);
            // d0 is the index before idx 
            const d0 = focusedFrequencyBand.values[idx - 1];
            // d1 is the index after idx
            const d1 = focusedFrequencyBand.values[idx];

            const currentData = !d0 ? d1 : !d1 ? d0 // d0 and d1 can be undefined at the edges: hover before the first point > no d0; hover after the last point > no d1
                : (hoverTime - d0.time > d1.time - hoverTime) ? d1 : d0; //compares hoverTime - d0.time (gap to the earlier point) against d1.time - hoverTime (gap to the later point) and keeps whichever point is closer

            // If the data doesn't exist (e.g., ghost window at 2.0s), hide the tooltip and stop.
            if (!currentData) {
                tooltip.style("opacity", 0);
                return; 
            }

            // Position and Tooltip logic (using actual data time, no fallbacks)
            const windowStartX = xScale(currentData.time);
            const windowEndX = xScale(currentData.time + 4);
            const pointX = xScale(currentData.time + 2);
            // keep the tooltip inside the plot area, also when the value lies outside a fixed y-range
            const tooltipY = currentData.val != null ? Math.min(Math.max(yScale(currentData.val), 20), height - 30) : 20;
            tooltip
                .style("left", pointX + "px")
                .style("top", (tooltipY - 35) + "px")
                .style("opacity", 1);

            // Focus Masks
            // console.log("DEBUG INFO: Mouse X:", mouseX, "HoverTime:", hoverTime, "SnappedStart:", safeWindowStart);
            maskLeft
                .attr("x", 50)
                .attr("width", Math.max(0, windowStartX - 50));
            maskRight
                .attr("x", windowEndX)
                .attr("width", Math.max(0, (width - 20) - windowEndX));

            tooltip.select(".tt-header")
                .text(`${bandLabels[activeBandId].freq} (${bandLabels[activeBandId].desc})`);

            const fmt = (v, digits) => v == null ? "—" : v.toFixed(digits);
            const estimateLine = smoothingAlpha > 0
                ? `Estimate: ${fmt(currentData.val, 3)} (raw ${fmt(currentData.rawVal, 3)})<br>`
                : `Estimate: ${fmt(currentData.val, 3)}<br>`;
            tooltip.select(".tt-value")
                .html(
                estimateLine +
                `Interval: ${fmt(currentData.low, 2)} – ${fmt(currentData.high, 2)}<br><br>`+
                `Time: ${currentData.time.toFixed(1)} s - ${(currentData.time + 4).toFixed(1)} s`
                );
        })
        .on("mouseout", function() {
            tooltip.style("opacity", 0);
            maskLeft.attr("width", 0);
            maskRight.attr("width", 0);
            });
    
    // append grid/axes (background)
    // x-axis at bottom
    svg.append("g")
        .attr("transform", `translate(0, ${height - 30})`) // place at bottom
        .call(d3.axisBottom(xScale)) 

    // add x-axis label
    svg.append("text")
        .attr("text-anchor", "middle")
        .attr("x", width /2 )
        .attr("y", height) // Position it just below the axis
        .attr("class", "text-[10px] fill-slate-500 uppercase tracking-widest font-bold")
        .text("Time (Seconds)");


    // y-axis to the left
    svg.append("g")
        .attr("transform", `translate(50 ,0)`) // move right to keep margin
        .call(d3.axisLeft(yScale))

    // add y-axis label
    svg.append("text")
    .attr("transform", "rotate(-90)") 
    .attr("text-anchor", "middle")    
    .attr("x", -(height / 2)) 
    .attr("y", 15)    
    .attr("class", "text-[10px] fill-slate-500 uppercase tracking-widest font-bold")
    .text("BAPEs and Confidence");
}

// Spectrogram rendering
// Cold path: standardized float values (flat or 2D array), mapped from [-3, +3] to [0, 255]
// (the same mapping is applied server-side for the live spectrogram, see encode_spectrogram_u8 in main.py)
function renderSpectrogram(data, shape, canvasId) {
    const is2D = Array.isArray(data[0]);
    const numFrames = shape[1];
    paintSpectrogram((bin, frame) => {
        // Read value safely whether data is passed as flat Array or 2D Array
        const val = is2D ? data[bin][frame] : data[bin * numFrames + frame];
        // Normalize float [-3, +3] to colormap index [0, 255]
        const intensity = Math.floor(((val + 3) / 6) * 255);
        return Math.max(0, Math.min(255, intensity));
    }, shape, canvasId);
}

// Live (hot path): pre-quantized uint8 intensities, row-major [bin][frame]
function renderSpectrogramBytes(bytes, shape, canvasId) {
    const numFrames = shape[1];
    paintSpectrogram((bin, frame) => bytes[bin * numFrames + frame], shape, canvasId);
}

function decodeBase64ToBytes(b64) {
    const binary = atob(b64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) {
        bytes[i] = binary.charCodeAt(i);
    }
    return bytes;
}

// intensityAt(bin, frame) returns a colormap index in [0, 255]
function paintSpectrogram(intensityAt, shape, canvasId) {
    const visibleCanvas = document.getElementById(canvasId);
    if (!visibleCanvas) return;
    lastSpectrogramPaints.set(canvasId, { intensityAt, shape });
    const visibleCtx = visibleCanvas.getContext("2d");

    // Deconstruct dimensions (e.g., [16, 2001] for live, [16, 7200] for cold path)
    const [numBins, numFrames] = shape;

    // 1. Create offscreen buffer canvas matching exact data dimensions
    const offscreenCanvas = document.createElement("canvas");
    offscreenCanvas.width = numFrames;
    offscreenCanvas.height = numBins;
    const offscreenCtx = offscreenCanvas.getContext("2d");

    const imgData = offscreenCtx.createImageData(numFrames, numBins);

    for (let bin = 0; bin < numBins; bin++) {
        for (let frame = 0; frame < numFrames; frame++) {
            const intensity = intensityAt(bin, frame);

            // Flip row vertically so low frequencies sit at the bottom
            const flippedBin = numBins - 1 - bin;
            const pixelIndex = (flippedBin * numFrames + frame) * 4;
            
            const lutIndex = intensity * 3;
            imgData.data[pixelIndex]     = spectrogramLut[lutIndex];     // Red
            imgData.data[pixelIndex + 1] = spectrogramLut[lutIndex + 1]; // Green
            imgData.data[pixelIndex + 2] = spectrogramLut[lutIndex + 2]; // Blue
            imgData.data[pixelIndex + 3] = 255;                          // Alpha
        }
    }
    
    // Write image buffer to offscreen canvas
    offscreenCtx.putImageData(imgData, 0, 0);
    
    // 2. Upscale onto visible canvas using GPU Bilinear Filtering
    visibleCtx.clearRect(0, 0, visibleCanvas.width, visibleCanvas.height);
    visibleCtx.imageSmoothingEnabled = true;
    visibleCtx.imageSmoothingQuality = "high";
    visibleCtx.drawImage(offscreenCanvas, 0, 0, visibleCanvas.width, visibleCanvas.height);
}

// when websocket receives message
ws.onmessage = function(event) {
    // parse the data from the main.py backend, which is on the other end of the websocket connection
    const incomingData = JSON.parse(event.data);

    // render spectrogram: the full 4 s window the model received, as uint8/base64 (shape [16, 2001])
    if (incomingData.spectrogram_window) {
        const { shape, b64 } = incomingData.spectrogram_window;
        renderSpectrogramBytes(decodeBase64ToBytes(b64), shape, "spectrogram-canvas");
    }
    const t60Params = incomingData.t60_bapes.params[0].flat();
    const t60Quantiles = incomingData.t60_bapes.quantiles[0].flat();

    const c50Params = incomingData.c50_bapes.params[0].flat();
    const c50Quantiles = incomingData.c50_bapes.quantiles[0].flat();
    // drawChart(), the D3.js script, expects a time counter and two one-dimensional arrays (correct?)
    // main.py sends nested arrays like [[[val1, val2, val3]]]
    // grab the first bacth [0] and flatten to a 1D array
    const newWindow = {
        timestamp_step: timeCounter,
        time: `${timeCounter.toFixed(1)} – ${(timeCounter + 4).toFixed(1)} seconds`,

        t60_params: t60Params,
        t60_quantiles: t60Quantiles,
        
        c50_params: c50Params,
        c50_quantiles: c50Quantiles
    };

    // increase the time counter by 200ms for every websocket message
    timeCounter += 0.2;

    // streaming windows are pushed to the currentTimelineData array (raw) …
    currentTimelineData.push(newWindow);
    // … and one recursive-averaging step continues the smoothed timeline
    const prevSmoothed = smoothedTimelineData.length > 0 ? smoothedTimelineData[smoothedTimelineData.length - 1] : null;
    smoothedTimelineData.push(smoothWindow(prevSmoothed, newWindow, smoothingAlpha));

    // Log performance metrics
    console.log(`Inference took: ${incomingData.inference_time_ms} ms`);
    latencyBadge.innerText = `${incomingData.inference_time_ms} ms / inference`;

    // unhide result area
    resultArea.classList.remove('hidden');

    // peel spectrogram_window from incomingData for display in JSON result area (raw, unsmoothed values)
    const { spectrogram_window, ...rest } = incomingData;
    const displayData = {
        ...rest,
        t60_bapes: { params: rest.t60_bapes.params, quantiles: rest.t60_bapes.quantiles },
        c50_bapes: { params: rest.c50_bapes.params, quantiles: rest.c50_bapes.quantiles },
    };

    // display JSON in frontend
    jsonResult.innerText = JSON.stringify(displayData, null, 2);


    // as we stream every 200ms / 5 data points per second / at 5Hz, we instruct the D3 frontend to render 300 SVG paths per minute, which might lead to a lag
    // to prevent the DOM from breaking under the payload, redrawCharts() only renders the last CHART_HISTORY_POINTS (50) data points / 10 seconds while streaming
    redrawCharts();
};

// re-render D3 graphs on window resize
let resizeTimer;
window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(redrawCharts, 200);
});


// HELPER: Convert raw Float32 array to a 16-bit PCM WAV Blob, less loss than using the MediaRecorder compression
function encodeWav(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);

    /* RIFF identifier */
    writeString(view, 0, 'RIFF');
    /* file length */
    view.setUint32(4, 36 + samples.length * 2, true);
    /* RIFF type */
    writeString(view, 8, 'WAVE');
    /* format chunk identifier */
    writeString(view, 12, 'fmt ');
    /* format chunk length */
    view.setUint32(16, 16, true);
    /* sample format (raw PCM = 1) */
    view.setUint16(20, 1, true);
    /* channel count (Mono = 1) */
    view.setUint16(22, 1, true);
    /* sample rate */
    view.setUint32(24, sampleRate, true);
    /* byte rate (sample rate * block align) */
    view.setUint32(28, sampleRate * 2, true);
    /* block align */
    view.setUint16(32, 2, true);
    /* bits per sample (16) */
    view.setUint16(34, 16, true);
    /* data chunk identifier */
    writeString(view, 36, 'data');
    /* data chunk length */
    view.setUint32(40, samples.length * 2, true);

    // Scale float samples [-1.0, 1.0] to 16-bit signed integers [-32768, 32767]
    let offset = 44;
    for (let i = 0; i < samples.length; i++, offset += 2) {
        let s = Math.max(-1, Math.min(1, samples[i]));
        let val = s < 0 ? s * 0x8000 : s * 0x7FFF;
        view.setInt16(offset, val, true);
    }

    return new Blob([view], { type: 'audio/wav' });
}

function writeString(view, offset, string) {
    for (let i = 0; i < string.length; i++) {
        view.setUint8(offset + i, string.charCodeAt(i));
    }
}
