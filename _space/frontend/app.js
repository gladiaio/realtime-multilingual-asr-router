(() => {
  const micButton = document.getElementById("mic-button");
  const fileUploadInput = document.getElementById("file-upload");
  const fileStartButton = document.getElementById("file-start-button");
  const fileStopButton = document.getElementById("file-stop-button");
  const errorMessage = document.getElementById("error-message");
  const languagesInput = document.getElementById("languages");
  const vadDurationInput = document.getElementById("vad-duration");
  const languageSwitchThresholdInput = document.getElementById("language-switch-threshold");
  const demoAudio = document.getElementById("demo-audio");
  const demoRunButton = document.getElementById("demo-run-button");
  const demoSampleStatus = document.getElementById("demo-sample-status");
  const chunkSizeInfo = document.getElementById("chunk-size-info");
  const DEMO_SAMPLE_URL = "/static/samples/1min30s-multilingual.wav";
  const transcriptionOutputSelector = "#transcription-output";
  const transcriptionOutput = document.querySelector(transcriptionOutputSelector);

  const TARGET_SAMPLE_RATE = 16000;
  const CHUNK_MS = 50;
  const CHUNK_SAMPLES = Math.round((TARGET_SAMPLE_RATE * CHUNK_MS) / 1000);
  const PROCESSOR_BUFFER_SIZE = 4096;
  const MAX_AUDIO_QUEUE = 120;
  const MAX_TRANSCRIPTION_QUEUE = 200;
  const MESSAGE_TYPE_PARTIAL = "partial";
  const MESSAGE_TYPE_FINAL = "final";

  let audioContext = null;
  let mediaStream = null;
  let sourceNode = null;
  let processorNode = null;
  let isRecording = false;
  let isFileStreaming = false;
  let isFilePreparing = false;
  let isFileReady = false;
  let fileStreamToken = { cancelled: false };
  let filePrepToken = 0;
  let preparedFile = null;
  let preparedSamples = null;
  let sampleQueue = [];
  let chunkCount = 0;
  let ws = null;
  let wsCloseExpected = false;
  let lastReadyMessage = null;
  let finalLines = [];
  let currentPartialLine = null;

  /** @type {Float32Array[]} */
  window.audioChunkQueue = [];

  /** @type {function(Float32Array): void | null} */
  window.onAudioChunk = null;

  /** @type {Array<object>} */
  window.transcriptionMessageQueue = [];

  /**
   * Optional callback for incoming transcription messages.
   * @type {function(object): void | null}
   */
  window.onTranscriptionMessage = null;

  const pushCapped = (queue, item, maxSize) => {
    if (queue.length >= maxSize) {
      queue.shift();
    }
    queue.push(item);
  };

  const showError = (message) => {
    if (!errorMessage) {
      return;
    }
    errorMessage.textContent = message;
    errorMessage.hidden = false;
  };

  const clearError = () => {
    if (!errorMessage) {
      return;
    }
    errorMessage.textContent = "";
    errorMessage.hidden = true;
  };

  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  const resampleBuffer = (input, inputRate, outputRate) => {
    if (inputRate === outputRate) {
      return input;
    }
    const outputLength = Math.max(
      0,
      Math.round((input.length * outputRate) / inputRate)
    );
    if (outputLength === 0) {
      return new Float32Array(0);
    }
    const output = new Float32Array(outputLength);
    const rateRatio = inputRate / outputRate;
    for (let i = 0; i < outputLength; i += 1) {
      const position = i * rateRatio;
      const leftIndex = Math.floor(position);
      const rightIndex = Math.min(leftIndex + 1, input.length - 1);
      const weight = position - leftIndex;
      output[i] =
        input[leftIndex] + (input[rightIndex] - input[leftIndex]) * weight;
    }
    return output;
  };

  const handleChunk = (chunk) => {
    pushCapped(window.audioChunkQueue, chunk, MAX_AUDIO_QUEUE);
    if (typeof window.onAudioChunk === "function") {
      window.onAudioChunk(chunk);
    }
    chunkCount += 1;
    if (chunkCount % 10 === 0) {
      console.debug(
        `[mic] chunks=${chunkCount} samples=${chunk.length} rate=${TARGET_SAMPLE_RATE}`
      );
    }
  };

  const appendSamples = (samples) => {
    for (let i = 0; i < samples.length; i += 1) {
      sampleQueue.push(samples[i]);
    }
    while (sampleQueue.length >= CHUNK_SAMPLES) {
      const chunkSamples = sampleQueue.splice(0, CHUNK_SAMPLES);
      handleChunk(new Float32Array(chunkSamples));
    }
  };

  const resetBuffers = () => {
    sampleQueue = [];
    chunkCount = 0;
    window.audioChunkQueue.length = 0;
  };

  const resetTranscriptionBuffers = () => {
    window.transcriptionMessageQueue.length = 0;
    window.onTranscriptionMessage = null;
    lastReadyMessage = null;
    finalLines = [];
    currentPartialLine = null;
    renderTranscriptionOutput();
  };

  const parseLanguages = (value) =>
    value
      .split(",")
      .map((entry) => entry.trim())
      .filter((entry) => entry.length > 0);

  const parseVadDuration = (value) => {
    const parsed = Number(value);
    if (!Number.isFinite(parsed) || parsed <= 0) {
      return null;
    }
    return parsed;
  };

  const parseLanguageSwitchThreshold = (value) => {
    const parsed = Number(value);
    if (!Number.isFinite(parsed) || parsed < 0 || parsed > 1) {
      return null;
    }
    return parsed;
  };

  /**
   * Format a transcription message into terminal-style display format.
   * @param {object} message - Transcription message with type, language, text
   * @returns {string|null} Formatted line as "<lang>: <text>" or null if invalid/empty
   */
  const formatTranscriptionLine = (message) => {
    if (!message || (message.type !== MESSAGE_TYPE_PARTIAL && message.type !== MESSAGE_TYPE_FINAL)) {
      return null;
    }
    if (typeof message.language !== "string" || typeof message.text !== "string") {
      return null;
    }
    if (message.text.trim() === "") {
      return null;
    }
    return `${message.language}: ${message.text}`;
  };

  /**
   * Render all final lines and current partial to the transcription output element.
   * Updates textContent and auto-scrolls to bottom.
   */
  const renderTranscriptionOutput = () => {
    if (!transcriptionOutput) {
      return;
    }
    const lines = [...finalLines];
    if (currentPartialLine) {
      lines.push(currentPartialLine);
    }
    transcriptionOutput.textContent = lines.join("\n");
    transcriptionOutput.scrollTop = transcriptionOutput.scrollHeight;
  };

  /**
   * Register the transcription renderer callback.
   * Sets window.onTranscriptionMessage to handle partial/final messages.
   * Partials update current line; finals lock current line and create new line.
   */
  const registerTranscriptionRenderer = () => {
    window.onTranscriptionMessage = (message) => {
      const formattedLine = formatTranscriptionLine(message);
      if (!formattedLine) {
        return;
      }
      if (message.type === MESSAGE_TYPE_PARTIAL) {
        currentPartialLine = formattedLine;
        renderTranscriptionOutput();
        return;
      }
      if (message.type === MESSAGE_TYPE_FINAL) {
        finalLines.push(formattedLine);
        currentPartialLine = null;
        renderTranscriptionOutput();
      }
    };
    console.debug("[transcription] renderer registered");
  };

  const getWebSocketUrl = () => {
    if (window.location.protocol === "file:") {
      return "ws://localhost:8000/ws/transcribe";
    }
    const protocol = window.location.protocol === "https:" ? "wss" : "ws";
    return `${protocol}://${window.location.host}/ws/transcribe`;
  };

  const getLanguagesUrl = () => {
    if (window.location.protocol === "file:") {
      return "http://localhost:8000/languages";
    }
    return "/languages";
  };

  const getHealthUrl = () => {
    if (window.location.protocol === "file:") {
      return "http://localhost:8000/health";
    }
    return "/health";
  };

  const setConfigInputsDisabled = (disabled) => {
    if (languagesInput) {
      languagesInput.disabled = disabled;
    }
    if (vadDurationInput) {
      vadDurationInput.disabled = disabled;
    }
  };

  const refreshControlStates = () => {
    if (micButton) {
      micButton.disabled = isFileStreaming || isFilePreparing;
    }
    if (fileUploadInput) {
      fileUploadInput.disabled = isRecording || isFileStreaming || isFilePreparing;
    }
    if (fileStartButton) {
      fileStartButton.disabled =
        !isFileReady || isRecording || isFileStreaming || isFilePreparing;
    }
    if (fileStopButton) {
      fileStopButton.disabled = !isFileStreaming;
    }
    if (demoRunButton) {
      demoRunButton.disabled =
        isRecording || isFileStreaming || isFilePreparing;
    }
  };

  const loadAvailableLanguages = async () => {
    if (!languagesInput) {
      return;
    }
    try {
      const response = await fetch(getLanguagesUrl());
      if (!response.ok) {
        console.debug(
          `[languages] fetch failed status=${response.status} url=${response.url}`
        );
        return;
      }
      const payload = await response.json();
      if (!payload || !Array.isArray(payload.languages)) {
        console.debug("[languages] unexpected response shape", payload);
        return;
      }
      const codes = payload.languages
        .map((entry) =>
          entry && typeof entry.code === "string" ? entry.code.trim() : ""
        )
        .filter((code) => code.length > 0);
      if (codes.length === 0) {
        console.debug("[languages] no valid codes returned");
        return;
      }
      languagesInput.value = codes.join(",");
    } catch (error) {
      console.debug("[languages] fetch failed", error);
    }
  };

  const getWebSocketConfig = () => {
    const languagesValue = languagesInput ? languagesInput.value : "";
    const languages = parseLanguages(languagesValue);
    if (languages.length === 0) {
      showError("Please provide at least one language code.");
      return null;
    }
    const vadValue = vadDurationInput ? vadDurationInput.value : "";
    const vadDuration = parseVadDuration(vadValue);
    if (!vadDuration) {
      showError("VAD silence duration must be greater than 0.");
      return null;
    }
    const thresholdValue = languageSwitchThresholdInput
      ? languageSwitchThresholdInput.value
      : "";
    const languageSwitchThreshold = parseLanguageSwitchThreshold(thresholdValue);
    if (languageSwitchThreshold === null) {
      showError("Language switch confidence threshold must be between 0 and 1.");
      return null;
    }
    return {
      languages,
      vadSilenceDuration: vadDuration,
      languageSwitchConfidenceThreshold: languageSwitchThreshold,
    };
  };

  const handleTranscriptionMessage = (message) => {
    pushCapped(
      window.transcriptionMessageQueue,
      message,
      MAX_TRANSCRIPTION_QUEUE
    );
    if (typeof window.onTranscriptionMessage === "function") {
      window.onTranscriptionMessage(message);
    }
  };

  const handleWebSocketMessage = (event) => {
    if (typeof event.data !== "string") {
      return;
    }
    let payload = null;
    try {
      payload = JSON.parse(event.data);
    } catch (error) {
      showError("Received invalid JSON from server.");
      return;
    }
    if (!payload || typeof payload.type !== "string") {
      return;
    }
    if (payload.type === "ready") {
      lastReadyMessage = payload;
      console.debug("[ws] ready", payload);
      return;
    }
    if (payload.type === "error") {
      showError(payload.message || "Server error.");
      return;
    }
    handleTranscriptionMessage(payload);
  };

  const sendAudioChunk = (chunk) => {
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      return;
    }
    const buffer = chunk.buffer.slice(
      chunk.byteOffset,
      chunk.byteOffset + chunk.byteLength
    );
    if (buffer.byteLength % 4 !== 0) {
      console.warn("[ws] Dropping non-float32-aligned chunk.");
      return;
    }
    ws.send(buffer);
  };

  const connectWebSocket = (config) =>
    new Promise((resolve, reject) => {
      const url = getWebSocketUrl();
      const socket = new WebSocket(url);
      let opened = false;

      socket.onmessage = handleWebSocketMessage;
      socket.onerror = () => {
        if (wsCloseExpected) {
          return;
        }
        showError("WebSocket connection error.");
        if (!opened) {
          reject(new Error("WebSocket connection error."));
          return;
        }
        void stopActiveSession();
      };
      socket.onclose = (event) => {
        if (!opened) {
          if (wsCloseExpected) {
            return;
          }
          reject(new Error("WebSocket closed before ready."));
          return;
        }
        if (!wsCloseExpected) {
          showError(`WebSocket closed unexpectedly (code ${event.code}).`);
          void stopActiveSession();
        }
      };
      socket.onopen = () => {
        const startMessage = {
          type: "start",
          languages: config.languages,
          vad_silence_duration: config.vadSilenceDuration,
          language_switch_confidence_threshold: config.languageSwitchConfidenceThreshold,
        };
        socket.send(JSON.stringify(startMessage));
        opened = true;
        resolve(socket);
      };
    });

  const loadChunkSizeInfo = async () => {
    if (!chunkSizeInfo) {
      return;
    }
    try {
      const response = await fetch(getHealthUrl());
      if (!response.ok) {
        return;
      }
      const payload = await response.json();
      if (!payload || typeof payload.asr_chunk_size !== "number") {
        return;
      }
      chunkSizeInfo.textContent = `ASR chunk size: ${payload.asr_chunk_size}`;
    } catch {
      // ignore
    }
  };

  const stopWebSocket = () => {
    if (!ws) {
      return;
    }
    wsCloseExpected = true;
    if (ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "finished" }));
      ws.close(1000, "client finished");
    } else if (ws.readyState === WebSocket.CONNECTING) {
      ws.close();
    }
    ws = null;
    window.onAudioChunk = null;
  };

  async function stopFileStreaming() {
    isFileStreaming = false;
    fileStreamToken.cancelled = true;
    setConfigInputsDisabled(false);
    stopWebSocket();
    resetBuffers();
    preparedFile = null;
    preparedSamples = null;
    isFileReady = false;
    isFilePreparing = false;
    if (fileUploadInput) {
      // Allows selecting the same file again to re-run.
      fileUploadInput.value = "";
    }
    refreshControlStates();
  }

  async function stopActiveSession() {
    if (isRecording) {
      await stopRecording();
      return;
    }
    if (isFileStreaming) {
      await stopFileStreaming();
      return;
    }
    stopWebSocket();
  }

  const stopRecording = async () => {
    isRecording = false;
    micButton.textContent = "Start Recording";
    setConfigInputsDisabled(false);
    refreshControlStates();
    stopWebSocket();

    if (processorNode) {
      processorNode.onaudioprocess = null;
      processorNode.disconnect();
      processorNode = null;
    }
    if (sourceNode) {
      sourceNode.disconnect();
      sourceNode = null;
    }
    if (mediaStream) {
      mediaStream.getTracks().forEach((track) => track.stop());
      mediaStream = null;
    }
    if (audioContext) {
      await audioContext.close();
      audioContext = null;
    }
    resetBuffers();
    refreshControlStates();
  };

  const decodeFileTo16kMonoFloat32 = async (file) => {
    if (!file) {
      throw new Error("No file provided.");
    }
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    const decodeContext = new AudioContextClass();
    try {
      const data = await file.arrayBuffer();
      const audioBuffer = await decodeContext.decodeAudioData(data);

      // Mixdown to mono.
      let mono = audioBuffer.getChannelData(0);
      if (audioBuffer.numberOfChannels > 1) {
        const mixed = new Float32Array(audioBuffer.length);
        for (let ch = 0; ch < audioBuffer.numberOfChannels; ch += 1) {
          const channel = audioBuffer.getChannelData(ch);
          for (let i = 0; i < mixed.length; i += 1) {
            mixed[i] += channel[i];
          }
        }
        const scale = 1 / audioBuffer.numberOfChannels;
        for (let i = 0; i < mixed.length; i += 1) {
          mixed[i] *= scale;
        }
        mono = mixed;
      } else {
        mono = new Float32Array(mono);
      }

      return resampleBuffer(mono, audioBuffer.sampleRate, TARGET_SAMPLE_RATE);
    } finally {
      await decodeContext.close();
    }
  };

  const streamFloat32Realtime = async (samples, token) => {
    if (!samples || samples.length === 0) {
      return;
    }
    const chunkMs = (CHUNK_SAMPLES / TARGET_SAMPLE_RATE) * 1000;
    for (let offset = 0; offset < samples.length; offset += CHUNK_SAMPLES) {
      if (token.cancelled) {
        return;
      }
      const chunk = samples.subarray(offset, Math.min(offset + CHUNK_SAMPLES, samples.length));
      sendAudioChunk(chunk);
      await sleep(chunkMs);
    }
  };

  const startFileStreaming = async () => {
    if (isRecording || isFileStreaming) {
      showError("A session is already running. Stop it before starting a file stream.");
      return;
    }
    if (isFilePreparing) {
      showError("Please wait for the file to finish preparing.");
      return;
    }
    if (!isFileReady || !preparedSamples) {
      showError("Select a file and wait for it to be ready before starting.");
      return;
    }
    clearError();

    const wsConfig = getWebSocketConfig();
    if (!wsConfig) {
      return;
    }

    try {
      setConfigInputsDisabled(true);
      refreshControlStates();

      wsCloseExpected = false;
      resetTranscriptionBuffers();
      ws = await connectWebSocket(wsConfig);
      registerTranscriptionRenderer();

      isFileStreaming = true;
      fileStreamToken = { cancelled: false };
      refreshControlStates();
      const token = fileStreamToken;

      if (typeof window.onFileStreamStart === "function") {
        window.onFileStreamStart();
      }

      const samples16k = preparedSamples;
      const fileName = preparedFile ? preparedFile.name : "unknown";
      console.debug(
        `[file] ready name=${fileName} samples=${samples16k.length} rate=${TARGET_SAMPLE_RATE}`
      );

      // Stream at real-time pace so the user sees partial/final behavior like microphone input.
      await streamFloat32Realtime(samples16k, token);
    } catch (error) {
      showError(
        error && error.message ? `File streaming error: ${error.message}` : "File streaming failed."
      );
    } finally {
      // Always end the session cleanly unless caller already stopped it.
      if (isFileStreaming) {
        await stopFileStreaming();
      }
    }
  };

  const prepareFileForStreaming = async (file) => {
    if (!file) {
      return;
    }
    clearError();
    filePrepToken += 1;
    const currentToken = filePrepToken;
    isFilePreparing = true;
    isFileReady = false;
    preparedFile = null;
    preparedSamples = null;
    refreshControlStates();
    try {
      const samples16k = await decodeFileTo16kMonoFloat32(file);
      if (currentToken !== filePrepToken) {
        return;
      }
      preparedFile = file;
      preparedSamples = samples16k;
      isFileReady = true;
      console.debug(
        `[file] prepared name=${file.name} samples=${samples16k.length} rate=${TARGET_SAMPLE_RATE}`
      );
    } catch (error) {
      showError(
        error && error.message ? `File preparation error: ${error.message}` : "File preparation failed."
      );
    } finally {
      if (currentToken === filePrepToken) {
        isFilePreparing = false;
        refreshControlStates();
      }
    }
  };

  const startRecording = async () => {
    if (isRecording) {
      return;
    }
    clearError();

    const wsConfig = getWebSocketConfig();
    if (!wsConfig) {
      return;
    }

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError("Microphone access is not supported in this browser.");
      return;
    }

    try {
      setConfigInputsDisabled(true);
      micButton.disabled = true;
      refreshControlStates();
      wsCloseExpected = false;
      resetTranscriptionBuffers();
      ws = await connectWebSocket(wsConfig);
      window.onAudioChunk = sendAudioChunk;
      registerTranscriptionRenderer();

      const AudioContextClass = window.AudioContext || window.webkitAudioContext;
      audioContext = new AudioContextClass({ sampleRate: TARGET_SAMPLE_RATE });
      mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      sourceNode = audioContext.createMediaStreamSource(mediaStream);
      processorNode = audioContext.createScriptProcessor(
        PROCESSOR_BUFFER_SIZE,
        1,
        1
      );

      processorNode.onaudioprocess = (event) => {
        if (!isRecording) {
          return;
        }
        const inputData = event.inputBuffer.getChannelData(0);
        const inputCopy = new Float32Array(inputData);
        const resampled = resampleBuffer(
          inputCopy,
          audioContext.sampleRate,
          TARGET_SAMPLE_RATE
        );
        appendSamples(resampled);
      };

      sourceNode.connect(processorNode);
      processorNode.connect(audioContext.destination);

      isRecording = true;
      micButton.textContent = "Stop Recording";
      refreshControlStates();
      resetBuffers();
      console.debug(
        `[mic] started sampleRate=${audioContext.sampleRate} target=${TARGET_SAMPLE_RATE}`
      );
      if (audioContext.sampleRate !== TARGET_SAMPLE_RATE) {
        console.warn(
          `[mic] Browser using ${audioContext.sampleRate}Hz, resampling to ${TARGET_SAMPLE_RATE}Hz`
        );
      }
    } catch (error) {
      stopWebSocket();
      await stopRecording();
      showError(
        error && error.message
          ? `Microphone error: ${error.message}`
          : "Microphone access was denied or unavailable."
      );
    } finally {
      if (!isRecording) {
        setConfigInputsDisabled(false);
      }
      micButton.disabled = false;
      refreshControlStates();
    }
  };

  const toggleRecording = () => {
    if (isRecording) {
      void stopRecording();
    } else {
      void startRecording();
    }
  };

  if (micButton) {
    micButton.addEventListener("click", toggleRecording);
  } else {
    showError("Missing microphone button element.");
  }

  if (fileStartButton) {
    fileStartButton.addEventListener("click", () => {
      void startFileStreaming();
    });
  } else {
    showError("Missing file start button element.");
  }

  if (fileStopButton) {
    fileStopButton.addEventListener("click", () => {
      void stopFileStreaming();
    });
  } else {
    showError("Missing file stop button element.");
  }

  if (fileUploadInput) {
    fileUploadInput.addEventListener("change", (event) => {
      const input = event.target;
      const file = input && input.files && input.files[0] ? input.files[0] : null;
      if (!file) {
        return;
      }
      void prepareFileForStreaming(file);
    });
  } else {
    showError("Missing file upload element.");
  }

  const setDemoSampleStatus = (message, visible = true) => {
    if (!demoSampleStatus) {
      return;
    }
    demoSampleStatus.textContent = message;
    demoSampleStatus.hidden = !visible;
  };

  const runDemoTranscription = async () => {
    if (isRecording || isFileStreaming || isFilePreparing) {
      showError("Stop the current session before running the demo.");
      return;
    }
    clearError();
    setDemoSampleStatus("Loading demo…");
    if (demoRunButton) {
      demoRunButton.disabled = true;
    }
    try {
      const response = await fetch(DEMO_SAMPLE_URL);
      if (!response.ok) {
        setDemoSampleStatus("Demo audio unavailable on this server.");
        return;
      }
      const blob = await response.blob();
      const file = new File([blob], "1min30s-multilingual.wav", {
        type: blob.type || "audio/wav",
      });
      await prepareFileForStreaming(file);
      if (!isFileReady || !preparedSamples) {
        setDemoSampleStatus("Demo could not be prepared.");
        return;
      }

      window.onFileStreamStart = () => {
        if (!demoAudio) {
          return;
        }
        demoAudio.currentTime = 0;
        const playPromise = demoAudio.play();
        if (playPromise && typeof playPromise.catch === "function") {
          playPromise.catch((error) => {
            console.debug("[demo] audio play failed", error);
          });
        }
      };

      setDemoSampleStatus("Transcribing demo (audio playing)…");
      await startFileStreaming();
      setDemoSampleStatus("Demo transcription finished.");
    } catch (error) {
      console.debug("[demo] run failed", error);
      setDemoSampleStatus(
        error && error.message ? `Demo failed: ${error.message}` : "Demo failed."
      );
    } finally {
      window.onFileStreamStart = null;
      if (demoRunButton) {
        demoRunButton.disabled = false;
      }
      refreshControlStates();
    }
  };

  if (demoRunButton) {
    demoRunButton.addEventListener("click", () => {
      void runDemoTranscription();
    });
  }

  if (demoAudio) {
    demoAudio.addEventListener("error", () => {
      setDemoSampleStatus("Demo audio file missing on server.");
    });
  }

  refreshControlStates();
  void loadAvailableLanguages();
  void loadChunkSizeInfo();
})();

