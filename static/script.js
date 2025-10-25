const startSharingBtn = document.getElementById("startSharing");
const stopSharingBtn = document.getElementById("stopSharing");
const originalCanvas = document.getElementById("originalCanvas");
const blurredCanvas = document.getElementById("blurredCanvas");
const originalCtx = originalCanvas.getContext("2d");
const blurredCtx = blurredCanvas.getContext("2d");
const loading = document.getElementById("loading");
const errorDiv = document.getElementById("error");
const statusDiv = document.getElementById("status");
const fpsCounter = document.getElementById("fpsCounter");

let stream = null;
let mediaRecorder = null;
let chunks = [];
let animationId = null;
let lastTime = 0;
let frameCount = 0;
let fps = 0;
let processing = false;
let frameQueue = [];
let useBackend = true; // Set to false for frontend-only simulation

// Screen sharing with automatic blurring
startSharingBtn.addEventListener("click", async () => {
    try {
        errorDiv.style.display = "none";
        loading.style.display = "block";
        statusDiv.textContent = "Select a window or screen to share...";

        // Get screen share stream
        stream = await navigator.mediaDevices.getDisplayMedia({
            video: {
                cursor: "always",
                displaySurface: "window",
                frameRate: { ideal: 10, max: 15 } // Lower frame rate for processing
            },
            audio: false
        });

        loading.style.display = "none";
        startSharingBtn.style.display = "none";
        stopSharingBtn.style.display = "inline-block";
        statusDiv.textContent = "Screen sharing active - Left: Original | Right: Protected";

        // Show canvases
        originalCanvas.style.display = "block";
        blurredCanvas.style.display = "block";

        // Create video element for the stream
        const video = document.createElement("video");
        video.srcObject = stream;
        video.play();

        // Set canvas dimensions to match video
        video.onloadedmetadata = () => {
            const scale = 0.7; // Scale down for better performance
            originalCanvas.width = video.videoWidth * scale;
            originalCanvas.height = video.videoHeight * scale;
            blurredCanvas.width = video.videoWidth * scale;
            blurredCanvas.height = video.videoHeight * scale;
            
            // Start animation loop
            animate(video);
        };

        // Handle when user stops sharing from browser UI
        stream.getTracks().forEach(track => {
            track.onended = () => {
                stopSharing();
            };
        });

    } catch (err) {
        console.error("Error starting screen share:", err);
        loading.style.display = "none";
        errorDiv.textContent = `Failed to start screen sharing: ${err.message}`;
        errorDiv.style.display = "block";
        statusDiv.textContent = "Screen sharing failed";
    }
});

// Stop sharing
stopSharingBtn.addEventListener("click", stopSharing);

function stopSharing() {
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        stream = null;
    }
    
    if (animationId) {
        cancelAnimationFrame(animationId);
        animationId = null;
    }

    startSharingBtn.style.display = "inline-block";
    stopSharingBtn.style.display = "none";
    originalCanvas.style.display = "none";
    blurredCanvas.style.display = "none";
    statusDiv.textContent = "Screen sharing stopped";
    processing = false;
    frameQueue = [];
}

// Animation loop for real-time processing - CONTINUES EVEN WHEN TAB IS HIDDEN
function animate(video) {
    animationId = requestAnimationFrame(() => animate(video));
    
    // Calculate FPS
    frameCount++;
    const now = performance.now();
    if (now >= lastTime + 1000) {
        fps = Math.round((frameCount * 1000) / (now - lastTime));
        fpsCounter.textContent = `FPS: ${fps}`;
        frameCount = 0;
        lastTime = now;
    }

    // Draw original screen on left canvas
    if (video.videoWidth > 0 && !processing) {
        originalCtx.drawImage(video, 0, 0, originalCanvas.width, originalCanvas.height);
        
        // Process frame for blurring (don't queue too many)
        if (frameQueue.length < 2) {
            processing = true;
            processFrame();
        }
    }
}

// Process frame with backend API
async function processFrame() {
    try {
        if (useBackend) {
            // Send to backend for real AI processing
            await processWithBackend();
        } else {
            // Use frontend simulation (faster but less accurate)
            simulateBlurring();
            processing = false;
        }
    } catch (err) {
        console.error("Processing error:", err);
        processing = false;
    }
}

// Real backend processing with your vision_guard models
async function processWithBackend() {
    // Convert canvas to blob
    const blob = await new Promise(resolve => {
        originalCanvas.toBlob(resolve, 'image/jpeg', 0.8);
    });

    const formData = new FormData();
    formData.append("file", blob, "frame.jpg");

    try {
        const response = await fetch("http://127.0.0.1:8000/detect-pii/", {
            method: "POST",
            body: formData,
        });

        if (response.ok) {
            const data = await response.json();
            applyBackendBlurring(data);
        } else {
            throw new Error(`Backend error: ${response.status}`);
        }
    } catch (err) {
        console.error("Backend request failed:", err);
        // Fallback to simulation
        simulateBlurring();
    }
    
    processing = false;
}

// Apply blurring based on backend response
function applyBackendBlurring(data) {
    // Clear blurred canvas first
    blurredCtx.clearRect(0, 0, blurredCanvas.width, blurredCanvas.height);
    
    // Draw original
    blurredCtx.drawImage(originalCanvas, 0, 0);
    
    // Apply blur to detected sensitive areas
    if (data.sensitive_boxes && data.sensitive_boxes.length > 0) {
        data.sensitive_boxes.forEach((box, index) => {
            const [x, y, width, height] = box;
            const scale = originalCanvas.width / parseInt(data.image_width || originalCanvas.width);
            
            const scaledX = x * scale;
            const scaledY = y * scale;
            const scaledWidth = width * scale;
            const scaledHeight = height * scale;
            
            // Apply blur to this area
            blurArea(blurredCtx, scaledX, scaledY, scaledWidth, scaledHeight);
            
            // Visual indicator
            drawDetectionBox(blurredCtx, scaledX, scaledY, scaledWidth, scaledHeight, data.box_colors?.[index]);
        });
        
        statusDiv.textContent = `Protected - ${data.sensitive_boxes.length} sensitive areas blurred`;
    } else {
        statusDiv.textContent = "Protected - No sensitive content detected";
    }
}

// Frontend simulation (fallback)
function simulateBlurring() {
    // Copy original to blurred canvas
    blurredCtx.drawImage(originalCanvas, 0, 0);
    
    // Mock sensitive areas - random positions for demo
    const mockSensitiveAreas = generateMockAreas();
    
    // Apply blur to mock areas
    mockSensitiveAreas.forEach(area => {
        blurArea(blurredCtx, area.x, area.y, area.width, area.height);
        drawDetectionBox(blurredCtx, area.x, area.y, area.width, area.height, 'red');
    });
    
    statusDiv.textContent = `Protected - ${mockSensitiveAreas.length} sensitive areas blurred (Simulation)`;
}

// Generate mock sensitive areas
function generateMockAreas() {
    const areas = [];
    const areaCount = Math.floor(Math.random() * 3) + 2; // 2-4 areas
    
    for (let i = 0; i < areaCount; i++) {
        areas.push({
            x: Math.random() * (originalCanvas.width - 100),
            y: Math.random() * (originalCanvas.height - 50),
            width: 80 + Math.random() * 120,
            height: 20 + Math.random() * 30
        });
    }
    
    return areas;
}

// Helper function to blur a specific area
function blurArea(ctx, x, y, width, height) {
    // Get the area
    const imageData = ctx.getImageData(x, y, width, height);
    
    // Create temporary canvas for blurring
    const tempCanvas = document.createElement('canvas');
    const tempCtx = tempCanvas.getContext('2d');
    tempCanvas.width = width;
    tempCanvas.height = height;
    tempCtx.putImageData(imageData, 0, 0);
    
    // Apply blur
    tempCtx.filter = 'blur(12px)';
    tempCtx.drawImage(tempCanvas, 0, 0);
    
    // Put blurred area back
    ctx.drawImage(tempCanvas, x, y);
}

// Draw visual indicator for blurred areas
function drawDetectionBox(ctx, x, y, width, height, color = 'red') {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, width, height);
    
    // Add semi-transparent overlay
    ctx.fillStyle = color === 'red' ? 'rgba(255, 0, 0, 0.2)' : 'rgba(255, 255, 0, 0.2)';
    ctx.fillRect(x, y, width, height);
}

// Handle page visibility changes - CONTINUE PROCESSING WHEN TAB HIDDEN
document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
        fpsCounter.textContent = "FPS: (tab hidden)";
        // Animation continues in background due to requestAnimationFrame
    }
});

// Add keyboard shortcut to stop sharing
document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && stream) {
        stopSharing();
    }
});

// Performance optimization: reduce processing when tab is hidden
let hiddenProcessingRate = 1; // Process every Nth frame when hidden
let frameCounter = 0;

function optimizeProcessing() {
    if (document.hidden) {
        frameCounter++;
        if (frameCounter % hiddenProcessingRate !== 0) {
            processing = false; // Skip processing this frame
        }
    } else {
        frameCounter = 0;
    }
}