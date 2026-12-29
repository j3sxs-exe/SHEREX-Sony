package com.fototrigger.sony

import android.Manifest
import android.content.Context
import android.content.pm.ActivityInfo
import android.content.pm.PackageManager
import android.graphics.drawable.GradientDrawable
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Bundle
import android.os.SystemClock
import android.util.Size
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs

class MainActivity : AppCompatActivity() {

    companion object {
        private const val PREFS = "sony_trigger_prefs"
        private const val KEY_LEFT_X = "left_x"
        private const val KEY_RIGHT_X = "right_x"
        private const val KEY_TOP_Y = "top_y"
        private const val KEY_BOTTOM_Y = "bottom_y"
        private const val KEY_MULTI_BODY_MODE = "pose_mode"
        private const val KEY_WIFI_URL = "wifi_url"
        private const val KEY_REVERSE_LANDSCAPE = "reverse_landscape"
        private const val MAX_SUBJECTS = 5
    }

    private lateinit var rootContainer: ViewGroup
    private lateinit var previewView: PreviewView
    private lateinit var overlayView: TripwireOverlayView
    private lateinit var hudCounters: LinearLayout
    private lateinit var btnToggleMenu: LinearLayout
    private lateinit var viewStatusDot: View
    private lateinit var menuPanel: ScrollView
    private lateinit var btnCloseMenu: Button
    private lateinit var tvTelemetry: TextView
    private lateinit var tvUsbStatus: TextView
    private lateinit var tvPeopleCount: TextView
    private lateinit var tvShotCount: TextView
    private lateinit var tvErrorCount: TextView
    private lateinit var btnArm: Button
    private lateinit var btnDetectMode: Button
    private lateinit var btnRotate: Button
    private lateinit var cbHalfPress: CheckBox
    private lateinit var cbBeep: CheckBox
    private lateinit var btnTestShot: Button
    private lateinit var btnPause: Button
    private lateinit var btnReset: Button
    private lateinit var btnDim: Button
    private lateinit var btnResetZone: Button

    private lateinit var wifiController: SonyWifiRemoteController
    private lateinit var multiPersonDetector: MultiPersonDetector
    private val boxSmoother = MultiBoxSmoother()
    private val analysisExecutor = Executors.newSingleThreadExecutor()
    private val analyzerBusy = AtomicBoolean(false)

    private var toneGenerator: ToneGenerator? = null

    private val faceDetector by lazy {
        val opts = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            .setMinFaceSize(0.03f)
            .build()
        FaceDetection.getClient(opts)
    }

    private var menuExpanded = false
    private var wifiConnected = false
    private var armed = false
    private var paused = false
    private var dimmed = false
    private var reverseLandscape = false
    private var useMultiBodyMode = true

    private var lastFrameMs = 0L
    private var lastShotMs = 0L
    private var peopleCount = 0
    private var shotCount = 0
    private var errorCount = 0
    private var lastHoldState = false

    private var consecutiveInside = 0
    private var consecutiveOutside = 0
    private var stableInsideZone = false
    private var activeInsideCount = 0
    private var primaryTrackId = -1
    private var lastAspect = 16f / 9f
    private var smoothLoopRunning = false

    @Volatile private var fpsWindowStartMs = 0L
    @Volatile private var fpsWindowFrames = 0
    @Volatile private var currentFps = 0
    @Volatile private var lastInferenceMs = 0L
    @Volatile private var lastShadowBoost = false
    @Volatile private var lastModelTag = "LITE"
    @Volatile private var missingModelToastShown = false

    private val smoothRenderRunnable = object : Runnable {
        override fun run() {
            if (paused || isFinishing || isDestroyed) {
                smoothLoopRunning = false
                return
            }
            val now = SystemClock.elapsedRealtime()
            val predicted = boxSmoother.predict(now)
            if (predicted.isEmpty()) {
                overlayView.updateFrame(lastAspect, emptyList(), shaking = false)
                smoothLoopRunning = false
                return
            }
            overlayView.updateFrame(lastAspect, buildVisualBoxes(predicted), shaking = false)
            overlayView.postOnAnimation(this)
        }
    }

    private val cameraPermLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) startCamera()
        else Toast.makeText(this, "Permissão de câmera necessária", Toast.LENGTH_LONG).show()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setContentView(R.layout.activity_main)

        multiPersonDetector = MultiPersonDetector(applicationContext)

        bindViews()
        applyWindowInsets()
        styleChrome()
        restorePrefs()
        applyLandscapeOrientation()

        wifiController = SonyWifiRemoteController(
            onStateChanged = { connected, status ->
                wifiConnected = connected
                tvUsbStatus.text = status
                tvUsbStatus.setBackgroundColor(if (connected) 0xFF15803D.toInt() else 0xFF334155.toInt())
                if (!connected && armed) {
                    armed = false
                    lastHoldState = false
                    updateArmButton()
                }
                updateStatusDot()
            },
            onError = {
                errorCount++
                tvErrorCount.text = errorCount.toString()
            }
        )
        wifiController.baseCameraUrl = getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            .getString(KEY_WIFI_URL, "http://192.168.122.1:10000/sony/camera")
            ?: "http://192.168.122.1:10000/sony/camera"

        toneGenerator = try { ToneGenerator(AudioManager.STREAM_MUSIC, 50) } catch (_: Exception) { null }

        setupListeners()
        setMenuExpanded(false, animate = false)
        updateStatusDot()
        tvUsbStatus.text = "Wi-Fi: Toque p/ ligar (ou segure p/ IP)"

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            cameraPermLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    override fun onResume() {
        super.onResume()
        startSmoothLoopIfNeeded()
    }

    override fun onPause() {
        super.onPause()
        stopSmoothLoop()
        syncShutterHold(false)
    }

    private fun startSmoothLoopIfNeeded() {
        if (!smoothLoopRunning && !paused && boxSmoother.hasTracks()) {
            smoothLoopRunning = true
            overlayView.postOnAnimation(smoothRenderRunnable)
        }
    }

    private fun stopSmoothLoop() {
        smoothLoopRunning = false
        overlayView.removeCallbacks(smoothRenderRunnable)
    }

    private fun resetTrackingState(clearOverlay: Boolean) {
        stopSmoothLoop()
        boxSmoother.clear()
        consecutiveInside = 0
        consecutiveOutside = 0
        stableInsideZone = false
        activeInsideCount = 0
        primaryTrackId = -1
        if (clearOverlay) {
            overlayView.updateFrame(0f, emptyList(), shaking = false)
        }
    }

    private fun applyLandscapeOrientation() {
        requestedOrientation = if (reverseLandscape) {
            ActivityInfo.SCREEN_ORIENTATION_REVERSE_LANDSCAPE
        } else {
            ActivityInfo.SCREEN_ORIENTATION_LANDSCAPE
        }
    }

    private fun bindViews() {
        rootContainer = findViewById(R.id.rootContainer)
        previewView = findViewById(R.id.previewView)
        overlayView = findViewById(R.id.overlayView)
        hudCounters = findViewById(R.id.hudCounters)
        btnToggleMenu = findViewById(R.id.btnToggleMenu)
        viewStatusDot = findViewById(R.id.viewStatusDot)
        menuPanel = findViewById(R.id.menuPanel)
        btnCloseMenu = findViewById(R.id.btnCloseMenu)
        tvTelemetry = findViewById(R.id.tvTelemetry)
        tvUsbStatus = findViewById(R.id.tvUsbStatus)
        tvPeopleCount = findViewById(R.id.tvPeopleCount)
        tvShotCount = findViewById(R.id.tvShotCount)
        tvErrorCount = findViewById(R.id.tvErrorCount)
        btnArm = findViewById(R.id.btnArm)
        btnDetectMode = findViewById(R.id.btnDetectMode)
        btnRotate = findViewById(R.id.btnRotate)
        cbHalfPress = findViewById(R.id.cbHalfPress)
        cbBeep = findViewById(R.id.cbBeep)
        btnTestShot = findViewById(R.id.btnTestShot)
        btnPause = findViewById(R.id.btnPause)
        btnReset = findViewById(R.id.btnReset)
        btnDim = findViewById(R.id.btnDim)
        btnResetZone = findViewById(R.id.btnResetZone)
    }

    private fun applyWindowInsets() {
        val pad = (4 * resources.displayMetrics.density).toInt()
        ViewCompat.setOnApplyWindowInsetsListener(rootContainer) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
            v.setPadding(bars.left + pad, bars.top + pad, bars.right + pad, bars.bottom + pad)
            insets
        }
    }

    private fun styleChrome() {
        val d = resources.displayMetrics.density
        hudCounters.background = GradientDrawable().apply {
            cornerRadius = 14f * d
            setColor(0xBC0F172A.toInt())
            setStroke((1f * d).toInt(), 0x55475569)
        }
        btnToggleMenu.background = GradientDrawable().apply {
            cornerRadius = 20f * d
            setColor(0xD60F172A.toInt())
            setStroke((1f * d).toInt(), 0x8064748B.toInt())
        }
    }

    private fun updateStatusDot() {
        val color = when {
            armed && wifiConnected -> 0xFFF97316.toInt()
            wifiConnected -> 0xFF22C55E.toInt()
            else -> 0xFF94A3B8.toInt()
        }
        viewStatusDot.background = GradientDrawable().apply {
            shape = GradientDrawable.OVAL
            setColor(color)
        }
    }

    private fun restorePrefs() {
        val prefs = getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        overlayView.setZone(
            prefs.getFloat(KEY_LEFT_X, 0.28f),
            prefs.getFloat(KEY_RIGHT_X, 0.72f),
            prefs.getFloat(KEY_TOP_Y, 0.08f),
            prefs.getFloat(KEY_BOTTOM_Y, 0.92f)
        )
        overlayView.onZoneChangeFinished = { lx, rx, ty, by ->
            prefs.edit().putFloat(KEY_LEFT_X, lx).putFloat(KEY_RIGHT_X, rx)
                .putFloat(KEY_TOP_Y, ty).putFloat(KEY_BOTTOM_Y, by).apply()
        }
        useMultiBodyMode = prefs.getBoolean(KEY_MULTI_BODY_MODE, true)
        btnDetectMode.text = if (useMultiBodyMode) "Det: 5 Corpos" else "Det: Rosto"
        reverseLandscape = prefs.getBoolean(KEY_REVERSE_LANDSCAPE, false)
    }

    private fun buildTelemetryLabel(): String {
        val mode = if (armed) "REAL" else "SIM"
        val boost = if (lastShadowBoost) " • LUZ+" else ""
        return "$mode • $lastModelTag • ${currentFps} fps • ${lastInferenceMs} ms$boost"
    }

    private fun setMenuExpanded(expand: Boolean, animate: Boolean = true) {
        menuExpanded = expand
        menuPanel.animate().cancel()
        if (!animate) {
            menuPanel.visibility = if (expand) View.VISIBLE else View.GONE
            btnToggleMenu.visibility = if (expand) View.GONE else View.VISIBLE
            return
        }
        if (expand) {
            tvTelemetry.text = buildTelemetryLabel()
            btnToggleMenu.visibility = View.GONE
            menuPanel.visibility = View.VISIBLE
            menuPanel.post {
                val w = menuPanel.width.takeIf { it > 0 }?.toFloat() ?: 340f
                menuPanel.translationX = w
                menuPanel.alpha = 0f
                menuPanel.animate().translationX(0f).alpha(1f).setDuration(180L).start()
            }
        } else {
            val w = menuPanel.width.takeIf { it > 0 }?.toFloat() ?: 340f
            menuPanel.animate().translationX(w).alpha(0f).setDuration(160L).withEndAction {
                menuPanel.visibility = View.GONE
                btnToggleMenu.visibility = View.VISIBLE
            }.start()
        }
    }

    private fun setupListeners() {
        val prefs = getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        btnToggleMenu.setOnClickListener { setMenuExpanded(true) }
        btnCloseMenu.setOnClickListener { setMenuExpanded(false) }

        tvUsbStatus.setOnClickListener {
            if (wifiController.isConnected()) {
                syncShutterHold(false)
                wifiController.disconnect()
            } else {
                wifiController.connect()
            }
        }
        tvUsbStatus.setOnLongClickListener {
            showUrlDialog(prefs)
            true
        }

        btnArm.setOnClickListener {
            if (!armed && !wifiController.isConnected()) {
                wifiController.connect()
                Toast.makeText(this, "Ligue ao Wi-Fi da Sony antes de armar", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            armed = !armed
            if (!armed) syncShutterHold(false)
            updateArmButton()
            updateStatusDot()
        }

        btnDetectMode.setOnClickListener {
            useMultiBodyMode = !useMultiBodyMode
            btnDetectMode.text = if (useMultiBodyMode) "Det: 5 Corpos" else "Det: Rosto"
            prefs.edit().putBoolean(KEY_MULTI_BODY_MODE, useMultiBodyMode).apply()
            syncShutterHold(false)
            resetTrackingState(clearOverlay = true)
        }

        btnRotate.setOnClickListener {
            reverseLandscape = !reverseLandscape
            prefs.edit().putBoolean(KEY_REVERSE_LANDSCAPE, reverseLandscape).apply()
            applyLandscapeOrientation()
        }

        btnTestShot.setOnClickListener {
            if (wifiController.isConnected()) {
                wifiController.pulseTestShot { ok ->
                    if (ok) {
                        shotCount++
                        tvShotCount.text = shotCount.toString()
                        overlayView.triggerFlash()
                        if (cbBeep.isChecked) toneGenerator?.startTone(ToneGenerator.TONE_PROP_BEEP, 40)
                    } else {
                        Toast.makeText(this, "Teste falhou (verifique o Wi-Fi)", Toast.LENGTH_SHORT).show()
                    }
                }
            } else {
                shotCount++
                tvShotCount.text = shotCount.toString()
                overlayView.triggerFlash()
            }
        }

        btnPause.setOnClickListener {
            paused = !paused
            btnPause.text = if (paused) "RETOMAR" else "PAUSAR"
            if (paused) {
                syncShutterHold(false)
                resetTrackingState(clearOverlay = true)
            }
        }

        btnReset.setOnClickListener {
            syncShutterHold(false)
            resetTrackingState(clearOverlay = true)
            peopleCount = 0
            shotCount = 0
            errorCount = 0
            tvPeopleCount.text = "0"
            tvShotCount.text = "0"
            tvErrorCount.text = "0"
        }

        btnDim.setOnClickListener {
            dimmed = !dimmed
            val lp = window.attributes
            lp.screenBrightness = if (dimmed) 0.08f else WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE
            window.attributes = lp
            btnDim.text = if (dimmed) "TELA NORMAL" else "TELA BAIXA"
        }

        btnResetZone.setOnClickListener { overlayView.resetZone() }
    }

    private fun showUrlDialog(prefs: android.content.SharedPreferences) {
        val input = EditText(this).apply {
            setText(wifiController.baseCameraUrl)
        }
        AlertDialog.Builder(this)
            .setTitle("URL do serviço Wi-Fi Sony")
            .setView(input)
            .setPositiveButton("Ligar") { _, _ ->
                val url = input.text.toString().trim()
                if (url.isNotEmpty()) {
                    prefs.edit().putString(KEY_WIFI_URL, url).apply()
                    wifiController.connect(url)
                }
            }
            .setNegativeButton("Cancelar", null)
            .show()
    }

    private fun updateArmButton() {
        if (armed) {
            btnArm.text = "ARMADO (WI-FI)"
            btnArm.setBackgroundColor(0xFFEA580C.toInt())
        } else {
            btnArm.text = "MODO: SIMULAÇÃO"
            btnArm.setBackgroundColor(0xFF2563EB.toInt())
        }
    }

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = future.get()
            val preview = Preview.Builder().build().also { it.setSurfaceProvider(previewView.surfaceProvider) }
            @Suppress("DEPRECATION")
            val analysis = ImageAnalysis.Builder()
                .setTargetResolution(Size(640, 480))
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .also { it.setAnalyzer(analysisExecutor) { proxy -> analyzeFrame(proxy) } }
            provider.unbindAll()
            provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
        }, ContextCompat.getMainExecutor(this))
    }

    private fun updateFpsTelemetry() {
        val now = SystemClock.elapsedRealtime()
        if (fpsWindowStartMs == 0L) fpsWindowStartMs = now
        fpsWindowFrames++
        val elapsed = now - fpsWindowStartMs
        if (elapsed >= 1000L) {
            currentFps = ((fpsWindowFrames * 1000L) / elapsed).toInt()
            fpsWindowFrames = 0
            fpsWindowStartMs = now
        }
    }

    private fun analyzeFrame(proxy: ImageProxy) {
        val now = SystemClock.elapsedRealtime()
        if (paused || (now - lastFrameMs) < 20L || !analyzerBusy.compareAndSet(false, true)) {
            proxy.close()
            return
        }
        lastFrameMs = now

        if (useMultiBodyMode) {
            try {
                val out = multiPersonDetector.detect(proxy)
                lastInferenceMs = out.inferenceMs
                lastShadowBoost = out.shadowBoosted
                lastModelTag = out.modelTag
                if (out.error != null) {
                    val err = out.error
                    if (!missingModelToastShown) {
                        missingModelToastShown = true
                        runOnUiThread {
                            Toast.makeText(this, err, Toast.LENGTH_LONG).show()
                        }
                    }
                    runOnUiThread {
                        if (menuExpanded) tvTelemetry.text = err
                    }
                } else {
                    missingModelToastShown = false
                    updateFpsTelemetry()
                    handleDetections(out.boxes, out.aspect)
                }
            } finally {
                analyzerBusy.set(false)
                proxy.close()
            }
        } else {
            val prepared = multiPersonDetector.prepareUprightBitmap(proxy)
            if (prepared == null) {
                analyzerBusy.set(false)
                proxy.close()
                return
            }
            val bmp = prepared.bitmap
            val frameW = bmp.width.toFloat()
            val frameH = bmp.height.toFloat()
            val aspect = if (frameH > 0f) frameW / frameH else 16f / 9f
            val startMs = SystemClock.elapsedRealtime()
            val inputImage = InputImage.fromBitmap(bmp, 0)

            faceDetector.process(inputImage)
                .addOnSuccessListener { faces ->
                    lastInferenceMs = SystemClock.elapsedRealtime() - startMs
                    lastShadowBoost = prepared.shadowBoosted
                    lastModelTag = "ROSTO"
                    updateFpsTelemetry()
                    val boxes = faces.mapNotNull { f ->
                        val b = f.boundingBox
                        val w = b.width().toFloat() / frameW
                        val h = b.height().toFloat() / frameH
                        if (h < 0.03f || w < 0.025f) null
                        else {
                            val left = (b.left.toFloat() / frameW).coerceIn(0f, 1f)
                            val top = (b.top.toFloat() / frameH).coerceIn(0f, 1f)
                            val right = (b.right.toFloat() / frameW).coerceIn(0f, 1f)
                            val bottom = (b.bottom.toFloat() / frameH).coerceIn(0f, 1f)
                            NormalizedBox(
                                left = left,
                                top = top,
                                right = right,
                                bottom = bottom,
                                anchorX = (left + right) * 0.5f,
                                anchorY = (top + bottom) * 0.5f
                            )
                        }
                    }
                    handleDetections(boxes, aspect)
                }
                .addOnCompleteListener {
                    analyzerBusy.set(false)
                    proxy.close()
                }
        }
    }

    private fun centerPriorityScore(box: NormalizedBox, frameCenterX: Float, zoneCenterX: Float): Float {
        val distFrameCenter = abs(box.anchorX - frameCenterX)
        val distZoneCenter = abs(box.anchorX - zoneCenterX)
        return distFrameCenter * 0.70f + distZoneCenter * 0.30f
    }

    private fun buildVisualBoxes(items: List<MultiBoxSmoother.PredictedBox>): List<VisualBox> {
        val zoneCenterX = (overlayView.leftLineX + overlayView.rightLineX) * 0.5f
        return items
            .sortedBy { centerPriorityScore(it.box, frameCenterX = 0.5f, zoneCenterX = zoneCenterX) }
            .take(MAX_SUBJECTS)
            .map { item ->
                val state = if (stableInsideZone && item.trackId == primaryTrackId) {
                    TrackVisualState.TRIGGERED
                } else {
                    TrackVisualState.TRACKED
                }
                VisualBox(item.box, state)
            }
    }

    private fun handleDetections(rawBoxes: List<NormalizedBox>, aspect: Float) {
        runOnUiThread {
            if (paused || isFinishing || isDestroyed) return@runOnUiThread

            val nowMs = SystemClock.elapsedRealtime()
            lastAspect = aspect
            val tracked = boxSmoother.update(rawBoxes, nowMs)

            val zoneCenterX = (overlayView.leftLineX + overlayView.rightLineX) * 0.5f
            val confirmedRanked = tracked
                .filter { it.isFresh }
                .sortedBy { centerPriorityScore(it.box, frameCenterX = 0.5f, zoneCenterX = zoneCenterX) }
                .take(MAX_SUBJECTS)

            val insideBoxes = confirmedRanked.filter { item ->
                item.box.anchorX in overlayView.leftLineX..overlayView.rightLineX &&
                        item.box.anchorY in overlayView.topLineY..overlayView.bottomLineY
            }

            val insideNow = insideBoxes.isNotEmpty()
            if (insideNow) {
                consecutiveInside++
                consecutiveOutside = 0
            } else {
                consecutiveOutside++
                consecutiveInside = 0
            }

            val minFramesToTrigger = if (currentFps >= 5) 2 else 1

            if (!stableInsideZone && consecutiveInside >= minFramesToTrigger) {
                stableInsideZone = true
                peopleCount += insideBoxes.size.coerceAtMost(MAX_SUBJECTS)
                activeInsideCount = insideBoxes.size
            } else if (stableInsideZone && insideNow) {
                if (insideBoxes.size > activeInsideCount) {
                    peopleCount += (insideBoxes.size - activeInsideCount)
                }
                activeInsideCount = insideBoxes.size
            } else if (stableInsideZone && consecutiveOutside >= 3) {
                stableInsideZone = false
                activeInsideCount = 0
            }

            primaryTrackId = if (stableInsideZone) insideBoxes.firstOrNull()?.trackId ?: -1 else -1

            overlayView.updateFrame(lastAspect, buildVisualBoxes(tracked), shaking = false)
            startSmoothLoopIfNeeded()

            tvPeopleCount.text = peopleCount.toString()
            if (menuExpanded) tvTelemetry.text = buildTelemetryLabel()
            syncShutterHold(stableInsideZone)
        }
    }

    private fun syncShutterHold(shouldHold: Boolean) {
        val targetHold = shouldHold && !paused && armed && wifiConnected
        if (!targetHold) {
            if (lastHoldState) {
                lastHoldState = false
                wifiController.setShutterHeld(false)
            }
            return
        }

        val now = SystemClock.elapsedRealtime()
        if ((now - lastShotMs) < 850L) return

        lastHoldState = true
        wifiController.setShutterHeld(true) { active ->
            if (active) {
                lastShotMs = SystemClock.elapsedRealtime()
                shotCount++
                tvShotCount.text = shotCount.toString()
                overlayView.triggerFlash()
                if (cbBeep.isChecked) toneGenerator?.startTone(ToneGenerator.TONE_PROP_BEEP, 35)
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        stopSmoothLoop()
        syncShutterHold(false)
        wifiController.shutdown()
        analysisExecutor.execute { multiPersonDetector.close() }
        analysisExecutor.shutdown()
        try { faceDetector.close() } catch (_: Exception) {}
        toneGenerator?.release()
    }
}