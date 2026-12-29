package com.fototrigger.sony

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.RectF
import android.os.SystemClock
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View
import kotlin.math.abs

class TripwireOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : View(context, attrs) {

    @Volatile var leftLineX: Float = 0.28f
        private set

    @Volatile var rightLineX: Float = 0.72f
        private set

    @Volatile var topLineY: Float = 0.08f
        private set

    @Volatile var bottomLineY: Float = 0.92f
        private set

    var onZoneChangeFinished: ((left: Float, right: Float, top: Float, bottom: Float) -> Unit)? = null

    private var frameAspect: Float = 4f / 3f
    private val imageRect = RectF()
    private var activeBoxes: List<VisualBox> = emptyList()
    private var isShaking: Boolean = false
    private var flashUntilMs: Long = 0L
    private var dragging: Int = 0 // 0=nenhum, 1=esq, 2=dir, 3=topo, 4=base

    private val outsideMaskPaint = Paint().apply {
        color = Color.argb(95, 2, 6, 23)
        style = Paint.Style.FILL
    }
    private val zonePaint = Paint().apply {
        color = Color.argb(38, 56, 189, 248)
        style = Paint.Style.FILL
    }
    private val zoneBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(56, 189, 248)
        style = Paint.Style.STROKE
        strokeWidth = 5f
    }
    private val zoneFlashPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(34, 197, 94)
        style = Paint.Style.STROKE
        strokeWidth = 9f
    }
    private val guideLinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(150, 148, 163, 184)
        style = Paint.Style.STROKE
        strokeWidth = 2.5f
        pathEffect = DashPathEffect(floatArrayOf(14f, 10f), 0f)
    }
    private val handlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        style = Paint.Style.FILL
    }
    private val handleInnerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(2, 132, 199)
        style = Paint.Style.FILL
    }
    private val cornerDotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(56, 189, 248)
        style = Paint.Style.FILL
    }
    private val boxPendingPaint = Paint().apply {
        color = Color.argb(180, 250, 204, 21)
        style = Paint.Style.STROKE
        strokeWidth = 3f
    }
    private val boxTrackedPaint = Paint().apply {
        color = Color.rgb(249, 115, 22)
        style = Paint.Style.STROKE
        strokeWidth = 4f
    }
    private val boxTriggeredPaint = Paint().apply {
        color = Color.rgb(34, 197, 94)
        style = Paint.Style.STROKE
        strokeWidth = 6f
    }
    private val anchorTrackedPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(249, 115, 22)
        style = Paint.Style.FILL
    }
    private val anchorTriggeredPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(34, 197, 94)
        style = Paint.Style.FILL
    }
    private val shakeBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(210, 180, 83, 9)
        style = Paint.Style.FILL
    }
    private val shakeTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 34f
        textAlign = Paint.Align.CENTER
        isFakeBoldText = true
    }

    fun setZone(left: Float, right: Float, top: Float, bottom: Float) {
        val safeLeft = left.coerceIn(0.03f, 0.91f)
        val safeRight = right.coerceIn(safeLeft + 0.06f, 0.97f)
        val safeTop = top.coerceIn(0.02f, 0.80f)
        val safeBottom = bottom.coerceIn(safeTop + 0.16f, 0.98f)
        leftLineX = safeLeft
        rightLineX = safeRight
        topLineY = safeTop
        bottomLineY = safeBottom
        invalidate()
    }

    fun resetZone() {
        setZone(0.28f, 0.72f, 0.08f, 0.92f)
        onZoneChangeFinished?.invoke(leftLineX, rightLineX, topLineY, bottomLineY)
    }

    fun triggerFlash() {
        flashUntilMs = SystemClock.elapsedRealtime() + 160L
        postInvalidateOnAnimation()
    }

    fun updateFrame(aspect: Float, boxes: List<VisualBox>, shaking: Boolean = false) {
        if (aspect > 0f) frameAspect = aspect
        activeBoxes = boxes
        isShaking = shaking
        postInvalidateOnAnimation()
    }

    private fun computeImageRect() {
        val vw = width.toFloat()
        val vh = height.toFloat()
        if (vw <= 0f || vh <= 0f) return
        val viewAspect = vw / vh
        if (viewAspect > frameAspect) {
            val drawnW = vh * frameAspect
            val offsetX = (vw - drawnW) * 0.5f
            imageRect.set(offsetX, 0f, offsetX + drawnW, vh)
        } else {
            val drawnH = vw / frameAspect
            val offsetY = (vh - drawnH) * 0.5f
            imageRect.set(0f, offsetY, vw, offsetY + drawnH)
        }
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        computeImageRect()
        if (imageRect.isEmpty) return

        val lx = imageRect.left + leftLineX * imageRect.width()
        val rx = imageRect.left + rightLineX * imageRect.width()
        val ty = imageRect.top + topLineY * imageRect.height()
        val by = imageRect.top + bottomLineY * imageRect.height()

        // Escurece áreas acima/abaixo fora da faixa de reconhecimento
        if (ty > imageRect.top) {
            canvas.drawRect(imageRect.left, imageRect.top, imageRect.right, ty, outsideMaskPaint)
        }
        if (by < imageRect.bottom) {
            canvas.drawRect(imageRect.left, by, imageRect.right, imageRect.bottom, outsideMaskPaint)
        }

        // Linhas horizontais pontilhadas de limite vertical de detecção
        canvas.drawLine(imageRect.left, ty, imageRect.right, ty, guideLinePaint)
        canvas.drawLine(imageRect.left, by, imageRect.right, by, guideLinePaint)

        // Zona central de captura (disparo)
        canvas.drawRect(lx, ty, rx, by, zonePaint)

        val now = SystemClock.elapsedRealtime()
        val isFlashing = now < flashUntilMs
        canvas.drawRect(lx, ty, rx, by, if (isFlashing) zoneFlashPaint else zoneBorderPaint)
        if (isFlashing) postInvalidateOnAnimation()

        // Pontos de canto
        canvas.drawCircle(lx, ty, 7f, cornerDotPaint)
        canvas.drawCircle(rx, ty, 7f, cornerDotPaint)
        canvas.drawCircle(lx, by, 7f, cornerDotPaint)
        canvas.drawCircle(rx, by, 7f, cornerDotPaint)

        // Alças grandes no meio de cada uma das 4 bordas
        val midX = (lx + rx) * 0.5f
        val midY = (ty + by) * 0.5f
        drawHandle(canvas, lx, midY)
        drawHandle(canvas, rx, midY)
        drawHandle(canvas, midX, ty)
        drawHandle(canvas, midX, by)

        // Caixas e ponto central (âncora) das pessoas detectadas
        for (item in activeBoxes) {
            val b = item.box
            val rLeft = imageRect.left + b.left * imageRect.width()
            val rTop = imageRect.top + b.top * imageRect.height()
            val rRight = imageRect.left + b.right * imageRect.width()
            val rBottom = imageRect.top + b.bottom * imageRect.height()
            val ax = imageRect.left + b.anchorX * imageRect.width()
            val ay = imageRect.top + b.anchorY * imageRect.height()

            when (item.state) {
                TrackVisualState.PENDING -> {
                    canvas.drawRect(rLeft, rTop, rRight, rBottom, boxPendingPaint)
                }
                TrackVisualState.TRACKED -> {
                    canvas.drawRect(rLeft, rTop, rRight, rBottom, boxTrackedPaint)
                    canvas.drawCircle(ax, ay, 8f, anchorTrackedPaint)
                }
                TrackVisualState.TRIGGERED -> {
                    canvas.drawRect(rLeft, rTop, rRight, rBottom, boxTriggeredPaint)
                    canvas.drawCircle(ax, ay, 10f, anchorTriggeredPaint)
                }
            }
        }

        // Aviso discreto enquanto o anti-tremor pausa a leitura
        if (isShaking) {
            shakeTextPaint.textSize = 13f * resources.displayMetrics.density
            val text = "Estabilizando..."
            val tw = shakeTextPaint.measureText(text)
            val padX = 16f * resources.displayMetrics.density
            val padY = 8f * resources.displayMetrics.density
            val cx = imageRect.centerX()
            val bot = imageRect.bottom - 18f * resources.displayMetrics.density
            val pill = RectF(cx - tw * 0.5f - padX, bot - padY * 3f, cx + tw * 0.5f + padX, bot)
            canvas.drawRoundRect(pill, 40f, 40f, shakeBgPaint)
            val fm = shakeTextPaint.fontMetrics
            canvas.drawText(text, cx, pill.centerY() - (fm.ascent + fm.descent) * 0.5f, shakeTextPaint)
        }
    }

    private fun drawHandle(canvas: Canvas, x: Float, y: Float) {
        canvas.drawCircle(x, y, 16f, handlePaint)
        canvas.drawCircle(x, y, 10f, handleInnerPaint)
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        computeImageRect()
        if (imageRect.isEmpty) return false

        val lx = imageRect.left + leftLineX * imageRect.width()
        val rx = imageRect.left + rightLineX * imageRect.width()
        val ty = imageRect.top + topLineY * imageRect.height()
        val by = imageRect.top + bottomLineY * imageRect.height()
        val touchSlopPx = 38f * resources.displayMetrics.density

        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                val dl = if (event.y in (ty - touchSlopPx)..(by + touchSlopPx)) abs(event.x - lx) else Float.MAX_VALUE
                val dr = if (event.y in (ty - touchSlopPx)..(by + touchSlopPx)) abs(event.x - rx) else Float.MAX_VALUE
                val dt = if (event.x in (imageRect.left - touchSlopPx)..(imageRect.right + touchSlopPx)) abs(event.y - ty) else Float.MAX_VALUE
                val db = if (event.x in (imageRect.left - touchSlopPx)..(imageRect.right + touchSlopPx)) abs(event.y - by) else Float.MAX_VALUE

                val minDist = minOf(dl, dr, dt, db)
                dragging = if (minDist <= touchSlopPx) {
                    when (minDist) {
                        dl -> 1
                        dr -> 2
                        dt -> 3
                        else -> 4
                    }
                } else 0
                return dragging != 0
            }
            MotionEvent.ACTION_MOVE -> {
                if (dragging == 0) return false
                when (dragging) {
                    1 -> {
                        val normX = ((event.x - imageRect.left) / imageRect.width()).coerceIn(0.03f, 0.97f)
                        leftLineX = normX.coerceIn(0.03f, rightLineX - 0.06f)
                    }
                    2 -> {
                        val normX = ((event.x - imageRect.left) / imageRect.width()).coerceIn(0.03f, 0.97f)
                        rightLineX = normX.coerceIn(leftLineX + 0.06f, 0.97f)
                    }
                    3 -> {
                        val normY = ((event.y - imageRect.top) / imageRect.height()).coerceIn(0.02f, 0.98f)
                        topLineY = normY.coerceIn(0.02f, bottomLineY - 0.16f)
                    }
                    4 -> {
                        val normY = ((event.y - imageRect.top) / imageRect.height()).coerceIn(0.02f, 0.98f)
                        bottomLineY = normY.coerceIn(topLineY + 0.16f, 0.98f)
                    }
                }
                invalidate()
                return true
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                if (dragging != 0) {
                    dragging = 0
                    onZoneChangeFinished?.invoke(leftLineX, rightLineX, topLineY, bottomLineY)
                }
                return true
            }
        }
        return super.onTouchEvent(event)
    }
}