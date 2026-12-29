package com.fototrigger.sony

import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

class MultiBoxSmoother {

    data class PredictedBox(
        val trackId: Int,
        val box: NormalizedBox,
        val isFresh: Boolean,
        val hitCount: Int
    )

    private class Track(
        val id: Int,
        var cx: Float,
        var cy: Float,
        var w: Float,
        var h: Float,
        var vx: Float = 0f,
        var vy: Float = 0f,
        var lastMeasuredCx: Float = cx,
        var lastMeasuredCy: Float = cy,
        var lastUpdateMs: Long,
        var missedFrames: Int = 0,
        var hitCount: Int = 1
    )

    companion object {
        // Até quanto tempo (ms) extrapolamos a posição entre duas inferências
        private const val MAX_PREDICT_MS = 220L
        // Tempo máximo mantendo a caixa visível se a IA perder 1 quadro rápido (evita piscar)
        private const val COAST_MAX_MS = 260L
        private const val MAX_MISSED_FRAMES = 1
        // Fator conservador (< 1.0) para não passar do ponto quando o atleta muda de direção
        private const val LEAD_DAMPING = 0.85f
        // Velocidade máxima aceita (larguras/alturas da tela por segundo) para bloquear saltos falsos
        private const val MAX_SPEED_PER_SEC = 1.8f
        private const val MIN_IOU_MATCH = 0.12f
        private const val MAX_CENTER_DIST_MATCH = 0.24f
    }

    private val tracks = mutableListOf<Track>()
    private var nextId = 1

    fun clear() {
        tracks.clear()
    }

    fun hasTracks(): Boolean = tracks.isNotEmpty()

    fun update(rawBoxes: List<NormalizedBox>, nowMs: Long): List<PredictedBox> {
        val matchedTrackIndices = BooleanArray(tracks.size)
        val matchedBoxIndices = BooleanArray(rawBoxes.size)

        data class MatchPair(val trackIdx: Int, val boxIdx: Int, val cost: Float)

        val pairs = mutableListOf<MatchPair>()
        for (ti in tracks.indices) {
            val tr = tracks[ti]
            val pred = computePredictedCoords(tr, nowMs)
            val predBox = coordsToBox(pred.cx, pred.cy, pred.w, pred.h)

            for (bi in rawBoxes.indices) {
                val rb = rawBoxes[bi]
                val rbH = (rb.bottom - rb.top).coerceAtLeast(0.01f)
                val rbCx = (rb.left + rb.right) * 0.5f
                val rbCy = (rb.top + rb.bottom) * 0.5f

                val iou = computeIou(predBox, rb)
                val dist = hypot(pred.cx - rbCx, pred.cy - rbCy)

                val sizeRatio = max(rbH, pred.h) / min(rbH, pred.h).coerceAtLeast(0.01f)
                if (sizeRatio > 2.4f) continue

                if (iou >= MIN_IOU_MATCH || dist <= MAX_CENTER_DIST_MATCH) {
                    val cost = if (iou >= MIN_IOU_MATCH) {
                        (1f - iou) + dist * 0.45f
                    } else {
                        1.0f + dist * 2.0f
                    }
                    pairs.add(MatchPair(ti, bi, cost))
                }
            }
        }

        pairs.sortBy { it.cost }
        for (p in pairs) {
            if (matchedTrackIndices[p.trackIdx] || matchedBoxIndices[p.boxIdx]) continue
            matchedTrackIndices[p.trackIdx] = true
            matchedBoxIndices[p.boxIdx] = true

            val tr = tracks[p.trackIdx]
            val rb = rawBoxes[p.boxIdx]
            val rbW = (rb.right - rb.left).coerceAtLeast(0.01f)
            val rbH = (rb.bottom - rb.top).coerceAtLeast(0.01f)
            val rbCx = (rb.left + rb.right) * 0.5f
            val rbCy = (rb.top + rb.bottom) * 0.5f

            val dtSec = ((nowMs - tr.lastUpdateMs) / 1000f).coerceIn(0.03f, 0.50f)
            val instVx = ((rbCx - tr.lastMeasuredCx) / dtSec).coerceIn(-MAX_SPEED_PER_SEC, MAX_SPEED_PER_SEC)
            val instVy = ((rbCy - tr.lastMeasuredCy) / dtSec).coerceIn(-MAX_SPEED_PER_SEC, MAX_SPEED_PER_SEC)

            val velAlpha = if (tr.hitCount <= 1) 0.70f else 0.52f
            tr.vx = tr.vx * (1f - velAlpha) + instVx * velAlpha
            tr.vy = tr.vy * (1f - velAlpha) + instVy * velAlpha

            if (abs(tr.vx) < 0.025f) tr.vx = 0f
            if (abs(tr.vy) < 0.025f) tr.vy = 0f

            val pred = computePredictedCoords(tr, nowMs)
            val err = hypot(rbCx - pred.cx, rbCy - pred.cy)
            val posAlpha = when {
                err > 0.09f -> 0.85f
                err > 0.035f -> 0.65f
                else -> 0.45f
            }
            val sizeAlpha = 0.42f

            tr.cx = pred.cx + (rbCx - pred.cx) * posAlpha
            tr.cy = pred.cy + (rbCy - pred.cy) * posAlpha
            tr.w = tr.w + (rbW - tr.w) * sizeAlpha
            tr.h = tr.h + (rbH - tr.h) * sizeAlpha
            tr.lastMeasuredCx = rbCx
            tr.lastMeasuredCy = rbCy
            tr.lastUpdateMs = nowMs
            tr.missedFrames = 0
            tr.hitCount = (tr.hitCount + 1).coerceAtMost(1000)
        }

        val iter = tracks.iterator()
        var idx = 0
        while (iter.hasNext()) {
            val tr = iter.next()
            if (!matchedTrackIndices[idx]) {
                tr.missedFrames++
                val ageMs = nowMs - tr.lastUpdateMs
                if (tr.missedFrames > MAX_MISSED_FRAMES || ageMs > COAST_MAX_MS) {
                    iter.remove()
                }
            }
            idx++
        }

        for (bi in rawBoxes.indices) {
            if (matchedBoxIndices[bi]) continue
            val rb = rawBoxes[bi]
            val rbW = (rb.right - rb.left).coerceAtLeast(0.01f)
            val rbH = (rb.bottom - rb.top).coerceAtLeast(0.01f)
            val rbCx = (rb.left + rb.right) * 0.5f
            val rbCy = (rb.top + rb.bottom) * 0.5f
            tracks.add(
                Track(
                    id = nextId++,
                    cx = rbCx,
                    cy = rbCy,
                    w = rbW,
                    h = rbH,
                    lastUpdateMs = nowMs
                )
            )
        }

        return snapshot(nowMs)
    }

    fun predict(nowMs: Long): List<PredictedBox> {
        val iter = tracks.iterator()
        while (iter.hasNext()) {
            val tr = iter.next()
            if ((nowMs - tr.lastUpdateMs) > COAST_MAX_MS) {
                iter.remove()
            }
        }
        return snapshot(nowMs)
    }

    private fun snapshot(nowMs: Long): List<PredictedBox> {
        return tracks.map { tr ->
            val p = computePredictedCoords(tr, nowMs)
            PredictedBox(
                trackId = tr.id,
                box = coordsToBox(p.cx, p.cy, p.w, p.h),
                isFresh = (tr.missedFrames == 0),
                hitCount = tr.hitCount
            )
        }
    }

    private data class Coords(val cx: Float, val cy: Float, val w: Float, val h: Float)

    private fun computePredictedCoords(tr: Track, nowMs: Long): Coords {
        val ageMs = (nowMs - tr.lastUpdateMs).coerceIn(0L, MAX_PREDICT_MS)
        val dtSec = (ageMs / 1000f) * LEAD_DAMPING
        val predCx = (tr.cx + tr.vx * dtSec).coerceIn(0.01f, 0.99f)
        val predCy = (tr.cy + tr.vy * dtSec).coerceIn(0.01f, 0.99f)
        return Coords(predCx, predCy, tr.w, tr.h)
    }

    private fun coordsToBox(cx: Float, cy: Float, w: Float, h: Float): NormalizedBox {
        val left = (cx - w * 0.5f).coerceIn(0f, 1f)
        val top = (cy - h * 0.5f).coerceIn(0f, 1f)
        val right = (cx + w * 0.5f).coerceIn(0f, 1f)
        val bottom = (cy + h * 0.5f).coerceIn(0f, 1f)
        val boxW = right - left
        val boxH = bottom - top
        return NormalizedBox(
            left = left,
            top = top,
            right = right,
            bottom = bottom,
            anchorX = left + boxW * 0.5f,
            anchorY = top + boxH * 0.42f
        )
    }

    private fun computeIou(a: NormalizedBox, b: NormalizedBox): Float {
        val interLeft = max(a.left, b.left)
        val interTop = max(a.top, b.top)
        val interRight = min(a.right, b.right)
        val interBottom = min(a.bottom, b.bottom)
        val interW = max(0f, interRight - interLeft)
        val interH = max(0f, interBottom - interTop)
        val interArea = interW * interH
        if (interArea <= 0f) return 0f

        val areaA = max(0f, a.right - a.left) * max(0f, a.bottom - a.top)
        val areaB = max(0f, b.right - b.left) * max(0f, b.bottom - b.top)
        val union = areaA + areaB - interArea
        return if (union > 0f) interArea / union else 0f
    }
}