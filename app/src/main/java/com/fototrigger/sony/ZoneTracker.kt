package com.fototrigger.sony

import kotlin.math.hypot

data class NormalizedBox(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val anchorX: Float = (left + right) * 0.5f,
    val anchorY: Float = (top + bottom) * 0.5f,
    val externalId: Int? = null
) {
    val cx: Float get() = anchorX
    val cy: Float get() = anchorY
    val height: Float get() = (bottom - top).coerceAtLeast(0f)
    val width: Float get() = (right - left).coerceAtLeast(0f)
}

enum class TriggerDirection(val label: String) {
    BOTH("Ambos"),
    LEFT_TO_RIGHT("Esq→Dir"),
    RIGHT_TO_LEFT("Dir→Esq")
}

enum class FilterProfile(
    val label: String,
    val minBoxHeight: Float,
    val confirmFrames: Int,
    val minLandmarkLikelihood: Float,
    val minAvgLikelihood: Float,
    val minCoreLandmarks: Int,
    val maxGyroRadPerSec: Float
) {
    FAST("Rápido", 0.06f, 1, 0.35f, 0.40f, 2, 2.8f),
    BALANCED("Equilibrado", 0.09f, 2, 0.45f, 0.50f, 3, 1.9f),
    STRICT("Rigoroso", 0.14f, 2, 0.58f, 0.62f, 4, 1.2f)
}

enum class TrackVisualState {
    PENDING,
    TRACKED,
    TRIGGERED
}

data class VisualBox(
    val box: NormalizedBox,
    val state: TrackVisualState
)

data class TrackedTarget(
    val id: Int,
    var externalId: Int?,
    var box: NormalizedBox,
    var originX: Float,
    var prevX: Float,
    var vx: Float = 0f,
    var lastSeenMs: Long,
    var lastTriggerMs: Long = 0L,
    var hits: Int = 1,
    var counted: Boolean = false,
    var insideZone: Boolean = false
)

data class TrackerResult(
    val boxes: List<VisualBox>,
    val shouldFire: Boolean,
    val newPeopleDetected: Int
)

class ZoneTracker {
    private val tracks = mutableListOf<TrackedTarget>()
    private var nextId = 1
    private var lastGlobalTriggerMs = 0L

    var continuousWhileInside: Boolean = true

    var minBoxHeightRatio: Float = FilterProfile.BALANCED.minBoxHeight
    var confirmFrames: Int = FilterProfile.BALANCED.confirmFrames
    var globalCooldownMs: Long = 500L
    var targetCooldownMs: Long = 2200L
    var trackTimeoutMs: Long = 650L
    var maxMatchDist: Float = 0.30f
    var direction: TriggerDirection = TriggerDirection.BOTH

    fun applyProfile(profile: FilterProfile) {
        minBoxHeightRatio = profile.minBoxHeight
        confirmFrames = profile.confirmFrames
    }

    fun reset() {
        tracks.clear()
        nextId = 1
        lastGlobalTriggerMs = 0L
    }

    fun onCameraShaking(nowMs: Long) {
        tracks.removeAll { !it.counted }
        tracks.removeAll { (nowMs - it.lastSeenMs) > (trackTimeoutMs + 450L) }
    }

    fun process(
        detections: List<NormalizedBox>,
        leftLineX: Float,
        rightLineX: Float,
        topLineY: Float,
        bottomLineY: Float,
        nowMs: Long
    ): TrackerResult {
        val valid = detections.filter {
            it.height >= minBoxHeightRatio &&
                    it.width >= 0.02f &&
                    it.anchorY in topLineY..bottomLineY
        }

        val unmatchedTracks = tracks.toMutableList()
        val matchedVisuals = ArrayList<VisualBox>(valid.size)
        var shouldFire = false
        var newPeople = 0

        for (det in valid) {
            val match = unmatchedTracks.firstOrNull {
                det.externalId != null && it.externalId == det.externalId
            } ?: unmatchedTracks.minByOrNull { t ->
                val dtSec = ((nowMs - t.lastSeenMs).coerceAtLeast(1L)) / 1000f
                val predX = (t.box.anchorX + t.vx * dtSec).coerceIn(0f, 1f)
                hypot(det.anchorX - predX, det.anchorY - t.box.anchorY)
            }?.takeIf { t ->
                val dtSec = ((nowMs - t.lastSeenMs).coerceAtLeast(1L)) / 1000f
                val predX = (t.box.anchorX + t.vx * dtSec).coerceIn(0f, 1f)
                hypot(det.anchorX - predX, det.anchorY - t.box.anchorY) <= maxMatchDist
            }

            val track: TrackedTarget
            if (match != null) {
                unmatchedTracks.remove(match)
                val dtSec = ((nowMs - match.lastSeenMs).coerceAtLeast(1L)) / 1000f
                if (dtSec in 0.015f..0.4f) {
                    val instVx = ((det.anchorX - match.box.anchorX) / dtSec).coerceIn(-3.0f, 3.0f)
                    match.vx = match.vx * 0.4f + instVx * 0.6f
                }
                match.prevX = match.box.anchorX
                match.box = det
                match.externalId = det.externalId
                match.lastSeenMs = nowMs
                match.hits++
                track = match
            } else {
                track = TrackedTarget(
                    id = nextId++,
                    externalId = det.externalId,
                    box = det,
                    originX = det.anchorX,
                    prevX = det.anchorX,
                    lastSeenMs = nowMs,
                    hits = 1
                )
                tracks.add(track)
            }

            val isConfirmed = track.hits >= confirmFrames
            if (isConfirmed && !track.counted) {
                track.counted = true
                newPeople++
            }

            val isInsideNow = det.anchorX in leftLineX..rightLineX
            val jumpedL2R = track.prevX < leftLineX && det.anchorX > rightLineX
            val jumpedR2L = track.prevX > rightLineX && det.anchorX < leftLineX

            var visualState = when {
                !isConfirmed -> TrackVisualState.PENDING
                isInsideNow -> TrackVisualState.TRIGGERED
                else -> TrackVisualState.TRACKED
            }

            if (isConfirmed) {
                val enteredNow = (isInsideNow && !track.insideZone) || jumpedL2R || jumpedR2L
                val frameDx = det.anchorX - track.prevX
                val overallDx = det.anchorX - track.originX

                val directionOk = when (direction) {
                    TriggerDirection.BOTH -> true
                    TriggerDirection.LEFT_TO_RIGHT -> jumpedL2R || frameDx >= 0.005f || overallDx >= 0.01f
                    TriggerDirection.RIGHT_TO_LEFT -> jumpedR2L || frameDx <= -0.005f || overallDx <= -0.01f
                }

                val globalReady = (nowMs - lastGlobalTriggerMs) >= globalCooldownMs
                val canTrigger = if (continuousWhileInside) {
                    (isInsideNow || jumpedL2R || jumpedR2L) && directionOk && globalReady
                } else {
                    val targetReady = (nowMs - track.lastTriggerMs) >= targetCooldownMs
                    enteredNow && directionOk && targetReady && globalReady
                }

                if (canTrigger) {
                    track.lastTriggerMs = nowMs
                    lastGlobalTriggerMs = nowMs
                    shouldFire = true
                    visualState = TrackVisualState.TRIGGERED
                }

                track.insideZone = isInsideNow
            }

            matchedVisuals.add(VisualBox(det, visualState))
        }

        tracks.removeAll { (nowMs - it.lastSeenMs) > trackTimeoutMs }
        return TrackerResult(matchedVisuals, shouldFire, newPeople)
    }
}