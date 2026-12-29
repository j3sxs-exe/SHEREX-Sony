package com.fototrigger.sony

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.os.SystemClock
import androidx.camera.core.ImageProxy
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import kotlin.math.pow
import kotlin.math.roundToInt

class MultiPersonDetector(private val context: Context) {

    data class PreparedFrame(
        val bitmap: Bitmap,
        val shadowBoosted: Boolean,
        val srcW: Int,
        val srcH: Int
    )

    data class DetectionOutput(
        val boxes: List<NormalizedBox>,
        val aspect: Float,
        val inferenceMs: Long,
        val shadowBoosted: Boolean,
        val modelTag: String,
        val error: String? = null
    )

    private data class RawCandidate(
        val cx: Float,
        val cy: Float,
        val bw: Float,
        val bh: Float,
        val score: Float
    )

    private data class Candidate(
        val box: NormalizedBox,
        val score: Float
    )

    companion object {
        private const val NUM_THREADS = 4
        private const val SCORE_THRESHOLD = 0.28f
        private const val NMS_IOU_THRESHOLD = 0.45f
        private const val MAX_RAW_CANDIDATES = 60
        private const val SHADOW_CHECK_INTERVAL = 6
        private const val FACE_WORK_MAX_SIDE = 448
        private val LETTERBOX_COLOR = Color.rgb(114, 114, 114)
    }

    private var interpreter: Interpreter? = null
    private var initAttempted = false
    private var initError: String? = null
    private var modelTag = "SEM MODELO"

    // Formato de entrada lido dinamicamente do modelo
    private var inputW = 416
    private var inputH = 416
    private var inputChannelsFirst = false
    private var inputDataType: DataType = DataType.FLOAT32
    private var inputScale = 1f
    private var inputZeroPoint = 0

    // Formato de saída lido dinamicamente do modelo
    private var outChannelsFirst = true
    private var outChannels = 84
    private var outAnchors = 3549
    private var outDataType: DataType = DataType.FLOAT32
    private var outScale = 1f
    private var outZeroPoint = 0

    // Buffers reutilizáveis (evita alocação / GC por quadro)
    private var srcBitmap: Bitmap? = null
    private var rowBuf: ByteArray? = null
    private var dstBytes: ByteArray? = null

    private var inputBitmap: Bitmap? = null
    private var inputCanvas: Canvas? = null
    private var inputPixels: IntArray? = null
    private var inputBuffer: ByteBuffer? = null
    private var inputFloats: FloatArray? = null
    private var inputBytes: ByteArray? = null

    private var outBuffer: ByteBuffer? = null
    private var outFloats: FloatArray? = null
    private var outBytes: ByteArray? = null

    // Buffer separado apenas para o modo "Det: Rosto" (sem letterbox)
    private var faceWorkBitmap: Bitmap? = null
    private var faceWorkCanvas: Canvas? = null
    private var faceWorkPixels: IntArray? = null

    private var shadowFrameCounter = 0
    private var cachedShadowBoost = false

    private val drawPaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val drawMatrix = Matrix()

    // Tabelas de lookup pré-calculadas (zero pow/divisão por pixel)
    private val gammaIntLut = IntArray(256) { i ->
        ((i / 255.0).pow(0.72) * 255.0).toInt().coerceIn(0, 255)
    }
    private val normLut = FloatArray(256) { i -> i / 255f }
    private val gammaNormLut = FloatArray(256) { i -> gammaIntLut[i] / 255f }
    private var quantLut = ByteArray(256)
    private var gammaQuantLut = ByteArray(256)

    fun detect(proxy: ImageProxy): DetectionOutput {
        ensureInitialized()
        val interp = interpreter
        if (interp == null) {
            return DetectionOutput(
                boxes = emptyList(),
                aspect = 16f / 9f,
                inferenceMs = 0L,
                shadowBoosted = false,
                modelTag = modelTag,
                error = initError ?: "Coloque yolo11n.tflite em app/src/main/assets/"
            )
        }

        val srcW = proxy.width
        val srcH = proxy.height
        val sBmp = copyRgbaToSrcBitmap(proxy)
            ?: return DetectionOutput(
                boxes = emptyList(),
                aspect = 16f / 9f,
                inferenceMs = 0L,
                shadowBoosted = false,
                modelTag = modelTag,
                error = "Falha ao converter quadro RGBA"
            )

        val rot = proxy.imageInfo.rotationDegrees
        val rotW = if (rot == 90 || rot == 270) srcH else srcW
        val rotH = if (rot == 90 || rot == 270) srcW else srcH
        val aspect = if (rotH > 0) rotW.toFloat() / rotH.toFloat() else 16f / 9f
        val fullTag = "$modelTag ${srcW}x${srcH}"

        // Letterbox preservando a proporção real dos corredores
        val fitScale = minOf(inputW.toFloat() / rotW.toFloat(), inputH.toFloat() / rotH.toFloat())
        val scaledW = rotW * fitScale
        val scaledH = rotH * fitScale
        val padX = (inputW - scaledW) * 0.5f
        val padY = (inputH - scaledH) * 0.5f

        val iBmp = inputBitmap!!
        val iCanvas = inputCanvas!!
        drawMatrix.reset()
        drawMatrix.postTranslate(-srcW * 0.5f, -srcH * 0.5f)
        drawMatrix.postRotate(rot.toFloat())
        drawMatrix.postScale(fitScale, fitScale)
        drawMatrix.postTranslate(inputW * 0.5f, inputH * 0.5f)

        iCanvas.drawColor(LETTERBOX_COLOR)
        iCanvas.drawBitmap(sBmp, drawMatrix, drawPaint)

        val pixels = inputPixels!!
        iBmp.getPixels(pixels, 0, inputW, 0, 0, inputW, inputH)

        // Checa luz somente dentro da área útil (sem contar barras cinzas do letterbox)
        val shadowBoosted = updateShadowBoostDecision(
            pixels = pixels,
            strideW = inputW,
            startX = padX.toInt().coerceIn(0, inputW - 1),
            endX = (padX + scaledW).toInt().coerceIn(1, inputW),
            startY = padY.toInt().coerceIn(0, inputH - 1),
            endY = (padY + scaledH).toInt().coerceIn(1, inputH)
        )

        packInputBuffer(pixels, shadowBoosted)

        val inBuf = inputBuffer!!
        val oBuf = outBuffer!!
        inBuf.rewind()
        oBuf.rewind()

        val startMs = SystemClock.elapsedRealtime()
        try {
            interp.run(inBuf, oBuf)
        } catch (e: Exception) {
            return DetectionOutput(
                boxes = emptyList(),
                aspect = aspect,
                inferenceMs = SystemClock.elapsedRealtime() - startMs,
                shadowBoosted = shadowBoosted,
                modelTag = fullTag,
                error = "Erro YOLO: ${e.message}"
            )
        }
        val elapsedMs = SystemClock.elapsedRealtime() - startMs

        val cleanBoxes = decodeAndUnletterbox(oBuf, padX, padY, scaledW, scaledH)
        return DetectionOutput(
            boxes = cleanBoxes,
            aspect = aspect,
            inferenceMs = elapsedMs,
            shadowBoosted = shadowBoosted,
            modelTag = fullTag,
            error = null
        )
    }

    private fun packInputBuffer(pixels: IntArray, applyShadowBoost: Boolean) {
        val total = inputW * inputH
        val inBuf = inputBuffer!!
        inBuf.rewind()

        if (inputDataType == DataType.FLOAT32) {
            val lut = if (applyShadowBoost) gammaNormLut else normLut
            val floats = inputFloats!!
            if (!inputChannelsFirst) {
                var o = 0
                for (i in 0 until total) {
                    val c = pixels[i]
                    floats[o++] = lut[(c shr 16) and 0xFF]
                    floats[o++] = lut[(c shr 8) and 0xFF]
                    floats[o++] = lut[c and 0xFF]
                }
            } else {
                val plane = total
                for (i in 0 until total) {
                    val c = pixels[i]
                    floats[i] = lut[(c shr 16) and 0xFF]
                    floats[i + plane] = lut[(c shr 8) and 0xFF]
                    floats[i + plane * 2] = lut[c and 0xFF]
                }
            }
            inBuf.asFloatBuffer().put(floats)
        } else {
            val lut = if (applyShadowBoost) gammaQuantLut else quantLut
            val bytes = inputBytes!!
            if (!inputChannelsFirst) {
                var o = 0
                for (i in 0 until total) {
                    val c = pixels[i]
                    bytes[o++] = lut[(c shr 16) and 0xFF]
                    bytes[o++] = lut[(c shr 8) and 0xFF]
                    bytes[o++] = lut[c and 0xFF]
                }
            } else {
                val plane = total
                for (i in 0 until total) {
                    val c = pixels[i]
                    bytes[i] = lut[(c shr 16) and 0xFF]
                    bytes[i + plane] = lut[(c shr 8) and 0xFF]
                    bytes[i + plane * 2] = lut[c and 0xFF]
                }
            }
            inBuf.put(bytes)
        }
    }

    private fun readOutFloat(index: Int): Float {
        return when (outDataType) {
            DataType.FLOAT32 -> outFloats!![index]
            DataType.INT8 -> (outBytes!![index].toInt() - outZeroPoint) * outScale
            DataType.UINT8 -> ((outBytes!![index].toInt() and 0xFF) - outZeroPoint) * outScale
            else -> 0f
        }
    }

    private fun decodeAndUnletterbox(
        oBuf: ByteBuffer,
        padX: Float,
        padY: Float,
        scaledW: Float,
        scaledH: Float
    ): List<NormalizedBox> {
        oBuf.rewind()
        if (outDataType == DataType.FLOAT32) {
            oBuf.asFloatBuffer().get(outFloats!!)
        } else {
            oBuf.get(outBytes!!)
        }

        val rawCandidates = mutableListOf<RawCandidate>()
        var maxCoord = 0f

        if (outChannelsFirst) {
            // Layout padrão Ultralytics: [1, 84, N] -> classe 0 ("person") no canal 4
            val personOffset = 4 * outAnchors
            val cyOffset = outAnchors
            val bwOffset = 2 * outAnchors
            val bhOffset = 3 * outAnchors
            for (i in 0 until outAnchors) {
                val score = readOutFloat(personOffset + i)
                if (score < SCORE_THRESHOLD) continue
                val cx = readOutFloat(i)
                val cy = readOutFloat(cyOffset + i)
                val bw = readOutFloat(bwOffset + i)
                val bh = readOutFloat(bhOffset + i)
                if (bw <= 0f || bh <= 0f) continue
                if (cx > maxCoord) maxCoord = cx
                if (cy > maxCoord) maxCoord = cy
                if (bw > maxCoord) maxCoord = bw
                if (bh > maxCoord) maxCoord = bh
                rawCandidates.add(RawCandidate(cx, cy, bw, bh, score))
            }
        } else {
            // Layout alternativo transposto: [1, N, 84]
            for (i in 0 until outAnchors) {
                val base = i * outChannels
                val score = readOutFloat(base + 4)
                if (score < SCORE_THRESHOLD) continue
                val cx = readOutFloat(base)
                val cy = readOutFloat(base + 1)
                val bw = readOutFloat(base + 2)
                val bh = readOutFloat(base + 3)
                if (bw <= 0f || bh <= 0f) continue
                if (cx > maxCoord) maxCoord = cx
                if (cy > maxCoord) maxCoord = cy
                if (bw > maxCoord) maxCoord = bw
                if (bh > maxCoord) maxCoord = bh
                rawCandidates.add(RawCandidate(cx, cy, bw, bh, score))
            }
        }

        if (rawCandidates.isEmpty()) return emptyList()

        // Limita pré-NMS para os melhores candidatos (garante NMS ultrarrápido em multidão)
        val trimmed = if (rawCandidates.size > MAX_RAW_CANDIDATES) {
            rawCandidates.sortedByDescending { it.score }.subList(0, MAX_RAW_CANDIDATES)
        } else {
            rawCandidates
        }

        // Suporta saída normalizada [0, 1] e saída em pixels [0, imgsz]
        val multW = if (maxCoord > 2f) 1f else inputW.toFloat()
        val multH = if (maxCoord > 2f) 1f else inputH.toFloat()

        val candidates = mutableListOf<Candidate>()
        for (rc in trimmed) {
            val px1 = (rc.cx - rc.bw * 0.5f) * multW
            val py1 = (rc.cy - rc.bh * 0.5f) * multH
            val px2 = (rc.cx + rc.bw * 0.5f) * multW
            val py2 = (rc.cy + rc.bh * 0.5f) * multH

            val left = ((px1 - padX) / scaledW).coerceIn(0f, 1f)
            val top = ((py1 - padY) / scaledH).coerceIn(0f, 1f)
            val right = ((px2 - padX) / scaledW).coerceIn(0f, 1f)
            val bottom = ((py2 - padY) / scaledH).coerceIn(0f, 1f)

            val boxW = right - left
            val boxH = bottom - top

            // Aceita corredores distantes em grande angular (5,5% da altura)
            if (boxH < 0.055f || boxW < 0.02f) continue
            // Descarta caixas gigantes falsas ocupando quase toda a tela
            if (boxW > 0.85f && boxH > 0.90f) continue
            // Descarta faixas horizontais extremas, mantendo ciclistas/atletas inclinados
            if (boxW > boxH * 2.2f) continue

            val anchorX = (left + right) * 0.5f
            val anchorY = top + boxH * 0.42f
            candidates.add(
                Candidate(
                    box = NormalizedBox(left, top, right, bottom, anchorX, anchorY),
                    score = rc.score
                )
            )
        }

        return applyNms(candidates, NMS_IOU_THRESHOLD).map { it.box }
    }

    fun prepareUprightBitmap(proxy: ImageProxy): PreparedFrame? {
        val srcW = proxy.width
        val srcH = proxy.height
        val sBmp = copyRgbaToSrcBitmap(proxy) ?: return null

        val rot = proxy.imageInfo.rotationDegrees
        val rotW = if (rot == 90 || rot == 270) srcH else srcW
        val rotH = if (rot == 90 || rot == 270) srcW else srcH
        val scale = (FACE_WORK_MAX_SIDE.toFloat() / maxOf(rotW, rotH).toFloat()).coerceAtMost(1f)
        val dstW = (rotW * scale).toInt().coerceAtLeast(1)
        val dstH = (rotH * scale).toInt().coerceAtLeast(1)

        var wBmp = faceWorkBitmap
        var wCanvas = faceWorkCanvas
        if (wBmp == null || wBmp.width != dstW || wBmp.height != dstH || wCanvas == null) {
            wBmp?.recycle()
            wBmp = Bitmap.createBitmap(dstW, dstH, Bitmap.Config.ARGB_8888)
            wCanvas = Canvas(wBmp)
            faceWorkBitmap = wBmp
            faceWorkCanvas = wCanvas
        }

        drawMatrix.reset()
        drawMatrix.postTranslate(-srcW * 0.5f, -srcH * 0.5f)
        drawMatrix.postRotate(rot.toFloat())
        drawMatrix.postScale(scale, scale)
        drawMatrix.postTranslate(dstW * 0.5f, dstH * 0.5f)

        wCanvas.drawColor(Color.BLACK)
        wCanvas.drawBitmap(sBmp, drawMatrix, drawPaint)

        val total = dstW * dstH
        var pixels = faceWorkPixels
        if (pixels == null || pixels.size != total) {
            pixels = IntArray(total)
            faceWorkPixels = pixels
        }
        wBmp.getPixels(pixels, 0, dstW, 0, 0, dstW, dstH)

        val boosted = updateShadowBoostDecision(pixels, dstW, 0, dstW, 0, dstH)
        if (boosted) {
            for (i in 0 until total) {
                val c = pixels[i]
                val a = c and 0xFF000000.toInt()
                val r = gammaIntLut[(c shr 16) and 0xFF]
                val g = gammaIntLut[(c shr 8) and 0xFF]
                val b = gammaIntLut[c and 0xFF]
                pixels[i] = a or (r shl 16) or (g shl 8) or b
            }
            wBmp.setPixels(pixels, 0, dstW, 0, 0, dstW, dstH)
        }

        return PreparedFrame(wBmp, boosted, srcW, srcH)
    }

    private fun copyRgbaToSrcBitmap(proxy: ImageProxy): Bitmap? {
        if (proxy.planes.isEmpty()) return null
        val srcW = proxy.width
        val srcH = proxy.height
        if (srcW <= 0 || srcH <= 0) return null

        val plane = proxy.planes[0]
        val buffer = plane.buffer
        buffer.rewind()
        val pixelStride = plane.pixelStride
        val rowStride = plane.rowStride
        val bytesPerRow = srcW * 4

        var sBmp = srcBitmap
        if (sBmp == null || sBmp.width != srcW || sBmp.height != srcH) {
            sBmp?.recycle()
            sBmp = Bitmap.createBitmap(srcW, srcH, Bitmap.Config.ARGB_8888)
            srcBitmap = sBmp
        }

        if (pixelStride == 4 && rowStride == bytesPerRow && buffer.remaining() >= bytesPerRow * srcH) {
            sBmp.copyPixelsFromBuffer(buffer)
        } else {
            var rBuf = rowBuf
            if (rBuf == null || rBuf.size < rowStride) {
                rBuf = ByteArray(rowStride)
                rowBuf = rBuf
            }
            val totalBytes = bytesPerRow * srcH
            var dBytes = dstBytes
            if (dBytes == null || dBytes.size != totalBytes) {
                dBytes = ByteArray(totalBytes)
                dstBytes = dBytes
            }
            for (y in 0 until srcH) {
                val rem = buffer.remaining()
                if (rem <= 0) break
                val toRead = minOf(rowStride, rem)
                buffer.get(rBuf, 0, toRead)
                val copyLen = minOf(bytesPerRow, toRead)
                System.arraycopy(rBuf, 0, dBytes, y * bytesPerRow, copyLen)
            }
            sBmp.copyPixelsFromBuffer(ByteBuffer.wrap(dBytes))
        }
        return sBmp
    }

    private fun updateShadowBoostDecision(
        pixels: IntArray,
        strideW: Int,
        startX: Int,
        endX: Int,
        startY: Int,
        endY: Int
    ): Boolean {
        val shouldSample = (shadowFrameCounter % SHADOW_CHECK_INTERVAL == 0)
        shadowFrameCounter++
        if (!shouldSample) return cachedShadowBoost

        val roiW = (endX - startX).coerceAtLeast(1)
        val roiH = (endY - startY).coerceAtLeast(1)
        val stepX = (roiW / 16).coerceAtLeast(1)
        val stepY = (roiH / 16).coerceAtLeast(1)

        var lumaSum = 0L
        var darkCount = 0
        var samples = 0
        var y = startY
        while (y < endY) {
            val rowOffset = y * strideW
            var x = startX
            while (x < endX) {
                val c = pixels[rowOffset + x]
                val r = (c shr 16) and 0xFF
                val g = (c shr 8) and 0xFF
                val b = c and 0xFF
                val luma = (r * 77 + g * 150 + b * 29) shr 8
                lumaSum += luma
                if (luma < 70) darkCount++
                samples++
                x += stepX
            }
            y += stepY
        }

        val avgLuma = if (samples > 0) lumaSum.toFloat() / samples else 128f
        val darkRatio = if (samples > 0) darkCount.toFloat() / samples else 0f
        cachedShadowBoost = (avgLuma < 90f || darkRatio > 0.58f)
        return cachedShadowBoost
    }

    private fun ensureInitialized() {
        if (initAttempted) return
        initAttempted = true

        val assets = try {
            context.assets.list("")?.toList() ?: emptyList()
        } catch (_: Exception) {
            emptyList()
        }

        val chosenModel = assets.firstOrNull { it.equals("yolo11n.tflite", ignoreCase = true) }
            ?: assets.firstOrNull { it.equals("yolov8n.tflite", ignoreCase = true) }
            ?: assets.firstOrNull {
                it.contains("yolo", ignoreCase = true) && it.endsWith(".tflite", ignoreCase = true)
            }

        if (chosenModel == null) {
            modelTag = "SEM YOLO"
            initError = "Coloque yolo11n.tflite (ou yolov8n.tflite) em app/src/main/assets/"
            return
        }

        try {
            val modelBuffer = loadModelBuffer(chosenModel)
            val options = Interpreter.Options().apply {
                setNumThreads(NUM_THREADS)
                setUseXNNPACK(true)
                setUseNNAPI(false)
            }
            val interp = Interpreter(modelBuffer, options)

            val inTensor = interp.getInputTensor(0)
            val inShape = inTensor.shape()
            if (inShape.size != 4) {
                interp.close()
                initError = "Entrada inesperada no modelo: ${inShape.contentToString()}"
                return
            }

            if (inShape[1] == 3 && inShape[3] != 3) {
                inputChannelsFirst = true
                inputH = inShape[2]
                inputW = inShape[3]
            } else {
                inputChannelsFirst = false
                inputH = inShape[1]
                inputW = inShape[2]
            }
            inputDataType = inTensor.dataType()
            val inQuant = inTensor.quantizationParams()
            inputScale = if (inQuant.scale != 0f) inQuant.scale else 1f
            inputZeroPoint = inQuant.zeroPoint

            val outTensor = interp.getOutputTensor(0)
            val outShape = outTensor.shape()
            if (outShape.size != 3) {
                interp.close()
                initError = "Saída inesperada no modelo: ${outShape.contentToString()} (exporte com nms=False)"
                return
            }
            if (outShape[1] < outShape[2]) {
                outChannelsFirst = true
                outChannels = outShape[1]
                outAnchors = outShape[2]
            } else {
                outChannelsFirst = false
                outAnchors = outShape[1]
                outChannels = outShape[2]
            }
            if (outChannels < 5) {
                interp.close()
                initError = "Modelo sem canais suficientes: ${outShape.contentToString()}"
                return
            }
            outDataType = outTensor.dataType()
            val outQuant = outTensor.quantizationParams()
            outScale = if (outQuant.scale != 0f) outQuant.scale else 1f
            outZeroPoint = outQuant.zeroPoint

            // Aloca buffers reutilizáveis para o tamanho exato deste modelo
            val totalPixels = inputW * inputH
            inputBitmap = Bitmap.createBitmap(inputW, inputH, Bitmap.Config.ARGB_8888)
            inputCanvas = Canvas(inputBitmap!!)
            inputPixels = IntArray(totalPixels)

            if (inputDataType == DataType.FLOAT32) {
                inputBuffer = ByteBuffer.allocateDirect(totalPixels * 3 * 4).order(ByteOrder.nativeOrder())
                inputFloats = FloatArray(totalPixels * 3)
                inputBytes = null
            } else {
                inputBuffer = ByteBuffer.allocateDirect(totalPixels * 3).order(ByteOrder.nativeOrder())
                inputBytes = ByteArray(totalPixels * 3)
                inputFloats = null
                val minVal = if (inputDataType == DataType.INT8) -128 else 0
                val maxVal = if (inputDataType == DataType.INT8) 127 else 255
                quantLut = ByteArray(256) { i ->
                    ((normLut[i] / inputScale) + inputZeroPoint).roundToInt().coerceIn(minVal, maxVal).toByte()
                }
                gammaQuantLut = ByteArray(256) { i ->
                    ((gammaNormLut[i] / inputScale) + inputZeroPoint).roundToInt().coerceIn(minVal, maxVal).toByte()
                }
            }

            outBuffer = ByteBuffer.allocateDirect(outTensor.numBytes()).order(ByteOrder.nativeOrder())
            if (outDataType == DataType.FLOAT32) {
                outFloats = FloatArray(outTensor.numBytes() / 4)
                outBytes = null
            } else {
                outBytes = ByteArray(outTensor.numBytes())
                outFloats = null
            }

            val familyTag = when {
                chosenModel.contains("11") -> "Y11"
                chosenModel.contains("8") -> "Y8"
                else -> "YOLO"
            }
            val quantTag = when (inputDataType) {
                DataType.INT8 -> "/I8"
                DataType.UINT8 -> "/U8"
                else -> ""
            }
            modelTag = "$familyTag/${inputW}${quantTag}"
            interpreter = interp
            initError = null
        } catch (e: Throwable) {
            interpreter = null
            modelTag = "YOLO/ERR"
            initError = "Erro ao abrir $chosenModel: ${e.message}"
        }
    }

    private fun loadModelBuffer(assetName: String): ByteBuffer {
        return try {
            context.assets.openFd(assetName).use { fd ->
                FileInputStream(fd.fileDescriptor).use { input ->
                    input.channel.map(
                        FileChannel.MapMode.READ_ONLY,
                        fd.startOffset,
                        fd.declaredLength
                    )
                }
            }
        } catch (_: Exception) {
            val bytes = context.assets.open(assetName).use { it.readBytes() }
            ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).apply {
                put(bytes)
                rewind()
            }
        }
    }

    private fun applyNms(items: List<Candidate>, iouThreshold: Float): List<Candidate> {
        val sorted = items.sortedByDescending { it.score }
        val kept = mutableListOf<Candidate>()
        for (cand in sorted) {
            if (kept.none { computeIou(it.box, cand.box) > iouThreshold }) {
                kept.add(cand)
            }
        }
        return kept
    }

    private fun computeIou(a: NormalizedBox, b: NormalizedBox): Float {
        val interLeft = maxOf(a.left, b.left)
        val interTop = maxOf(a.top, b.top)
        val interRight = minOf(a.right, b.right)
        val interBottom = minOf(a.bottom, b.bottom)
        val interW = maxOf(0f, interRight - interLeft)
        val interH = maxOf(0f, interBottom - interTop)
        val interArea = interW * interH
        if (interArea <= 0f) return 0f

        val areaA = maxOf(0f, a.right - a.left) * maxOf(0f, a.bottom - a.top)
        val areaB = maxOf(0f, b.right - b.left) * maxOf(0f, b.bottom - b.top)
        val union = areaA + areaB - interArea
        return if (union > 0f) interArea / union else 0f
    }

    fun close() {
        try { interpreter?.close() } catch (_: Exception) {}
        interpreter = null
        try { srcBitmap?.recycle() } catch (_: Exception) {}
        srcBitmap = null
        try { inputBitmap?.recycle() } catch (_: Exception) {}
        inputBitmap = null
        inputCanvas = null
        try { faceWorkBitmap?.recycle() } catch (_: Exception) {}
        faceWorkBitmap = null
        faceWorkCanvas = null
    }
}