package com.fototrigger.sony

import android.hardware.usb.UsbConstants
import android.hardware.usb.UsbDevice
import android.hardware.usb.UsbDeviceConnection
import android.hardware.usb.UsbEndpoint
import android.hardware.usb.UsbInterface
import android.hardware.usb.UsbManager
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

class SonyUsbPtpController(
    private val usbManager: UsbManager,
    private val onStateChanged: (connected: Boolean, statusText: String) -> Unit,
    private val onError: (String) -> Unit
) {
    companion object {
        const val SONY_VID = 0x054C // 1356

        private const val PTP_TYPE_COMMAND = 0x0001
        private const val PTP_TYPE_DATA = 0x0002
        private const val PTP_TYPE_RESPONSE = 0x0003

        private const val OC_OPEN_SESSION = 0x1002
        private const val OC_CLOSE_SESSION = 0x1003

        private const val RC_OK = 0x2001
        private const val RC_DEVICE_BUSY = 0x2019
        private const val RC_SESSION_ALREADY_OPEN = 0x201E

        private const val OC_SONY_SDIO_CONNECT = 0x9201
        private const val OC_SONY_SDIO_GET_EXT_DEVICE_INFO = 0x9202
        private const val OC_SONY_SET_CONTROL_DEVICE_B = 0x9207

        private const val DPC_SONY_S1_HALF_PRESS = 0xD2C1
        private const val DPC_SONY_S2_SHUTTER = 0xD2C2
        private const val BTN_RELEASE = 0x0001
        private const val BTN_PRESS = 0x0002

        private const val BULK_CHUNK_SIZE = 16384
        private const val MIN_PULSE_GAP_MS = 650L
    }

    private data class PtpResponse(val code: Int, val param1: Int = 0)

    private val executor = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())
    private val isConnecting = AtomicBoolean(false)
    private val isPulsing = AtomicBoolean(false)

    private val scratchBuf = ByteArray(BULK_CHUNK_SIZE)
    private val headerBuf = ByteArray(12)

    @Volatile private var connected = false
    @Volatile private var connectedDeviceId = -1
    private var connection: UsbDeviceConnection? = null
    private var usbInterface: UsbInterface? = null
    private var epOut: UsbEndpoint? = null
    private var epIn: UsbEndpoint? = null
    private var txCounter = 1
    private var consecutiveErrors = 0
    private var deviceLabel = "Sony"

    private var lastPulseEndMs = 0L
    private var sessionHoldActive = false

    fun isConnected(): Boolean = connected

    fun connect(device: UsbDevice) {
        if (connected && connectedDeviceId == device.deviceId) return
        if (!isConnecting.compareAndSet(false, true)) return

        postState(false, "USB: Conectando...")
        executor.execute {
            try {
                closeInternal(sendCloseSession = false)

                val iface = findPtpInterface(device)
                    ?: throw IllegalStateException("Não está em PC Remoto")

                var outEp: UsbEndpoint? = null
                var inEp: UsbEndpoint? = null
                for (i in 0 until iface.endpointCount) {
                    val ep = iface.getEndpoint(i)
                    if (ep.type == UsbConstants.USB_ENDPOINT_XFER_BULK) {
                        if (ep.direction == UsbConstants.USB_DIR_OUT) outEp = ep
                        else inEp = ep
                    }
                }
                if (outEp == null || inEp == null) {
                    throw IllegalStateException("Endpoints Bulk ausentes")
                }

                val conn = usbManager.openDevice(device)
                    ?: throw IllegalStateException("Sem permissão USB")
                if (!conn.claimInterface(iface, true)) {
                    conn.close()
                    throw IllegalStateException("Falha ao assumir interface USB")
                }

                connection = conn
                usbInterface = iface
                epOut = outEp
                epIn = inEp

                txCounter = 1
                SystemClock.sleep(250)
                clearEndpointHalt(conn, outEp)
                clearEndpointHalt(conn, inEp)
                runSonyHandshake()

                consecutiveErrors = 0
                sessionHoldActive = false
                lastPulseEndMs = 0L
                connectedDeviceId = device.deviceId
                deviceLabel = device.productName ?: "Sony"
                connected = true
                postState(true, "USB OK: $deviceLabel")
            } catch (e: Exception) {
                closeInternal(sendCloseSession = false)
                postState(false, "Erro USB: ${e.message}")
                postError(e.message ?: "Falha USB")
            } finally {
                isConnecting.set(false)
            }
        }
    }

    private fun runSonyHandshake() {
        val openResp = execSimpleCommand("OpenSession", OC_OPEN_SESSION, 0, 1, timeoutMs = 1500)
        if (openResp.code != RC_OK && openResp.code != RC_SESSION_ALREADY_OPEN) {
            throw IllegalStateException("OpenSession: 0x${openResp.code.toString(16)}")
        }
        for (step in 1..2) {
            val r = execSimpleCommand("SDIO_$step", OC_SONY_SDIO_CONNECT, nextTxId(), step, 0, 0, timeoutMs = 1500)
            if (r.code != RC_OK) throw IllegalStateException("SDIO_$step: 0x${r.code.toString(16)}")
        }
        val info = execSimpleCommand("ExtInfo", OC_SONY_SDIO_GET_EXT_DEVICE_INFO, nextTxId(), 0x00C8, timeoutMs = 1500)
        if (info.code != RC_OK) throw IllegalStateException("ExtInfo: 0x${info.code.toString(16)}")
        val c3 = execSimpleCommand("SDIO_3", OC_SONY_SDIO_CONNECT, nextTxId(), 3, 0, 0, timeoutMs = 1500)
        if (c3.code != RC_OK) throw IllegalStateException("SDIO_3: 0x${c3.code.toString(16)}")
    }

    /**
     * Em vez de segurar S2 continuamente (o que empilha fila na RAM),
     * dispara pulsos espaçados enquanto [hold] for true, sem drenar durante o evento.
     */
    fun setShutterHeld(
        hold: Boolean,
        useHalfPressAf: Boolean,
        onStateChange: ((held: Boolean) -> Unit)? = null
    ) {
        if (!connected) return
        if (!hold) {
            sessionHoldActive = false
            executor.execute {
                if (connected) {
                    releaseButtonsSafe()
                    postState(true, "USB OK: $deviceLabel")
                    onStateChange?.let { cb -> mainHandler.post { cb(false) } }
                }
            }
            return
        }

        sessionHoldActive = true
        pulseInternal(useHalfPressAf) { ok ->
            if (ok) onStateChange?.invoke(true)
        }
    }

    fun pulseTestShot(useHalfPressAf: Boolean, onComplete: (ok: Boolean) -> Unit) {
        pulseInternal(useHalfPressAf, onComplete)
    }

    private fun pulseInternal(useHalfPressAf: Boolean, onComplete: (ok: Boolean) -> Unit) {
        if (!connected) {
            onComplete(false)
            return
        }
        val now = SystemClock.elapsedRealtime()
        if ((now - lastPulseEndMs) < MIN_PULSE_GAP_MS) {
            onComplete(false)
            return
        }
        if (!isPulsing.compareAndSet(false, true)) {
            onComplete(false)
            return
        }

        executor.execute {
            var ok = false
            try {
                if (!connected) return@execute
                postState(true, "Pulso S2: $deviceLabel")

                if (useHalfPressAf) {
                    setControlB("S1", DPC_SONY_S1_HALF_PRESS, BTN_PRESS, timeoutMs = 900)
                    SystemClock.sleep(90)
                }

                val resp = setControlB("S2", DPC_SONY_S2_SHUTTER, BTN_PRESS, timeoutMs = 900)
                if (resp.code == RC_OK || resp.code == RC_DEVICE_BUSY) {
                    ok = true
                    consecutiveErrors = 0
                    SystemClock.sleep(110)
                } else {
                    handleError("S2 press: 0x${resp.code.toString(16)}")
                }
            } catch (e: Exception) {
                handleError(e.message ?: "Erro pulso S2")
            } finally {
                releaseButtonsSafe()
                lastPulseEndMs = SystemClock.elapsedRealtime()
                isPulsing.set(false)
                if (connected) {
                    val label = if (sessionHoldActive) "Ativo (pulso): $deviceLabel" else "USB OK: $deviceLabel"
                    postState(true, label)
                }
                mainHandler.post { onComplete(ok) }
            }
        }
    }

    private fun releaseButtonsSafe() {
        try { setControlB("S2rel", DPC_SONY_S2_SHUTTER, BTN_RELEASE, timeoutMs = 500) } catch (_: Exception) {}
        try { setControlB("S1rel", DPC_SONY_S1_HALF_PRESS, BTN_RELEASE, timeoutMs = 500) } catch (_: Exception) {}
    }

    fun disconnect() {
        sessionHoldActive = false
        executor.execute {
            closeInternal(sendCloseSession = true)
            postState(false, "Sessão encerrada — confira o SD")
        }
    }

    fun shutdown() {
        sessionHoldActive = false
        executor.execute { closeInternal(sendCloseSession = true) }
        executor.shutdown()
    }

    private fun closeInternal(sendCloseSession: Boolean) {
        val wasConnected = connected
        connected = false
        connectedDeviceId = -1
        isPulsing.set(false)
        try {
            if (wasConnected && connection != null && epOut != null && epIn != null) {
                releaseButtonsSafe()
                if (sendCloseSession) {
                    SystemClock.sleep(300)
                    execSimpleCommand("Close", OC_CLOSE_SESSION, nextTxId(), timeoutMs = 800)
                }
            }
        } catch (_: Exception) {}
        try {
            usbInterface?.let { connection?.releaseInterface(it) }
            connection?.close()
        } catch (_: Exception) {}
        connection = null
        usbInterface = null
        epOut = null
        epIn = null
    }

    private fun handleError(msg: String) {
        consecutiveErrors++
        postError(msg)
        if (consecutiveErrors >= 4) {
            closeInternal(sendCloseSession = false)
            postState(false, "USB caiu: $msg")
        }
    }

    private fun clearEndpointHalt(conn: UsbDeviceConnection, ep: UsbEndpoint) {
        try {
            conn.controlTransfer(0x02, 0x01, 0x00, ep.address, null, 0, 400)
        } catch (_: Exception) {}
    }

    private fun setControlB(stage: String, dpc: Int, value: Int, timeoutMs: Int): PtpResponse {
        val txId = nextTxId()
        sendCommandPacket(stage, OC_SONY_SET_CONTROL_DEVICE_B, txId, intArrayOf(dpc), timeoutMs)
        val payload = byteArrayOf((value and 0xFF).toByte(), ((value shr 8) and 0xFF).toByte())
        sendDataPacket(stage, OC_SONY_SET_CONTROL_DEVICE_B, txId, payload, timeoutMs)
        return readResponse(stage, timeoutMs)
    }

    private fun execSimpleCommand(
        stage: String,
        opcode: Int,
        txId: Int,
        vararg params: Int,
        timeoutMs: Int = 1200
    ): PtpResponse {
        sendCommandPacket(stage, opcode, txId, params, timeoutMs)
        return readResponse(stage, timeoutMs)
    }

    private fun sendCommandPacket(stage: String, opcode: Int, txId: Int, params: IntArray, timeoutMs: Int) {
        val length = 12 + params.size * 4
        val buf = ByteBuffer.allocate(length).order(ByteOrder.LITTLE_ENDIAN)
        buf.putInt(length)
        buf.putShort(PTP_TYPE_COMMAND.toShort())
        buf.putShort(opcode.toShort())
        buf.putInt(txId)
        for (p in params) buf.putInt(p)
        writeAll(stage, buf.array(), timeoutMs)
    }

    private fun sendDataPacket(stage: String, opcode: Int, txId: Int, payload: ByteArray, timeoutMs: Int) {
        val length = 12 + payload.size
        val buf = ByteBuffer.allocate(length).order(ByteOrder.LITTLE_ENDIAN)
        buf.putInt(length)
        buf.putShort(PTP_TYPE_DATA.toShort())
        buf.putShort(opcode.toShort())
        buf.putInt(txId)
        buf.put(payload)
        writeAll(stage, buf.array(), timeoutMs)
    }

    private fun writeAll(stage: String, data: ByteArray, timeoutMs: Int) {
        val conn = connection ?: throw IllegalStateException("$stage: fechado")
        val out = epOut ?: throw IllegalStateException("$stage: OUT nulo")
        val deadline = SystemClock.elapsedRealtime() + timeoutMs
        var offset = 0
        while (offset < data.size) {
            val rem = (deadline - SystemClock.elapsedRealtime()).toInt()
            if (rem <= 0) throw IllegalStateException("$stage: timeout escrita")
            val chunk = minOf(BULK_CHUNK_SIZE, data.size - offset)
            val sent = conn.bulkTransfer(out, data, offset, chunk, rem)
            if (sent < 0) throw IllegalStateException("$stage: OUT $sent")
            if (sent > 0) offset += sent else SystemClock.sleep(15)
        }
    }

    private fun readResponse(stage: String, timeoutMs: Int): PtpResponse {
        val conn = connection ?: throw IllegalStateException("$stage: fechado")
        val inEp = epIn ?: throw IllegalStateException("$stage: IN nulo")
        val deadline = SystemClock.elapsedRealtime() + timeoutMs
        repeat(8) {
            val got = readNonZero(conn, inEp, scratchBuf, scratchBuf.size, deadline, stage)
            var total = got
            while (total < 12) {
                val m = readNonZero(conn, inEp, headerBuf, 12 - total, deadline, stage)
                System.arraycopy(headerBuf, 0, scratchBuf, total, m)
                total += m
            }
            val bb = ByteBuffer.wrap(scratchBuf, 0, total).order(ByteOrder.LITTLE_ENDIAN)
            val pktLen = bb.getInt(0).toLong() and 0xFFFFFFFFL
            val pktType = bb.getShort(4).toInt() and 0xFFFF
            val code = bb.getShort(6).toInt() and 0xFFFF
            val param1 = if (pktLen >= 16 && total >= 16) bb.getInt(12) else 0
            var consumed = total.toLong()
            while (consumed < pktLen) {
                val toRead = minOf(scratchBuf.size.toLong(), pktLen - consumed).toInt()
                consumed += readNonZero(conn, inEp, scratchBuf, toRead, deadline, stage)
            }
            if (pktType == PTP_TYPE_RESPONSE) return PtpResponse(code, param1)
        }
        throw IllegalStateException("$stage: sem resposta")
    }

    private fun readNonZero(
        conn: UsbDeviceConnection,
        ep: UsbEndpoint,
        dest: ByteArray,
        len: Int,
        deadline: Long,
        stage: String
    ): Int {
        while (true) {
            val rem = (deadline - SystemClock.elapsedRealtime()).toInt()
            if (rem <= 0) throw IllegalStateException("$stage: timeout leitura")
            val n = conn.bulkTransfer(ep, dest, len, rem)
            if (n > 0) return n
            if (n < 0) throw IllegalStateException("$stage: IN $n")
            SystemClock.sleep(15)
        }
    }

    private fun findPtpInterface(device: UsbDevice): UsbInterface? {
        for (i in 0 until device.interfaceCount) {
            val iface = device.getInterface(i)
            if (iface.interfaceClass == UsbConstants.USB_CLASS_STILL_IMAGE) return iface
        }
        return null
    }

    private fun nextTxId(): Int {
        val id = txCounter++
        if (txCounter <= 0) txCounter = 1
        return id
    }

    private fun postState(ok: Boolean, text: String) = mainHandler.post { onStateChanged(ok, text) }
    private fun postError(msg: String) = mainHandler.post { onError(msg) }
}