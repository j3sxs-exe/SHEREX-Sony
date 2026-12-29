package com.fototrigger.sony

import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

class SonyWifiRemoteController(
    private val onStateChanged: (connected: Boolean, statusText: String) -> Unit,
    private val onError: (String) -> Unit
) {
    private val executor = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())
    private val busy = AtomicBoolean(false)

    @Volatile var baseCameraUrl: String = "http://192.168.122.1:10000/sony/camera"
    @Volatile private var connected = false
    @Volatile private var contShootingActive = false
    @Volatile private var supportsContShooting = false
    private var rpcId = 1

    fun isConnected(): Boolean = connected

    fun connect(url: String = baseCameraUrl) {
        baseCameraUrl = normalizeCameraUrl(url)
        if (!busy.compareAndSet(false, true)) return

        postState(false, "Wi-Fi: Testando...")
        executor.execute {
            try {
                val methods = fetchAvailableMethods()
                supportsContShooting = methods.contains("startContShooting")
                if (supportsContShooting) {
                    tryStopContShootingQuietly()
                }
                connected = true
                contShootingActive = false
                val modeTag = if (supportsContShooting) "CONT+FOTO" else "FOTO"
                postState(true, "Wi-Fi OK ($modeTag): $baseCameraUrl")
            } catch (e: Exception) {
                connected = false
                contShootingActive = false
                supportsContShooting = false
                postState(false, "Wi-Fi erro: ${e.message}")
                postError(e.message ?: "Falha Wi-Fi")
            } finally {
                busy.set(false)
            }
        }
    }

    fun disconnect() {
        executor.execute {
            if (contShootingActive || supportsContShooting) {
                tryStopContShootingQuietly()
            }
            contShootingActive = false
            connected = false
            postState(false, "Wi-Fi: Desligado (toque p/ ligar)")
        }
    }

    fun setShutterHeld(
        hold: Boolean,
        onStateChange: ((active: Boolean) -> Unit)? = null
    ) {
        if (!connected) return

        if (!hold) {
            if (!contShootingActive) {
                mainHandler.post { onStateChange?.invoke(false) }
                return
            }
            executor.execute {
                tryStopContShootingQuietly()
                contShootingActive = false
                if (connected) postState(true, "Wi-Fi OK: Pronto")
                mainHandler.post { onStateChange?.invoke(false) }
            }
            return
        }

        if (!busy.compareAndSet(false, true)) return
        executor.execute {
            try {
                if (supportsContShooting) {
                    if (!contShootingActive) {
                        val started = tryStartContShooting()
                        if (started) {
                            contShootingActive = true
                            postState(true, "Wi-Fi: Rajada ativa")
                            mainHandler.post { onStateChange?.invoke(true) }
                            return@execute
                        }
                    } else {
                        mainHandler.post { onStateChange?.invoke(true) }
                        return@execute
                    }
                }

                val ok = callTakePicture()
                if (ok) {
                    postState(true, "Wi-Fi: Disparo enviado")
                    mainHandler.post { onStateChange?.invoke(true) }
                }
            } catch (e: Exception) {
                contShootingActive = false
                postError(e.message ?: "Erro Wi-Fi")
                postState(connected, "Wi-Fi aviso: ${e.message}")
            } finally {
                busy.set(false)
            }
        }
    }

    fun pulseTestShot(onComplete: (ok: Boolean) -> Unit) {
        if (!connected) {
            mainHandler.post { onComplete(false) }
            return
        }
        if (!busy.compareAndSet(false, true)) {
            mainHandler.post { onComplete(false) }
            return
        }

        executor.execute {
            var ok = false
            try {
                val wasCont = contShootingActive
                if (wasCont) {
                    tryStopContShootingQuietly()
                    contShootingActive = false
                    SystemClock.sleep(160)
                }

                ok = callTakePicture()
                if (!ok && supportsContShooting) {
                    ok = tryStartContShooting()
                    if (ok) {
                        SystemClock.sleep(220)
                        tryStopContShootingQuietly()
                    }
                }

                if (wasCont && supportsContShooting) {
                    SystemClock.sleep(160)
                    if (tryStartContShooting()) {
                        contShootingActive = true
                        postState(true, "Wi-Fi: Rajada ativa")
                    }
                }
            } catch (e: Exception) {
                postError(e.message ?: "Erro teste Wi-Fi")
            } finally {
                busy.set(false)
                mainHandler.post { onComplete(ok) }
            }
        }
    }

    fun shutdown() {
        executor.execute {
            if (contShootingActive || supportsContShooting) {
                tryStopContShootingQuietly()
            }
            contShootingActive = false
            connected = false
        }
        executor.shutdown()
    }

    private fun tryStopContShootingQuietly() {
        repeat(2) {
            try {
                callRpc("stopContShooting", JSONArray(), timeoutMs = 1200)
                contShootingActive = false
                return
            } catch (_: Exception) {
                SystemClock.sleep(120)
            }
        }
    }

    private fun fetchAvailableMethods(): Set<String> {
        val resp = callRpc("getAvailableApiList", JSONArray(), timeoutMs = 2500)
        val out = mutableSetOf<String>()
        val result = resp.optJSONArray("result") ?: return out
        val names = result.optJSONArray(0) ?: return out
        for (i in 0 until names.length()) {
            out.add(names.optString(i))
        }
        return out
    }

    private fun tryStartContShooting(): Boolean {
        return try {
            val resp = callRpc("startContShooting", JSONArray(), timeoutMs = 2200)
            !resp.has("error")
        } catch (_: Exception) {
            false
        }
    }

    private fun callTakePicture(): Boolean {
        return try {
            val resp = callRpc("actTakePicture", JSONArray(), timeoutMs = 3500)
            !resp.has("error")
        } catch (_: Exception) {
            false
        }
    }

    private fun callRpc(method: String, params: JSONArray, timeoutMs: Int): JSONObject {
        val url = URL(baseCameraUrl)
        val conn = (url.openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = timeoutMs
            readTimeout = timeoutMs
            doOutput = true
            setRequestProperty("Content-Type", "application/json")
        }

        val payload = JSONObject().apply {
            put("method", method)
            put("params", params)
            put("id", nextId())
            put("version", "1.0")
        }.toString()

        try {
            OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { writer ->
                writer.write(payload)
                writer.flush()
            }

            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val body = BufferedReader(InputStreamReader(stream, Charsets.UTF_8)).use { it.readText() }
            val json = JSONObject(body)
            if (json.has("error")) {
                val err = json.optJSONArray("error")
                val errCode = err?.optInt(0, -1) ?: -1
                val errMsg = err?.optString(1, "erro RPC") ?: "erro RPC"
                throw IllegalStateException("$method ($errCode): $errMsg")
            }
            return json
        } finally {
            conn.disconnect()
        }
    }

    private fun normalizeCameraUrl(raw: String): String {
        val trimmed = raw.trim().removeSuffix("/")
        return when {
            trimmed.startsWith("http://") || trimmed.startsWith("https://") -> {
                if (trimmed.endsWith("/sony/camera")) trimmed else "$trimmed/sony/camera"
            }
            else -> "http://$trimmed:10000/sony/camera"
        }
    }

    @Synchronized
    private fun nextId(): Int {
        val id = rpcId++
        if (rpcId <= 0) rpcId = 1
        return id
    }

    private fun postState(ok: Boolean, text: String) = mainHandler.post { onStateChanged(ok, text) }
    private fun postError(msg: String) = mainHandler.post { onError(msg) }
}